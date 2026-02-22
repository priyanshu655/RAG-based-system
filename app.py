from flask import Flask, render_template, request, jsonify, Response
import os
import shutil
import threading
import subprocess
import sys
import queue
import json
import time
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib
import requests as req

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEOS_DIR = os.path.join(BASE_DIR, "videos")
AUDIOS_DIR = os.path.join(BASE_DIR, "audios")
JSONS_DIR = os.path.join(BASE_DIR, "jsons")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

for d in [VIDEOS_DIR, AUDIOS_DIR, JSONS_DIR, UPLOAD_FOLDER]:
    os.makedirs(d, exist_ok=True)

df = None
embedding_matrix = None
log_queue = queue.Queue()
processing = False


def load_embeddings():
    global df, embedding_matrix
    embeddings_path = os.path.join(BASE_DIR, "embeddings.joblib")
    matrix_path = os.path.join(BASE_DIR, "embedding_matrix.npy")
    if os.path.exists(embeddings_path):
        try:
            df = joblib.load(embeddings_path)
            if os.path.exists(matrix_path):
                embedding_matrix = np.load(matrix_path)
            else:
                embedding_matrix = np.vstack(df['embedding'].values)
        except Exception:
            df = None


load_embeddings()


def push_log(msg):
    log_queue.put(msg)


def run_script(script_name, step_name):
    push_log(f"\n{'='*40}")
    push_log(f"  {step_name}")
    push_log(f"{'='*40}")
    process = subprocess.Popen(
        [sys.executable, script_name],
        cwd=BASE_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )
    for line in process.stdout:
        push_log(line.rstrip())
    process.wait()
    return process.returncode == 0


def do_process():
    global df, embedding_matrix, processing
    processing = True
    try:
        push_log("STATUS:Step 1/3: Converting videos...")
        if not run_script("video_to_mp3.py", "Step 1/3: Converting Videos"):
            push_log("STATUS:Error in video conversion")
            return

        push_log("STATUS:Step 2/3: Transcribing (may take minutes)...")
        if not run_script("mp3_to_json.py", "Step 2/3: Transcribing Audio"):
            push_log("STATUS:Error in transcription")
            return

        push_log("STATUS:Step 3/3: Creating embeddings...")
        if not run_script("preprocess_json.py", "Step 3/3: Creating Embeddings"):
            push_log("STATUS:Error in embedding creation")
            return

        load_embeddings()
        chunks = len(df) if df is not None else 0
        push_log(f"STATUS:Done! {chunks} chunks indexed")
        push_log(f"\n[SUCCESS] Processing complete! {chunks} chunks indexed.")
    except Exception as e:
        push_log(f"STATUS:Error: {e}")
        push_log(f"Error: {e}")
    finally:
        processing = False
        push_log("DONE")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/status")
def status():
    videos = len([f for f in os.listdir(VIDEOS_DIR) if f.endswith(('.mp4', '.avi', '.mkv', '.mov'))])
    chunks = len(df) if df is not None else 0
    return jsonify({"videos": videos, "chunks": chunks, "processing": processing})


@app.route("/upload", methods=["POST"])
def upload():
    files = request.files.getlist("videos")
    uploaded = []
    for f in files:
        if f.filename:
            dest = os.path.join(VIDEOS_DIR, f.filename)
            if not os.path.exists(dest):
                f.save(dest)
                uploaded.append(f.filename)
    return jsonify({"uploaded": uploaded})


@app.route("/process", methods=["POST"])
def process():
    global processing
    if processing:
        return jsonify({"error": "Already processing"}), 400
    videos = [f for f in os.listdir(VIDEOS_DIR) if f.endswith(('.mp4', '.avi', '.mkv', '.mov'))]
    if not videos:
        return jsonify({"error": "No videos found"}), 400
    threading.Thread(target=do_process, daemon=True).start()
    return jsonify({"started": True})


@app.route("/logs")
def logs():
    def generate():
        while True:
            try:
                msg = log_queue.get(timeout=30)
                yield f"data: {json.dumps({'line': msg})}\n\n"
                if msg == "DONE":
                    break
            except queue.Empty:
                yield f"data: {json.dumps({'line': 'HEARTBEAT'})}\n\n"
    return Response(generate(), mimetype="text/event-stream")


@app.route("/ask", methods=["POST"])
def ask():
    global df, embedding_matrix
    data = request.json
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "No question"}), 400
    if df is None:
        return jsonify({"error": "No data. Process videos first."}), 400

    try:
        r = req.post("http://localhost:11434/api/embed",
                     json={"model": "nomic-embed-text", "input": [question]},
                     timeout=30)
        r.raise_for_status()
        q_embed = r.json()["embeddings"][0]

        matrix = embedding_matrix if embedding_matrix is not None else np.vstack(df['embedding'].values)
        sims = cosine_similarity(matrix.astype(np.float32),
                                 np.array([q_embed], dtype=np.float32)).flatten()
        top_idx = sims.argsort()[::-1][:5]
        chunks = df.loc[top_idx]

        prompt = f'''Video subtitles:
{chunks[["title", "number", "start", "end", "text"]].to_json(orient="records")}

Q: {question}
Provide a concise answer with video/timestamp references only.'''

        r = req.post("http://localhost:11434/api/generate",
                     json={
                         "model": "qwen2.5:1.5b",
                         "prompt": prompt,
                         "stream": False,
                         "options": {"num_predict": 100, "num_gpu": 99, "temperature": 0.3}
                     },
                     timeout=60)
        r.raise_for_status()
        response = r.json()["response"]
        return jsonify({"response": response})

    except req.exceptions.Timeout:
        return jsonify({"error": "Timeout. Is Ollama running? Try: ollama serve"}), 500
    except req.exceptions.ConnectionError:
        return jsonify({"error": "Cannot connect to Ollama. Start with: ollama serve"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/clear", methods=["POST"])
def clear():
    for path in [VIDEOS_DIR, AUDIOS_DIR, JSONS_DIR]:
        for name in os.listdir(path):
            fp = os.path.join(path, name)
            if os.path.isfile(fp):
                os.remove(fp)
    for cache in ("embeddings.joblib", "embedding_matrix.npy"):
        cp = os.path.join(BASE_DIR, cache)
        if os.path.exists(cp):
            os.remove(cp)
    global df, embedding_matrix
    df = None
    embedding_matrix = None
    return jsonify({"cleared": True})


if __name__ == "__main__":
    app.run(debug=True, port=5000)