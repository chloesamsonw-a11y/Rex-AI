from flask import Flask, request, jsonify
from llama_cpp import Llama
from pathlib import Path
import os

app = Flask(__name__)

BASE = Path(__file__).resolve().parent
personality = (BASE / "personality.txt").read_text()

model = Llama(
    model_path=str(BASE / "models/Foupon1.gguf"),
    n_ctx=512,
    n_threads=1,
    verbose=False
)

@app.get("/")
def home():
    return jsonify({
        "app": "Rex",
        "model": "Foupon1",
        "creator": "BoxTech",
        "status": "online"
    })

@app.post("/chat")
def chat():
    data = request.get_json(silent=True) or {}
    message = str(data.get("message", "")).strip()

    if not message:
        return jsonify({"error": "Empty message"}), 400

    result = model.create_chat_completion(
        messages=[
            {"role": "system", "content": personality},
            {"role": "user", "content": message}
        ],
        max_tokens=128,
        temperature=0.7
    )

    return jsonify({
        "model": "Foupon1",
        "response": result["choices"][0]["message"]["content"]
    })

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 17072)),
        threaded=False
    )
