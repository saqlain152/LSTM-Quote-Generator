"""
"Continue the Quote" — local server for your trained LSTM model.

No Flask. This uses only Python's built-in http.server, so the only
third-party packages you need are the ones your model itself needs
(tensorflow, numpy).

Run it (from VS Code's terminal, inside this folder):

    pip install -r requirements.txt
    python server.py

It will:
  1. Load model/lstm_model.h5 and model/tokenizer.pkl
  2. Start a local web server on http://127.0.0.1:5000
  3. Open that address in your default browser automatically

Folder layout expected (all relative to this file):

    quote_app/
    ├── server.py          <- this file
    ├── index.html         <- the UI
    ├── requirements.txt
    └── model/
        ├── lstm_model.h5
        └── tokenizer.pkl
"""

import json
import pickle
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ---------------------------------------------------------------------------
# Paths — everything is resolved relative to this file, so it works no
# matter what directory you launch it from (VS Code, terminal, etc.)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "lstm_model.h5"
TOKENIZER_PATH = BASE_DIR / "model" / "tokenizer.pkl"
INDEX_HTML_PATH = BASE_DIR / "index.html"

HOST = "127.0.0.1"
PORT = 5000

# ---------------------------------------------------------------------------
# Load model + tokenizer once, at startup
# ---------------------------------------------------------------------------
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")
if not TOKENIZER_PATH.exists():
    raise FileNotFoundError(f"Tokenizer file not found at: {TOKENIZER_PATH}")

print("Loading model...")
model = load_model(MODEL_PATH)
MAX_LEN = model.input_shape[1]  # taken straight from the trained model

print("Loading tokenizer...")
with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)

# tokenizer.word_index maps word -> index; we need the reverse for decoding
index_to_word = {index: word for word, index in tokenizer.word_index.items()}

print(f"Ready. max_len={MAX_LEN}, vocab={len(tokenizer.word_index)}")


# ---------------------------------------------------------------------------
# Generation logic (same behaviour as before, no Flask involved)
# ---------------------------------------------------------------------------
def predict_next_word(current_text: str, temperature: float = None) -> str:
    """Runs one forward pass and returns a single predicted next word."""
    seq = tokenizer.texts_to_sequences([current_text.lower()])[0]
    seq = pad_sequences([seq], maxlen=MAX_LEN, padding="pre")

    preds = model.predict(seq, verbose=0)[0]

    if temperature is None:
        # "Precise" mode: always take the single most likely word
        next_index = int(np.argmax(preds))
    else:
        # "Creative" mode: sample from a temperature-adjusted distribution
        preds = np.asarray(preds).astype("float64")
        preds = np.log(preds + 1e-9) / temperature
        exp_preds = np.exp(preds)
        preds = exp_preds / np.sum(exp_preds)
        next_index = int(np.random.choice(len(preds), p=preds))

    word = index_to_word.get(next_index, "")
    # If the model's top pick is the "unknown word" token, or the index
    # doesn't map to any real word, treat that as "nothing worth adding" —
    # never surface the raw <OOV> placeholder to the user.
    if not word or word == tokenizer.oov_token:
        return ""
    return word


def generate_words(seed_text: str, num_words: int, mode: str) -> str:
    temperature = 0.8 if mode == "creative" else None
    text = seed_text
    produced = []

    for _ in range(num_words):
        word = predict_next_word(text, temperature=temperature)
        if not word:
            break
        produced.append(word)
        text = text + " " + word

    return " ".join(produced)


# ---------------------------------------------------------------------------
# HTTP server (stdlib only)
# ---------------------------------------------------------------------------
class QuoteAppHandler(BaseHTTPRequestHandler):
    server_version = "QuoteApp/1.0"

    def log_message(self, fmt, *args):
        # Quieter, friendlier console output than the default.
        print("[server]", fmt % args)

    def _send_json(self, status: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            if not INDEX_HTML_PATH.exists():
                self._send_json(500, {"error": "index.html not found next to server.py"})
                return
            body = INDEX_HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/health":
            self._send_json(200, {
                "status": "ok",
                "max_len": MAX_LEN,
                "vocab_size": len(tokenizer.word_index),
            })
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/generate":
            self._send_json(404, {"error": "not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(length) if length else b"{}"
            data = json.loads(raw_body or b"{}")
        except (ValueError, json.JSONDecodeError):
            self._send_json(400, {"error": "invalid JSON body"})
            return

        seed_text = (data.get("text") or "").strip()
        try:
            num_words = int(data.get("num_words", 8))
        except (TypeError, ValueError):
            num_words = 8
        mode = data.get("mode", "precise")

        if not seed_text:
            self._send_json(400, {"error": "text is required"})
            return

        num_words = max(1, min(num_words, 50))  # keep requests sane

        words_generated = generate_words(seed_text, num_words, mode)

        self._send_json(200, {
            "seed": seed_text,
            "words_generated": words_generated,
            "full_text": seed_text + " " + words_generated,
            "mode": mode,
        })


def open_browser_when_ready():
    webbrowser.open(f"http://{HOST}:{PORT}")


if __name__ == "__main__":
    httpd = ThreadingHTTPServer((HOST, PORT), QuoteAppHandler)
    print(f"Serving on http://{HOST}:{PORT}  (Ctrl+C to stop)")

    # Open the browser shortly after the server starts listening.
    threading.Timer(0.6, open_browser_when_ready).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        httpd.shutdown()
