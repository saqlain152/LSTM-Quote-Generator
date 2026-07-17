# Continue the Quote — UI for your LSTM model

A local app that wraps a trained model
(`Embedding → LSTM(150) → LSTM(100) → Dense(softmax)`, 20-token input,
7,483-word vocabulary) in a clean UI. **No Flask** — the backend is
Python's built-in `http.server`, so the only real dependencies are the ones your model
needs (TensorFlow, NumPy).

## Fixes applied in this version

- **Swapped in the correctly trained model + matching tokenizer.**
  The `model/` folder previously had the original *untrained* model
  (random weights) paired with a tokenizer that didn't even match its
  vocabulary size. Both files here now come from the same training
  run, so predictions and word lookups line up correctly.
- **Fixed an `<OOV>` leak.** `predict_next_word()` in `server.py` was
  returning the literal `"<OOV>"` placeholder as if it were a real
  word whenever that was the model's top pick. It now stops
  generation cleanly instead of surfacing that token to the user.
- **Removed backend details from the UI.** The page no longer shows
  "LSTM", token counts, vocabulary size, or the architecture string —
  those were implementation details, not something end users need to
  see.

## Folder layout

```
quote_app/
├── server.py          <- backend: loads the model, serves the page + /generate
├── index.html          <- the UI (served by server.py, don't open it directly)
├── requirements.txt
└── model/
    ├── lstm_model.h5
    └── tokenizer.pkl
```

Keep this exact layout — `server.py` finds the model and the HTML file relative to its
own location, so it works no matter which folder you launch it from.

## Run it in VS Code

1. Open this `quote_app` folder in VS Code (**File → Open Folder…**).
2. Open a terminal in VS Code (**Terminal → New Terminal**).
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the server:
   ```bash
   python server.py
   ```
5. Wait for the terminal to print `Ready.` and `Serving on http://127.0.0.1:5000` — it
   will automatically open your browser to that address. If it doesn't, open
   `http://127.0.0.1:5000` manually.
6. Type an opening line in the browser, pick a word count and mode, and press
   **Continue the quote**.

To stop the server, click back in the VS Code terminal and press `Ctrl+C`.

## The two modes

- **Precise** — always picks the single most likely next word (`argmax`). Deterministic:
  the same input always gives the same output.
- **Creative** — samples from the model's probability distribution at temperature 0.8,
  so you get some variety instead of the model repeating its single most confident path.
  You can tune the temperature in `server.py` (`generate_words`) — higher = more random,
  lower = closer to Precise.

## Notes

- The model predicts one word per forward pass, so writing N words means N calls to
  `model.predict()` chained together — that's inherent to how the model was trained, not
  a limitation of the UI.
- The word-count slider is capped at 20 in the UI (server caps at 50) since word-by-word
  LSTM generation tends to drift or repeat past that length. Raise `max="20"` on the
  slider in `index.html` if you want to test longer runs.
- Since `server.py` serves both the page and the `/generate` API from the same origin,
  there's no CORS setup needed and nothing to open as a separate file — always go
  through `http://127.0.0.1:5000`, not by double-clicking `index.html`.
