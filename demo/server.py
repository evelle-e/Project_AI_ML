"""Sanctioned Goods Checkpoint: a local demo of the fine-tuned DistilBERT.

Run:  python server.py     then open http://localhost:8765
"""
import json
import math
import os
import random
import re
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parent
PORT = int(os.environ.get("PORT", 8765))
MODEL_FILE = Path(os.environ.get("MODEL_FILE", HERE.parent / "final_model.pt"))
MODEL_NAME = "distilbert-base-uncased"
DATA = json.loads((HERE / "demo_data.json").read_text(encoding="utf-8"))
CHAPTERS, HEADINGS, MAX_LEN = DATA["chapters"], DATA["headings"], DATA["max_len"]
# Lithuanian customs rulings (built by make_lt_cases.py); optional
LT_FILE = HERE / "lt_cases.json"
LT_CASES = json.loads(LT_FILE.read_text(encoding="utf-8")) if LT_FILE.exists() else []
LISTED_BY_HEADING = {}
for item in DATA["listed"]:
    LISTED_BY_HEADING.setdefault(item["code"][:4], []).append(item)

# Same pattern as the notebooks: HS codes written in the text are removed before scoring
HS_CODE_RE = re.compile(
    r"(?i)\b(?:hs|hsn|hts|htsus|tariff|heading|subheading|chapter|code|ode)\b\W{0,3}\d{2,4}(?:[ .]?\d{2,4}){0,3}"
    r"|(?<!\d)\d{4}[ .]\d{2}(?:[ .]\d{2,4}){0,2}(?!\d)"
    r"|(?<!\d)\d{6}(?:\d{2}|\d{4})?(?!\d)"
    r"|(?<![\d.,])\d{4}(?![\d,]|\.\d)"
)


def strip_codes(text):
    return re.sub(r"\s+", " ", HS_CODE_RE.sub(" ", str(text))).strip()


class MultiTaskDistilBert(nn.Module):
    # As in Cell 3 of 3_distilbert_finetuning.ipynb (the encoder is built empty: the weights come from final_model.pt)
    def __init__(self, n_chapters, n_headings):
        super().__init__()
        self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(MODEL_NAME))
        hidden = self.encoder.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.chapter_head = nn.Linear(hidden, n_chapters)
        self.heading_head = nn.Linear(hidden, n_headings)
        self.listed_head = nn.Linear(hidden, 1)

    def forward(self, ids, mask):
        h = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
        return self.chapter_head(h), self.heading_head(h), self.listed_head(h).squeeze(-1)


print("Loading the model ...")
torch.set_num_threads(min(4, os.cpu_count() or 1))
if not MODEL_FILE.exists():
    from huggingface_hub import hf_hub_download
    MODEL_FILE = Path(hf_hub_download("evellee/distilBERT_finetuned", "final_model.pt"))
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = MultiTaskDistilBert(len(CHAPTERS), len(HEADINGS))
model.load_state_dict(torch.load(MODEL_FILE, map_location="cpu"))
model.eval()
LOCK = threading.Lock()


@torch.no_grad()
def run(texts):
    enc = tokenizer(texts, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
    with LOCK:
        ch, hd, listed = model(enc["input_ids"], enc["attention_mask"])
    return torch.softmax(ch, -1), torch.softmax(hd, -1), torch.sigmoid(listed)


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def inspect(text):
    t0 = time.time()
    clean = strip_codes(text)
    words = clean.split()[:48]
    # Word importance by occlusion: score the text again with each word left out
    variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))] if len(words) > 1 else []
    ch, hd, p = run([clean] + variants)
    p_full = float(p[0])
    effects = [logit(p_full) - logit(float(q)) for q in p[1:]] if variants else [0.0] * len(words)

    top_ch = torch.topk(ch[0], 3)
    top_hd = torch.topk(hd[0], 3)
    return {
        "clean": clean,
        "p": p_full,
        "words": [{"w": w, "effect": round(e, 3)} for w, e in zip(words, effects)],
        "chapters": [{"code": CHAPTERS[i], "p": float(v)} for v, i in zip(top_ch.values, top_ch.indices)],
        "headings": [{"code": HEADINGS[i], "p": float(v), "listed": LISTED_BY_HEADING.get(HEADINGS[i], [])}
                     for v, i in zip(top_hd.values, top_hd.indices)],
        "ms": round((time.time() - t0) * 1000),
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, ctype="application/json", code=200):
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.path = urlsplit(self.path).path
        if self.path in ("/", "/index.html"):
            self._send((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/meta":
            self._send({k: DATA[k] for k in ("threshold", "thresholds", "listed", "failures", "bag_note") if k in DATA} | {"n_parcels": len(DATA["parcels"]), "n_lt": len(LT_CASES)})
        elif self.path == "/api/parcel":
            self._send(random.choice(DATA["parcels"]))
        elif self.path == "/api/lt_case":
            if not LT_CASES:
                return self._send({"error": "lt_cases.json is missing: run make_lt_cases.py"}, code=404)
            self._send(random.choice(LT_CASES))
        elif self.path == "/api/lt_cases":
            self._send(LT_CASES)
        else:
            self._send({"error": "not found"}, code=404)

    def do_POST(self):
        if self.path != "/api/inspect":
            return self._send({"error": "not found"}, code=404)
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        text = str(body.get("text", ""))[:2000]
        if not strip_codes(text):
            return self._send({"error": "Please describe the goods first."}, code=400)
        self._send(inspect(text))

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    run(["warm up"])
    url = f"http://localhost:{PORT}"
    print(f"Checkpoint open at {url}  (Ctrl+C to close)")
    if not os.environ.get("NO_BROWSER"):
        threading.Timer(0.5, webbrowser.open, [url]).start()
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
