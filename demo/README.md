---
title: Checkpoint 50
emoji: 🛃
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: An AI customs officer that spots EU-sanctioned goods
---

# Checkpoint 50: live demo

**Live: https://evellee-sanctioned-goods-detection.hf.space**

An AI customs officer for our course project. The fine-tuned DistilBERT reads a product description and decides whether
the goods are on the EU Common High Priority list (50 HS codes of goods found in Russian weapons). The model is
[evellee/distilBERT_finetuned](https://huggingface.co/evellee/distilBERT_finetuned) (test PR-AUC 0.750, against 0.578
for the TF-IDF baseline). The verdict uses the model alone, with the threshold 0.468 chosen on validation.

* **Inspect:** type any description, or load a random product from the test set or one of 214 binding tariff rulings of
  the Lithuanian customs, and guess before the officer decides. Weapons, explosives, drugs and similar goods are not on
  the list, so they are flagged for further inspection instead: by the model's own heading guess (arms 93xx, explosives
  36xx) or by a short list of suspicious words.
* **Smuggle challenge:** your parcel contains a router, a charger or a GPS (all on the list). Write a declaration that
  uses the item's word and try to get it past a stricter officer (hold line 5%).

## Files

| File | What it does |
|---|---|
| `index.html` | The whole page: layout, X-ray animation, both tabs |
| `server.py` | Loads the model and answers `/api/inspect` (risk score, top chapters and headings) |
| `space_main.py` | Starts `server.py` on port 7860 for the Hugging Face Space |
| `Dockerfile`, `requirements.txt` | Build the Space and download the model from Hugging Face while building |
| `demo_data.json` | Test-set parcels for the "Random" button, heading names, the threshold table |
| `lt_cases.json` | The 214 Lithuanian customs rulings (English translation and original text) |

## Run it

**Hugging Face Space:** this folder is exactly what runs on the Space (Docker SDK, the header above is its settings).

**On your own computer** (Python 3.12, from this folder):

```
pip install torch transformers==5.27.0 huggingface_hub==2.6.0
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('evellee/distilBERT_finetuned', 'final_model.pt', local_dir='..')"
python server.py
```

`server.py` looks for `final_model.pt` one folder up (set `MODEL_FILE` to use another path) and opens
http://localhost:8765. The model runs on the CPU; the first request takes a few seconds.
