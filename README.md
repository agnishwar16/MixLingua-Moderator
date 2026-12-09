---
title: MixLingua Auto-Moderator
emoji: 🛡️
colorFrom: slate
colorTo: indigo
sdk: gradio
sdk_version: 6.31.0
app_file: app/app.py
pinned: false
---

# 🛡️ MixLingua Auto-Moderator

An end-to-end NLP and Agentic LLM pipeline designed to detect and automatically moderate hate speech in code-mixed Hinglish (Hindi-English) text, with multimodal image+caption safety checks and an active-learning edge-case loop.

## 📖 Overview
Standard NLP hate-speech detectors are trained on clean English text and struggle with real-world code-mixed internet slang (e.g., Hinglish). MixLingua uses a **Three-Stage Guardrail Architecture**:
1. **Stage 1 — Local Gatekeeper (HingBERT):** A fine-tuned `l3cube-pune/hing-bert` classifier (`109.5M` params) screens incoming text locally in **~71 ms median CPU latency** to catch toxic content before calling any LLM.
2. **Stage 2 — Auto-Moderator (LLM Agent):** Toxic messages are routed to an LLM via Groq (`qwen/qwen3.8-27b`, `llama-3.3-70b-versatile`, or `llama-3.1-8b-instant`) to rewrite the message politely while preserving Hinglish tone and intent.
3. **Stage 3 — Guardrail Audit (HingBERT):** HingBERT re-evaluates the LLM's rewritten output before releasing it, falling back to removal if toxicity persists.

---

## 📊 Benchmarks & Model Progression

Evaluated on the stratified **3,541-sample held-out test split** (`80/20` split of **17,704** samples from `pankajbiswas6/prism-hinglish-hate-speech`: `8,963` English, `5,860` Hindi, `2,881` Hinglish; `53.54%` clean / `46.46%` toxic):

| Model | Parameters / Disk Size | Test Accuracy | Macro F1 | Toxic P / R / F1 | ROC-AUC | Hinglish Macro F1 (n=577) | CPU Latency (p50 / p95) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LSTM Baseline** (from scratch) | 675K / 2.58 MB | 66.85% peak (65.55% ep 5) | — | — | — | — | — |
| **mBERT** (`bert-base-multilingual`) | 177.9M / 681.3 MB | 71.39% | 70.87% | 72.25% / 62.37% / 66.95% | 0.7952 | 64.62% | 67.3 ms / 138.1 ms |
| **HingBERT** (`l3cube-pune/hing-bert`) | **109.5M / 418.4 MB** | **71.76%** | **70.98%** | **74.49%** / 59.64% / 66.24% | **0.8077** | **66.44%** | **70.8 ms / 149.8 ms** |

**Key Results:**
- **+4.91 pp accuracy** over the custom LSTM baseline (`71.76%` vs `66.85%` peak validation accuracy; LSTM overfit by epoch 5 with `val_loss` rising from `0.6191` to `0.9940`).
- **+1.82 pp Hinglish Macro F1** and **+0.0125 ROC-AUC** over `mBERT` (`0.8077` vs `0.7952`) while using **38.4% fewer parameters** (`109.5M` vs `177.9M`) and **38.6% less disk space** (`418.4 MB` vs `681.3 MB`).
- **Active Learning Patching:** Fine-tuning via `patch_model.py` on `data/custom_patch.csv` (`n=15` slang edge cases) increased patch-set accuracy from **60.0% (9/15) → 100.0% (15/15)**. *(Note: `app/app.py` defaults to `hingbert_hate_model` to preserve general test accuracy and avoid narrow-batch forgetting.)*

---

## 📂 Project Structure
```text
MixLingua_Moderator/
├── app/
│   └── app.py                        # 3-tab Gradio app (Text, Multimodal, Active Learning)
├── data/
│   ├── raw/codemix_hate_raw.csv      # Raw PRISM Hinglish dataset (17,704 rows)
│   ├── processed/clean_data.csv      # Regex-cleaned text with preserved emojis
│   └── custom_patch.csv              # Active-learning edge cases (15 rows)
├── models/                           # Fine-tuned weights (host on HF Hub or Git LFS)
├── notebooks/
│   ├── 01_data_loading.ipynb
│   ├── 02_cleaning_eda.ipynb
│   ├── 03_lstm_baseline.ipynb
│   ├── 06_llm_agent.ipynb
│   └── 08_multimodal_test.ipynb
├── patch_model.py                    # Active-learning fine-tuning script
├── requirements.txt
├── .env.example
└── README.md
```

## 🛠️ Data Preprocessing Strategy
Hinglish slang suffers from extreme character elongation (e.g., *"kyuuuun"*). Standard English spell-checkers corrupt Romanized Hindi words (e.g., *"bhai"* → *"thai"*).
- **Custom Regex Pipeline:** Lowercases text, strips URLs/mentions, and caps character repetitions to 2 characters.
- **Emoji Preservation:** Retains emojis as sentiment signals rather than stripping them.
- **Sub-word Tokenization:** Uses HingBERT's WordPiece tokenizer (`30,522` vocab) directly on normalized code-mixed text.

## 🚀 Setup & Local Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Configure environment variables:
   ```bash
   cp .env.example .env
   # Add your GROQ_API_KEY in .env (optional: HINGBERT_MODEL_ID for HF Hub weights)
   ```
3. Launch the Gradio app:
   ```bash
   python -m app.app
   ```
   Open `http://127.0.0.1:7860` in your browser.

## ☁️ Deploying to Hugging Face Spaces
1. Upload `models/hingbert_hate_model` to a Hugging Face Model repository (e.g. `<your-username>/mixlingua-hingbert`).
2. Create a new **Gradio Space** on Hugging Face and push this repository.
3. In the Space's **Settings → Variables and secrets**, set:
   - `GROQ_API_KEY` (Secret)
   - `HINGBERT_MODEL_ID` (Variable, e.g. `<your-username>/mixlingua-hingbert`)
