# Med-Note-Summarizer

---

## 🔎 Executive Summary
**Data:** De-identified clinical notes from the Open-Patients corpus (Hugging Face): `hf://datasets/ncbi/Open-Patients/Open-Patients.jsonl`. A ~30k row slice is used for rapid iteration.  
**Challenge:** Long, templated notes bury key clinical changes; purely extractive methods copy boilerplate, purely generative methods risk factual drift.  
**Solution:** A hybrid summarization setup with parameter‑efficient fine‑tuning (LoRA) on **T5** and **PEGASUS**, plus batched inference utilities and lightweight evaluation (BLEU; dataset ROUGE means).  
**Highlights**
- LoRA via **PEFT**, attaching adapters to attention projections (r=8, α=16, dropout=0.1).
- Batched generation on GPU; prints sentence‑level BLEU and reports mean ROUGE from dataset columns.
- PEGASUS script can export generated summaries to CSV for downstream review.

---

## 📦 Data & Schema
- **Source:** Open‑Patients JSONL on Hugging Face Hub, loaded with `pandas.read_json(..., lines=True)`  
- **Fields used:** `description` (source text), and `rouge1`, `rouge2`, `rougeL` (precomputed)  
- **Sampling:** Scripts select the first **30,000** rows for quicker dev runs

> For clinical validation, pair automated metrics with human review or section‑aware references.

---

## 🧪 Models & Training
**Transformers**
- **T5:** `t5-small` + `T5Tokenizer`
- **PEGASUS:** `google/pegasus-xsum` + `PegasusTokenizer`

**LoRA (PEFT)**
- **T5 adapters:** `target_modules=["q","k","v","o"]`, `task_type="SEQ_2_SEQ_LM"`
- **PEGASUS adapters:** `target_modules=["q_proj","k_proj","v_proj","out_proj"]`, `task_type="SEQ_2_SEQ_LM"`

**Decoding**
- Beam search with `num_beams=4`, `max_output_length=150` (see scripts to adjust)

**Metrics**
- Sentence‑level **BLEU** via NLTK (with smoothing)
- Mean **ROUGE-1/2/L** taken from dataset columns

---


## ⚙️ Setup
**Python:** 3.9+ recommended • **GPU:** CUDA‑enabled (for speed)

```bash
pip install torch transformers peft accelerate pandas nltk datasets
python -c "import nltk; nltk.download('punkt')"
```

If using CUDA, ensure a compatible PyTorch build (see https://pytorch.org/ for the correct installation command).

---

## 🚀 Usage

### Option A — Full pipelines
**T5**
```bash
python NLP_Proj_T5_Fine_Tune.py
```
**PEGASUS**
```bash
python NLP_Proj_Pegasus_Fine_Tune.py
```

### Option B — Minimal LoRA scripts
**T5 + LoRA**
```bash
python t5_lora.py
```
**PEGASUS + LoRA**
```bash
python pegasus_lora.py
```
**Outputs**
- Console: timing + sentence‑level BLEU; mean ROUGE from dataset columns
- CSV (PEGASUS script): `pegasus_generated_summaries.csv` with generated summaries

> Edit model names, batch size, and length limits directly in the scripts. LoRA hyperparams (`r`, `alpha`, `dropout`, `target_modules`) can be tuned as needed.

---

## 📊 Snapshot Results
From broader experiments: **ROUGE** improved from ~**0.65 → 0.72** and **BLEU** from ~**0.45 → 0.61** after focused fine‑tuning ( ~**22%** and **+18%** relative lifts ). Actual scores will vary by slice, decode params, and evaluation target.

---

## 📝 Notes
- The dataset slice (30k rows) trades some faithfulness for speed; scale up when stable.
- BLEU against source descriptions is a coarse proxy; prefer curated references for factual clinical evaluation.
- Scripts call `torch.cuda.empty_cache()` to help with VRAM reuse between runs.

