# GlycoVir NER

**Named-entity recognition for influenza A virus glycobiology literature**

A BiLSTM-CRF pipeline that identifies glycans, mutations, IAV proteins, hosts, drugs, and related entities in biomedical text. The workflow covers raw text → Doccano annotation → model training → automated journal annotation.

---

## Table of Contents

1. [Entity Labels](#entity-labels)
2. [Installation](#installation)
3. [Full Pipeline Overview](#full-pipeline-overview)
4. [Step 1 — Generate Doccano Label Config](#step-1--generate-doccano-label-config)
5. [Step 2 — Pre-annotate Raw Text](#step-2--pre-annotate-raw-text)
6. [Step 3 — Doccano Annotation (Human)](#step-3--doccano-annotation-human)
   - [3a. Install Doccano](#3a-install-doccano)
   - [3b. Create a Project](#3b-create-a-project)
   - [3c. Import Your Label Config](#3c-import-your-label-config)
   - [3d. Import Pre-annotated Data](#3d-import-pre-annotated-data)
   - [3e. Annotate](#3e-annotate)
   - [3f. Export Labeled Data](#3f-export-labeled-data)
7. [Step 4 — Convert to CoNLL Format](#step-4--convert-to-conll-format)
8. [Step 5 — Train the BiLSTM-CRF Model](#step-5--train-the-bilstm-crf-model)
9. [Step 6 — Annotate New Literature](#step-6--annotate-new-literature)
10. [Python API](#python-api)
11. [Project Structure](#project-structure)

---

## Entity Labels

| Label | Colour | Examples |
|---|---|---|
| `MUTATION` | 🔴 | `K627E`, `PB2-K627E`, `H275Y`, `ΔR292` |
| `IAV_SUBTYPE` | 🟣 | `H1N1`, `H3N2`, `H5N1` |
| `IAV_PROTEIN` | 🔵 | `HA`, `NA`, `PB2`, `NP`, `M1` |
| `GLYCAN` | 🟢 | `Neu5Ac`, `GlcNAc`, `Gal`, `sialic acid` |
| `GLYCAN_CHAIN` | 🩵 | `Neu5Ac2-3Gal1-4GlcNAc` |
| `GLYCOSIDIC_LINKAGE` | 🟡 | `α2-3`, `β1-4`, `N-glycosylation`, `O-glycan` |
| `AMINO_ACID` | 🟠 | `Lys`, `Glu`, `Serine`, `Threonine` |
| `HOST` | 🟤 | `human`, `avian`, `swine`, `duck` |
| `VIRUS` | 🔴 | `IAV`, `influenza A virus`, `influenza B` |
| `DRUG` | ⚫ | `oseltamivir`, `zanamivir`, `Tamiflu` |
| `RECEPTOR` | 🌿 | `α2-3`, `α2-6`, `SAα2-3` |

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/glycovir-ner.git
cd glycovir-ner

# 2. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Verify
python -c "import glycovir; print(glycovir.__version__)"
```

**Requirements:** Python ≥ 3.10, PyTorch ≥ 2.0

For GPU training, install PyTorch with CUDA support first:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

---

## Full Pipeline Overview

```
Raw .txt files (one sentence per line)
        │
        ▼  Step 1
Generate Doccano label config  ──►  configs/doccano_labels.json
        │
        ▼  Step 2
Pre-annotate with regex patterns  ──►  data/pre_annotated/*.jsonl
        │
        ▼  Step 3  ← HUMAN STEP IN DOCCANO
Import → review → correct → add labels
        │
        ▼  Step 3f
Export from Doccano  ──►  data/doccano_export.jsonl
        │
        ▼  Step 4
Convert to CoNLL BIO  ──►  data/processed/glycan_ner.conll
        │
        ▼  Step 5
Train BiLSTM-CRF  ──►  results/models/best_bilstm_crf.pt
        │
        ▼  Step 6
Annotate new literature  ──►  results/journal_annotations/
```

---

## Step 1 — Generate Doccano Label Config

```bash
python -c "
from glycovir import generate_label_config
generate_label_config(
    keyword_txt         = 'data/sample/IAV_dictionary_sample.txt',
    output_json         = 'configs/doccano_labels.json',
    include_core_labels = True,
)
"
```

The output `configs/doccano_labels.json` contains the 11 core NER labels
(MUTATION, IAV_SUBTYPE, …) plus any keyword labels from your dictionary,
each with a unique colour and keyboard shortcut.

> **Tip:** Edit `glycovir/label_keywords.py` → `_CORE_LABEL_STYLES`
> to change colours or add labels before generating the config.

---

## Step 2 — Pre-annotate Raw Text

Apply regex patterns to your raw text so Doccano shows automatic
suggestions — dramatically reducing manual annotation time.

```bash
# Place .txt files (one sentence per line) in data/raw_text/

python -c "
from glycovir import pre_annotate_files
pre_annotate_files(
    input_folder  = 'data/raw_text/',
    output_folder = 'data/pre_annotated/',
    merge         = True,
)
"
```

Each `.jsonl` record looks like:
```json
{
  "text": "H1N1 influenza A virus binds sialic acid via HA.",
  "meta": {"source": "papers.txt"},
  "denotations": [
    {"span": {"begin": 0,  "end": 4},  "obj": "IAV_SUBTYPE"},
    {"span": {"begin": 29, "end": 40}, "obj": "GLYCAN"},
    {"span": {"begin": 46, "end": 48}, "obj": "IAV_PROTEIN"}
  ]
}
```

---

## Step 3 — Doccano Annotation (Human)

### 3a. Install Doccano

```bash
pip install doccano
doccano init
doccano createuser --username admin --password yourpassword
doccano webserver --port 8000
```

Open http://localhost:8000 and log in.

> **Docker alternative (recommended for clean installs):**
> ```bash
> docker pull doccano/doccano
> docker run --name doccano -p 8000:8000 doccano/doccano
> ```

### 3b. Create a Project

1. Click **Create** on the Projects page
2. Select project type: **Sequence Labeling**
3. Name it (e.g. `GlycoVir-NER`)
4. Leave **Allow overlapping spans** OFF (recommended)
5. Click **Create**

### 3c. Import Your Label Config

1. Open your project → **Settings** → **Labels**
2. Click **Import**
3. Upload `configs/doccano_labels.json`
4. Verify all labels appear with correct colours

Pre-assigned keyboard shortcuts:

| Key | Label | Key | Label |
|-----|-------|-----|-------|
| `a` | MUTATION | `g` | HOST |
| `b` | IAV_SUBTYPE | `h` | VIRUS |
| `c` | IAV_PROTEIN | `i` | DRUG |
| `d` | GLYCAN | `j` | RECEPTOR |
| `e` | GLYCAN_CHAIN | `k` | GLYCOSIDIC_LINKAGE |
| `f` | AMINO_ACID | | |

### 3d. Import Pre-annotated Data

1. Go to **Dataset** → **Import**
2. Format: **JSONL** (Text Labelling) — NOT "JSONL (relation)"
3. Upload files from `data/pre_annotated/`
   - Individual `*_annotated.jsonl` files, **or**
   - The merged `combined_annotated.jsonl`
4. Pre-annotated spans will already be highlighted

> If Doccano shows an import error, make sure you chose the correct format
> (plain JSONL / Text Labelling). The file must have one JSON object per line.

### 3e. Annotate

**Workflow per sentence:**

1. Read the highlighted sentence in the centre panel
2. **Keep** correct pre-annotated spans (they stay highlighted automatically)
3. **Delete** wrong spans — click the coloured label tag → trash icon
4. **Add** missing spans:
   - Click and drag to select the text
   - Press the shortcut key (e.g. `d` for GLYCAN), or click the label in the right panel
5. Click **→** (Next) or press `→` arrow key to advance

**Common decisions:**

| Situation | Action |
|---|---|
| `NA` highlighted as IAV_PROTEIN in "not applicable" | ❌ Delete |
| `Man` highlighted as GLYCAN in "in man" (referring to humans) | ❌ Delete |
| `H1N1` highlighted as IAV_SUBTYPE | ✅ Keep |
| Mutation `627K` not highlighted | ➕ Add as MUTATION |
| `influenza virus` not highlighted | ➕ Add as VIRUS |
| `glycosylation` not highlighted | ➕ Add as GLYCOSIDIC_LINKAGE |

**Annotation volume guidelines:**

| Corpus size | Expected model quality |
|---|---|
| 200–500 sentences | Baseline, strong for frequent labels |
| 500–1500 sentences | Good generalisation |
| 1500+ sentences | Publication-quality F1 (>0.85 overall) |

### 3f. Export Labeled Data

1. Go to **Dataset** → **Export**
2. Format: **JSONL** (Text Labelling)
3. Click **Export** — a zip file downloads
4. Extract and save as `data/doccano_export.jsonl`

Exported format:
```json
{"text": "H1N1 influenza virus ...", "label": [[0, 4, "IAV_SUBTYPE"], [5, 19, "VIRUS"]], "Comments": []}
```

---

## Step 4 — Convert to CoNLL Format

```bash
python scripts/convert_doccano.py \
    --input  data/doccano_export.jsonl \
    --output data/processed/glycan_ner.conll \
    --preview 3
```

Sample CoNLL output (token + BIO tag, blank line between sentences):
```
H1N1       B-IAV_SUBTYPE
influenza  B-VIRUS
A          I-VIRUS
virus      I-VIRUS
binds      O
sialic     B-GLYCAN
acid       I-GLYCAN
.          O

```

---

## Step 5 — Train the BiLSTM-CRF Model

```bash
python -m glycovir.train \
    --conll  data/processed/glycan_ner.conll \
    --outdir results/ \
    --epochs 30 \
    --batch  32 \
    --lr     1e-3
```

All CLI options:
```
--conll      Path to CoNLL BIO file (required)
--outdir     Output directory for models and reports (default: results/)
--epochs     Number of training epochs (default: 30)
--batch      Batch size (default: 32)
--lr         Learning rate (default: 1e-3)
--hidden     BiLSTM hidden dimension (default: 256)
--dropout    Dropout rate (default: 0.5)
--seed       Random seed for reproducibility (default: 42)
```

Training outputs:
```
results/
├── models/
│   └── best_bilstm_crf.pt       ← best checkpoint (saved when dev F1 improves)
└── reports/
    ├── dev_report_<timestamp>.txt
    ├── test_report_<timestamp>.txt
    ├── training_log_<timestamp>.csv
    └── run_summary_<timestamp>.json
```

**Tuning hints:**

| Symptom | Suggestion |
|---|---|
| Train F1 >> Dev F1 (overfitting) | Increase `--dropout` to 0.6, reduce `--hidden` to 128 |
| Both F1 values low (underfitting) | More data, increase `--epochs` |
| Very slow convergence | Try `--lr 5e-4` |
| CUDA out-of-memory | Reduce `--batch` to 16 |

---

## Step 6 — Annotate New Literature

### From PubMed

```bash
python -m glycovir.annotate pubmed \
    --queries "influenza glycan sialic acid receptor" \
              "IAV hemagglutinin N-glycosylation" \
    --checkpoint results/models/best_bilstm_crf.pt \
    --outdir     results/journal_annotations/ \
    --email      your@email.com \
    --max        200
```

### From pre-saved .jsonl files (e.g. from Parse_article script)

```bash
python -m glycovir.annotate jsonl \
    --input      data/glycovir_output/abstracts.jsonl \
    --checkpoint results/models/best_bilstm_crf.pt \
    --outdir     results/jsonl_annotations/
```

Each mode produces:

| File | Contents |
|------|----------|
| `*_annotations.jsonl` | Re-importable into Doccano for correction |
| `*_entities.csv` | Flat entity table — open in Excel |
| `*_highlighted.html` | Colour-highlighted HTML — open in browser |
| `*_summary.json` | Entity counts and run statistics |

---

## Python API

```python
from glycovir import pre_annotate, load_model, annotate_records

# Annotate a single string with regex patterns (no model needed)
spans = pre_annotate("H1N1 influenza virus binds sialic acid via HA.")
for s in spans:
    print(s["obj"], s["span"])

# Load a trained model
model, word2idx, char2idx, tag2idx, idx2tag = load_model(
    "results/models/best_bilstm_crf.pt"
)

# Annotate a list of records
records = [
    {"text": "K627E in PB2 is key for avian virus adaptation.", "meta": {}},
    {"text": "Oseltamivir resistance was observed in H3N2.", "meta": {}},
]
annotated, counts = annotate_records(records, model, word2idx, char2idx, idx2tag)
for rec in annotated:
    print(rec["text"])
    for d in rec["denotations"]:
        print(" ", d["obj"], repr(d["text"]))
```

---

## Project Structure

```
glycovir-ner/
│
├── glycovir/                    ← installable Python package
│   ├── __init__.py              ← public API
│   ├── label_keywords.py        ← PATTERNS dict + pre_annotate + generate_label_config
│   ├── train.py                 ← BiLSTM-CRF model + training pipeline
│   └── annotate.py              ← inference + PubMed fetcher + output writers
│
├── scripts/
│   ├── convert_doccano.py       ← Doccano JSONL → CoNLL BIO converter
│   └── run_pipeline.py          ← end-to-end example script
│
├── configs/
│   └── doccano_labels.json      ← (generated) Doccano label config
│
├── data/
│   ├── sample/
│   │   ├── IAV_dictionary_sample.txt   ← example keyword list
│   │   └── sample_sentences.txt        ← example raw text
│   ├── raw_text/                ← (your) raw .txt files
│   ├── pre_annotated/           ← (generated) .jsonl files for Doccano
│   └── processed/               ← (generated) CoNLL files for training
│
├── results/
│   ├── models/                  ← trained .pt checkpoints
│   └── reports/                 ← F1 reports, training logs, summaries
│
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Acknowledgements

This pipeline was developed for the GlycoVir project — a knowledge base linking influenza A virus glycobiology to host specificity and antiviral drug resistance.

Annotation tool: [Doccano](https://github.com/doccano/doccano)

---

## Author & Copyright

Created by **Shih-Yi Winnie Hsiung**.

Copyright (c) 2026 Shih-Yi Winnie Hsiung. Released under the [MIT License](LICENSE).
