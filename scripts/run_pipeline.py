"""
scripts/run_pipeline.py
────────────────────────
End-to-end GlycoVir pipeline example.

Steps
-----
1. Generate Doccano label config   (one-time, import into Doccano project)
2. Pre-annotate raw text files     (upload to Doccano for human review)
3. [Human step] Review / correct labels in Doccano, then export
4. Convert Doccano export to CoNLL format
5. Train BiLSTM-CRF NER model
6. Annotate new literature from PubMed

Edit the path variables at the top to match your filesystem.
"""

from pathlib import Path
from glycovir import (
    generate_label_config,
    pre_annotate_files,
    run_training,
    run_pubmed_annotation,
)
from scripts.convert_doccano import convert as convert_doccano


# ════════════════════════════════════════════════════
#  PATHS — edit these
# ════════════════════════════════════════════════════

KEYWORD_TXT      = "data/IAV_dictionary.txt"          # one keyword per line
LABEL_CONFIG_JSON= "configs/doccano_labels.json"       # Doccano import file

RAW_TEXT_DIR     = "data/raw_text/"                   # .txt files, one sentence/line
PRE_ANNOTATED_DIR= "data/pre_annotated/"              # pre-annotated .jsonl files

DOCCANO_EXPORT   = "data/doccano_export.jsonl"        # exported from Doccano after review
CONLL_FILE       = "data/processed/glycan_ner.conll"  # CoNLL BIO file for training

MODEL_OUTDIR     = "results/"                         # models + reports

CHECKPOINT       = "results/models/best_bilstm_crf.pt"

PUBMED_QUERIES = [
    "influenza virus hemagglutinin sialic acid glycan binding",
    "influenza A virus neuraminidase glycan receptor specificity",
    "N-glycosylation influenza hemagglutinin immune evasion",
]
PUBMED_EMAIL  = "your@email.com"   # required by NCBI


# ════════════════════════════════════════════════════
#  STEP 1 — Generate Doccano label config
# ════════════════════════════════════════════════════

def step1_generate_labels():
    print("\n" + "═"*60)
    print("  STEP 1 — Generate Doccano label config")
    print("="*60)
    generate_label_config(
        keyword_txt         = KEYWORD_TXT,
        output_json         = LABEL_CONFIG_JSON,
        include_core_labels = True,
    )
    print(f"\n➡️  Import '{LABEL_CONFIG_JSON}' into your Doccano project:")
    print("   Doccano → Settings → Labels → Import")


# ════════════════════════════════════════════════════
#  STEP 2 — Pre-annotate raw text
# ════════════════════════════════════════════════════

def step2_pre_annotate():
    print("\n" + "═"*60)
    print("  STEP 2 — Pre-annotate raw text files")
    print("="*60)
    pre_annotate_files(
        input_folder  = RAW_TEXT_DIR,
        output_folder = PRE_ANNOTATED_DIR,
        merge         = True,
    )
    print(f"\n➡️  Upload files from '{PRE_ANNOTATED_DIR}' into Doccano:")
    print("   Doccano → Dataset → Import → JSONL (Text Labelling)")


# ════════════════════════════════════════════════════
#  STEP 4 — Convert Doccano export to CoNLL
#  (Step 3 is the human annotation step in Doccano)
# ════════════════════════════════════════════════════

def step4_convert_to_conll():
    print("\n" + "═"*60)
    print("  STEP 4 — Convert Doccano export → CoNLL BIO")
    print("="*60)
    if not Path(DOCCANO_EXPORT).exists():
        print(f"❌ '{DOCCANO_EXPORT}' not found.")
        print("   Export your annotated dataset from Doccano first:")
        print("   Doccano → Dataset → Export → JSONL (Text Labelling)")
        return
    convert_doccano(DOCCANO_EXPORT, CONLL_FILE)


# ════════════════════════════════════════════════════
#  STEP 5 — Train BiLSTM-CRF
# ════════════════════════════════════════════════════

def step5_train():
    print("\n" + "═"*60)
    print("  STEP 5 — Train BiLSTM-CRF NER model")
    print("="*60)
    if not Path(CONLL_FILE).exists():
        print(f"❌ '{CONLL_FILE}' not found. Run step 4 first.")
        return
    run_training(
        conll_file = CONLL_FILE,
        outdir     = MODEL_OUTDIR,
        epochs     = 30,
        batch_size = 32,
    )


# ════════════════════════════════════════════════════
#  STEP 6 — Annotate new literature
# ════════════════════════════════════════════════════

def step6_annotate():
    print("\n" + "═"*60)
    print("  STEP 6 — Annotate new PubMed literature")
    print("="*60)
    if not Path(CHECKPOINT).exists():
        print(f"❌ Checkpoint '{CHECKPOINT}' not found. Run step 5 first.")
        return
    run_pubmed_annotation(
        queries    = PUBMED_QUERIES,
        checkpoint = CHECKPOINT,
        outdir     = "results/journal_annotations",
        email      = PUBMED_EMAIL,
        max_papers = 100,
    )


# ════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Run GlycoVir pipeline steps")
    p.add_argument("steps", nargs="*",
                   default=["1", "2"],
                   help="Steps to run: 1 2 4 5 6  (step 3 is manual Doccano annotation)")
    args = p.parse_args()

    step_map = {
        "1": step1_generate_labels,
        "2": step2_pre_annotate,
        "4": step4_convert_to_conll,
        "5": step5_train,
        "6": step6_annotate,
    }

    for s in args.steps:
        if s in step_map:
            step_map[s]()
        else:
            print(f"⚠️  Unknown step '{s}'. Valid: 1 2 4 5 6")
