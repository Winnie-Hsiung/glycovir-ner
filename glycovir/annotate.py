"""
glycovir/annotate.py
────────────────────
Automated journal annotation using the trained BiLSTM-CRF model.

Two modes
---------
1. PubMed mode  — search PubMed, fetch abstracts, annotate live
2. JSONL mode   — annotate pre-saved .jsonl files from the parser

Outputs (per run)
-----------------
    annotations_<timestamp>.jsonl    Doccano-importable
    entity_table_<timestamp>.csv     flat entity mention table
    highlighted_<timestamp>.html     colour-highlighted HTML
    summary_<timestamp>.json         stats overview

Typical usage
-------------
    # Annotate by PubMed search
    python -m glycovir.annotate pubmed \\
        --queries "influenza glycan sialic acid" \\
        --max 200 --email you@uni.edu

    # Annotate pre-saved .jsonl files
    python -m glycovir.annotate jsonl \\
        --input data/glycovir_output/abstracts.jsonl \\
        --checkpoint results/models/best_bilstm_crf.pt
"""

import os
import re
import json
import html
import time
import datetime
import argparse
import requests
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn

# ── reuse model classes & glycan-aware tokeniser ─────────────────────
from glycovir.train import BiLSTM_CRF, load_conll   # noqa: F401  (load_conll exported for convenience)
from glycovir.label_keywords import tokenise_with_spans


# ══════════════════════════════════════════════════════════════════════
#  LABEL COLOUR PALETTE  (synced with Doccano label config)
# ══════════════════════════════════════════════════════════════════════

LABEL_COLOURS: dict[str, tuple[str, str]] = {
    "MUTATION":           ("#E74C3C", "#ffffff"),
    "IAV_SUBTYPE":        ("#8E44AD", "#ffffff"),
    "IAV_PROTEIN":        ("#2980B9", "#ffffff"),
    "GLYCAN":             ("#27AE60", "#ffffff"),
    "GLYCAN_CHAIN":       ("#1ABC9C", "#ffffff"),
    "AMINO_ACID":         ("#F39C12", "#ffffff"),
    "HOST":               ("#D35400", "#ffffff"),
    "VIRUS":              ("#C0392B", "#ffffff"),
    "DRUG":               ("#7F8C8D", "#ffffff"),
    "RECEPTOR":           ("#16A085", "#ffffff"),
    "GLYCOSIDIC_LINKAGE": ("#F1C40F", "#ffffff"),
    "sialic acid":        ("#CE1E59", "#ffffff"),
    "_2,6":               ("#DE57A7", "#ffffff"),
    "_2,3":               ("#A66CE9", "#ffffff"),
    "Sia":                ("#69CB73", "#ffffff"),
    "H1":  ("#F15B8E", "#ffffff"),  "H2":  ("#9C9188", "#ffffff"),
    "H3":  ("#9C5D72", "#ffffff"),  "H4":  ("#B5F24A", "#000000"),
    "H5":  ("#229109", "#ffffff"),  "H6":  ("#243C5E", "#ffffff"),
    "H7":  ("#CBB53A", "#ffffff"),  "H8":  ("#97CBD4", "#ffffff"),
    "H9":  ("#232DA0", "#ffffff"),  "H10": ("#4EFE38", "#000000"),
    "H11": ("#9496BE", "#ffffff"),  "H12": ("#8B819C", "#ffffff"),
    "H13": ("#15761E", "#ffffff"),  "H14": ("#F7DD82", "#000000"),
    "H15": ("#D3B35C", "#ffffff"),  "H16": ("#DC2980", "#ffffff"),
    "H17": ("#5BCF2D", "#ffffff"),  "H18": ("#086496", "#ffffff"),
    "binding site":  ("#715165", "#ffffff"),
    "substitution":  ("#7A17C6", "#ffffff"),
    "receptor":      ("#50BF0E", "#ffffff"),
}

_DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MAX_WORD_LEN = 64
_ENTREZ_BASE  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_HEADERS      = {"User-Agent": "GlycoVirAnnotator/1.0 (academic; contact author)"}


# ══════════════════════════════════════════════════════════════════════
#  MODEL LOADER
# ══════════════════════════════════════════════════════════════════════

def load_model(checkpoint_path: str):
    """
    Load a trained BiLSTM-CRF checkpoint.

    Returns
    -------
    (model, word2idx, char2idx, tag2idx, idx2tag)
    """
    print(f"📦 Loading checkpoint from:\n   {checkpoint_path}")
    ckpt     = torch.load(checkpoint_path, map_location=_DEVICE, weights_only=False)
    word2idx = ckpt["word2idx"]
    char2idx = ckpt["char2idx"]
    tag2idx  = ckpt["tag2idx"]
    idx2tag  = ckpt["idx2tag"]

    model = BiLSTM_CRF(
        word_vocab=len(word2idx),
        char_vocab=len(char2idx),
        num_tags=len(tag2idx),
    ).to(_DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    print(f"   Tags    : {sorted(tag2idx.keys())}")
    print(f"   Best F1 : {ckpt.get('best_f1', 'N/A')}\n")
    return model, word2idx, char2idx, tag2idx, idx2tag


# ══════════════════════════════════════════════════════════════════════
#  TOKENISER & INFERENCE
# ══════════════════════════════════════════════════════════════════════

def tokenise(sentence: str) -> list[str]:
    """Glycan-aware tokeniser preserving intact IUPAC/CFG glycan chains."""
    return [tok for tok, _, _ in tokenise_with_spans(sentence)]


def _encode(tokens: list[str], word2idx: dict, char2idx: dict):
    word_ids = [word2idx.get(t.lower(), 1) for t in tokens]
    char_ids = [[char2idx.get(c, 1) for c in t[:_MAX_WORD_LEN]] for t in tokens]
    n        = len(tokens)
    word_t   = torch.tensor([word_ids], dtype=torch.long).to(_DEVICE)
    char_t   = torch.zeros(1, n, _MAX_WORD_LEN, dtype=torch.long).to(_DEVICE)
    for j, ch in enumerate(char_ids):
        l = min(len(ch), _MAX_WORD_LEN)
        char_t[0, j, :l] = torch.tensor(ch[:l])
    mask = torch.ones(1, n, dtype=torch.bool).to(_DEVICE)
    return word_t, char_t, mask


def predict_sentence(model, tokens, word2idx, char2idx, idx2tag) -> list[tuple[str, str]]:
    if not tokens:
        return []
    word_t, char_t, mask = _encode(tokens, word2idx, char2idx)
    with torch.no_grad():
        preds = model.predict(word_t, char_t, mask)[0]
    return [(tok, idx2tag.get(p, "O")) for tok, p in zip(tokens, preds)]


def bio_to_spans(tagged: list[tuple[str, str]]) -> list[dict]:
    spans, i = [], 0
    while i < len(tagged):
        tok, tag = tagged[i]
        if tag.startswith("B-"):
            label = tag[2:]
            j = i + 1
            while j < len(tagged) and tagged[j][1] == f"I-{label}":
                j += 1
            spans.append({
                "text":        " ".join(t for t, _ in tagged[i:j]),
                "label":       label,
                "start_token": i,
                "end_token":   j,
            })
            i = j
        else:
            i += 1
    return spans


def _denotations_from_spans(tokens: list[str], spans: list[dict]) -> list[dict]:
    char_idx, tcmap = 0, []
    for tok in tokens:
        tcmap.append((char_idx, char_idx + len(tok)))
        char_idx += len(tok) + 1
    return [
        {
            "span": {"begin": tcmap[s["start_token"]][0],
                     "end":   tcmap[s["end_token"] - 1][1]},
            "obj":  s["label"],
            "text": s["text"],
        }
        for s in spans
    ]


def annotate_records(
    records:  list[dict],
    model,
    word2idx: dict,
    char2idx: dict,
    idx2tag:  dict,
) -> tuple[list[dict], dict]:
    """
    Annotate a list of {"text": ..., "meta": ...} records.

    Returns
    -------
    (annotated_list, entity_counts)
    """
    annotated      = []
    entity_counts  = defaultdict(int)

    for i, rec in enumerate(records):
        tokens = tokenise(rec["text"])
        if not tokens:
            continue
        tagged = predict_sentence(model, tokens, word2idx, char2idx, idx2tag)
        spans  = bio_to_spans(tagged)
        denos  = _denotations_from_spans(tokens, spans)
        for d in denos:
            entity_counts[d["obj"]] += 1
        annotated.append({
            "text":        " ".join(tokens),
            "meta":        rec.get("meta", {}),
            "denotations": denos,
            "_spans":      spans,
        })
        if (i + 1) % 200 == 0:
            print(f"   … {i+1}/{len(records)} sentences")

    return annotated, dict(entity_counts)


# ══════════════════════════════════════════════════════════════════════
#  PUBMED FETCHER
# ══════════════════════════════════════════════════════════════════════

def _safe_get(url, params=None, timeout=30, sleep=0.35):
    try:
        r = requests.get(url, params=params, headers=_HEADERS, timeout=timeout)
        time.sleep(sleep)
        r.raise_for_status()
        return r
    except Exception as exc:
        print(f"   ⚠️  GET {url[:60]} → {exc}")
        return None


def fetch_pubmed_papers(
    queries:       list[str],
    max_per_query: int  = 200,
    email:         str  = "user@example.com",
) -> list[dict]:
    """Search PubMed and fetch abstracts for each query."""
    all_pmids: set[str] = set()
    for q in queries:
        r = _safe_get(f"{_ENTREZ_BASE}/esearch.fcgi",
                      {"db": "pubmed", "term": q, "retmax": max_per_query,
                       "retmode": "json", "email": email})
        if r:
            pmids = r.json()["esearchresult"]["idlist"]
            all_pmids.update(pmids)
            print(f"   '{q[:55]}' → {len(pmids)} PMIDs")

    pmid_list = list(all_pmids)
    papers, batch_size = [], 50
    for start in range(0, len(pmid_list), batch_size):
        batch = pmid_list[start: start + batch_size]
        r = _safe_get(f"{_ENTREZ_BASE}/efetch.fcgi",
                      {"db": "pubmed", "id": ",".join(batch), "rettype": "medline",
                       "retmode": "text", "email": email}, timeout=60)
        if r is None:
            continue
        current: dict = {}
        for line in r.text.splitlines():
            if line.startswith("PMID- "):
                if current.get("pmid"):
                    papers.append(current)
                current = {"pmid": line[6:].strip(), "title": "", "abstract": "",
                           "journal": "", "year": ""}
            elif line.startswith("TI  - "):
                current["title"] = line[6:].strip()
            elif line.startswith("AB  - "):
                current["abstract"] = line[6:].strip()
            elif line.startswith("      ") and current.get("abstract"):
                current["abstract"] += " " + line.strip()
            elif line.startswith("TA  - "):
                current["journal"] = line[6:].strip()
            elif line.startswith("DP  - "):
                current["year"] = line[6:].strip()[:4]
        if current.get("pmid"):
            papers.append(current)

    papers = [p for p in papers if p.get("abstract", "").strip()]
    print(f"   → {len(papers)} papers with abstracts\n")
    return papers


def _split_sentences(text: str) -> list[str]:
    text = re.sub(r'\b([A-Z][a-z]{1,3})\.', r'\1<DOT>', text)
    sents = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    return [s.replace("<DOT>", ".").strip() for s in sents if len(s.strip()) > 20]


def papers_to_records(papers: list[dict]) -> list[dict]:
    records = []
    for p in papers:
        for sent in _split_sentences(f"{p['title']}. {p['abstract']}"):
            records.append({
                "text": sent,
                "meta": {"pmid": p["pmid"], "title": p["title"],
                         "journal": p["journal"], "year": p["year"]},
            })
    return records


# ══════════════════════════════════════════════════════════════════════
#  OUTPUT WRITERS
# ══════════════════════════════════════════════════════════════════════

def save_jsonl(annotated: list[dict], path: str) -> None:
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for rec in annotated:
            text   = rec["text"]
            labels = [
                [d["span"]["begin"], d["span"]["end"], d["obj"]]
                for d in rec["denotations"]
                if 0 <= d["span"]["begin"] < d["span"]["end"] <= len(text)
            ]
            f.write(json.dumps({"text": text, "label": labels, "meta": rec["meta"]},
                               ensure_ascii=False) + "\n")
            count += 1
    print(f"   📁 JSONL  ({count:>6,} sentences) → {Path(path).name}")


def save_csv(annotated: list[dict], path: str) -> None:
    rows = []
    for rec in annotated:
        for span in rec.get("_spans", []):
            rows.append({
                "pmid":     rec["meta"].get("pmid", ""),
                "journal":  rec["meta"].get("journal", ""),
                "year":     rec["meta"].get("year", ""),
                "label":    span["label"],
                "entity":   span["text"],
                "sentence": rec["text"],
            })
    headers = ["pmid", "journal", "year", "label", "entity", "sentence"]
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(headers) + "\n")
        for row in rows:
            vals = [str(row.get(h, "")).replace('"', '""') for h in headers]
            f.write(",".join(f'"{v}"' for v in vals) + "\n")
    print(f"   📁 CSV    ({len(rows):>6,} entities)  → {Path(path).name}")


def _highlight_tokens(tokens_tags: list[tuple[str, str]]) -> str:
    parts, i = [], 0
    while i < len(tokens_tags):
        tok, tag = tokens_tags[i]
        if tag.startswith("B-"):
            label = tag[2:]
            j = i + 1
            while j < len(tokens_tags) and tokens_tags[j][1] == f"I-{label}":
                j += 1
            ent_text = html.escape(" ".join(t for t, _ in tokens_tags[i:j]))
            bg, fg = LABEL_COLOURS.get(label, ("#BDC3C7", "#000"))
            parts.append(
                f'<mark style="background:{bg};color:{fg};padding:1px 5px;'
                f'border-radius:3px;margin:0 2px;font-size:0.92em;"'
                f' title="{label}">{ent_text}'
                f'<sup style="font-size:0.65em;margin-left:2px;">{label}</sup></mark>'
            )
            i = j
        else:
            parts.append(html.escape(tok))
            i += 1
    return " ".join(parts)


def save_html(annotated: list[dict], entity_counts: dict, timestamp: str, path: str) -> None:
    legend = '<div style="margin:16px 0;display:flex;flex-wrap:wrap;gap:8px;">'
    for lbl, (bg, fg) in LABEL_COLOURS.items():
        legend += f'<span style="background:{bg};color:{fg};padding:3px 9px;border-radius:4px;font-size:0.85em;">{lbl}</span>'
    legend += "</div>"

    count_rows = "".join(
        f'<tr><td style="padding:3px 10px;background:{LABEL_COLOURS.get(l,("#BDC3C7","#000"))[0]};'
        f'color:{LABEL_COLOURS.get(l,("#BDC3C7","#000"))[1]};border-radius:3px;">{l}</td>'
        f'<td style="padding:3px 10px;">{c}</td></tr>'
        for l, c in sorted(entity_counts.items(), key=lambda x: -x[1])
    )
    count_table = (
        f'<table style="border-collapse:collapse;margin:12px 0;font-size:0.9em;">'
        f'<tr><th style="text-align:left;padding:3px 10px;">Label</th>'
        f'<th style="text-align:left;padding:3px 10px;">Count</th></tr>'
        f'{count_rows}</table>'
    )

    body = []
    for rec in annotated:
        tokens = rec["text"].split()
        tags   = ["O"] * len(tokens)
        ci, tcmap = 0, []
        for tok in tokens:
            tcmap.append((ci, ci + len(tok)))
            ci += len(tok) + 1
        for d in rec["denotations"]:
            for ti, (ts, te) in enumerate(tcmap):
                if ts >= d["span"]["begin"] and te <= d["span"]["end"]:
                    tags[ti] = ("B-" if ts == d["span"]["begin"] else "I-") + d["obj"]
        pmid = rec["meta"].get("pmid", "")
        pmid_html = (
            f'<a href="https://pubmed.ncbi.nlm.nih.gov/{pmid}/" target="_blank"'
            f' style="font-size:0.78em;color:#2980B9;">PMID:{pmid}</a> '
            if pmid else ""
        )
        body.append(
            f'<p style="line-height:2.4;margin:4px 0;border-bottom:1px solid #f0f0f0;padding-bottom:4px;">'
            f'<span style="font-size:0.75em;color:#aaa;margin-right:8px;">{pmid_html}</span>'
            f'{_highlight_tokens(list(zip(tokens, tags)))}</p>'
        )

    html_out = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<title>GlycoVir Annotations — {timestamp}</title>
<style>body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
max-width:980px;margin:40px auto;padding:0 20px;color:#2c3e50;}}
h1{{color:#1A5276;border-bottom:2px solid #1A5276;padding-bottom:8px;}}</style>
</head><body>
<h1>GlycoVir — Automated Glycan NER</h1>
<p style="color:#555;font-size:0.92em;">Generated: {timestamp} &nbsp;|&nbsp;
Sentences: {len(annotated):,} &nbsp;|&nbsp;
Entities: {sum(entity_counts.values()):,}</p>
{legend}{count_table}<hr style="border:none;border-top:1px solid #eee;margin:20px 0;">
{"".join(body)}
</body></html>"""

    Path(path).write_text(html_out, "utf-8")
    print(f"   📁 HTML   ({len(annotated):>6,} sentences)  → {Path(path).name}")


def save_summary(annotated: list[dict], entity_counts: dict, timestamp: str, path: str) -> None:
    summary = {
        "timestamp": timestamp,
        "total_sentences": len(annotated),
        "total_entities": sum(entity_counts.values()),
        "entity_counts": dict(sorted(entity_counts.items(), key=lambda x: -x[1])),
    }
    Path(path).write_text(json.dumps(summary, indent=2, ensure_ascii=False), "utf-8")
    print(f"   📁 JSON   (summary)              → {Path(path).name}")


# ══════════════════════════════════════════════════════════════════════
#  HIGH-LEVEL PIPELINE FUNCTIONS
# ══════════════════════════════════════════════════════════════════════

def run_pubmed_annotation(
    queries:    list[str],
    checkpoint: str,
    outdir:     str  = "results/journal_annotations",
    email:      str  = "user@example.com",
    max_papers: int  = 200,
) -> None:
    """Fetch from PubMed → annotate → save outputs."""
    Path(outdir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    model, word2idx, char2idx, tag2idx, idx2tag = load_model(checkpoint)
    papers  = fetch_pubmed_papers(queries, max_papers, email)
    records = papers_to_records(papers)
    print(f"🏷️  Annotating {len(records):,} sentences …")
    annotated, counts = annotate_records(records, model, word2idx, char2idx, idx2tag)
    _write_outputs(annotated, counts, timestamp, outdir)


def run_jsonl_annotation(
    input_files: list[str],
    checkpoint:  str,
    outdir:      str = "results/jsonl_annotations",
) -> None:
    """Load pre-saved .jsonl files → annotate → save outputs per file."""
    import glob
    Path(outdir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    model, word2idx, char2idx, tag2idx, idx2tag = load_model(checkpoint)

    expanded = []
    for pattern in input_files:
        expanded.extend(sorted(glob.glob(pattern)))
    expanded = list(dict.fromkeys(expanded))   # deduplicate, preserve order

    for fpath in expanded:
        print(f"\n{'─'*60}")
        print(f"  📂 {Path(fpath).name}")
        records = _load_jsonl(fpath)
        print(f"   Sentences : {len(records):,}")
        annotated, counts = annotate_records(records, model, word2idx, char2idx, idx2tag)
        stem = Path(fpath).stem
        _write_outputs(annotated, counts, timestamp, outdir, prefix=stem + "_")


def _load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec  = json.loads(line)
            text = rec.get("text", "").strip()
            if text:
                meta = rec.get("meta") or {k: rec[k] for k in ("pmid", "doi", "title", "journal", "year", "source") if k in rec}
                records.append({"text": text, "meta": meta})
    return records


def _write_outputs(annotated, counts, timestamp, outdir, prefix=""):
    base = Path(outdir) / f"{prefix}{timestamp}"
    print(f"\n💾 Saving outputs …")
    save_jsonl(annotated, str(base) + "_annotations.jsonl")
    save_csv(annotated,   str(base) + "_entities.csv")
    save_html(annotated, counts, timestamp, str(base) + "_highlighted.html")
    save_summary(annotated, counts, timestamp, str(base) + "_summary.json")
    print(f"\n   Entity counts:")
    for lbl, cnt in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"     {lbl:<26} {cnt:>6,}")


# ══════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════

def _cli():
    p = argparse.ArgumentParser(description="GlycoVir — automated NER annotation")
    sub = p.add_subparsers(dest="mode", required=True)

    # pubmed sub-command
    pm = sub.add_parser("pubmed", help="Fetch from PubMed and annotate")
    pm.add_argument("--queries",    nargs="+", required=True, help="PubMed search strings")
    pm.add_argument("--checkpoint", required=True,            help="Path to model .pt file")
    pm.add_argument("--outdir",     default="results/journal_annotations")
    pm.add_argument("--email",      default="user@example.com")
    pm.add_argument("--max",        type=int, default=200,    help="Max papers per query")

    # jsonl sub-command
    jl = sub.add_parser("jsonl", help="Annotate pre-saved .jsonl files")
    jl.add_argument("--input",      nargs="+", required=True, help="JSONL file paths / globs")
    jl.add_argument("--checkpoint", required=True,            help="Path to model .pt file")
    jl.add_argument("--outdir",     default="results/jsonl_annotations")

    args = p.parse_args()

    if args.mode == "pubmed":
        run_pubmed_annotation(
            queries    = args.queries,
            checkpoint = args.checkpoint,
            outdir     = args.outdir,
            email      = args.email,
            max_papers = args.max,
        )
    elif args.mode == "jsonl":
        run_jsonl_annotation(
            input_files = args.input,
            checkpoint  = args.checkpoint,
            outdir      = args.outdir,
        )


if __name__ == "__main__":
    _cli()
