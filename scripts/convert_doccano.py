"""
scripts/convert_doccano.py
──────────────────────────
Convert a Doccano JSONL export  →  CoNLL-2003 BIO format,
ready to feed into  glycovir/train.py.

Usage
-----
    python scripts/convert_doccano.py \\
        --input  data/doccano_export.jsonl \\
        --output data/processed/glycan_ner.conll

Supported Doccano export formats
---------------------------------
    A) Native Doccano   {"text": ..., "label": [[s, e, "TAG"], ...]}
    B) PubAnnotation    {"text": ..., "denotations": [{"span": {"begin":s,"end":e}, "obj":"TAG"}]}
    C) meta.denotations {"text": ..., "meta": {"denotations": [...]}}
"""

import json
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from glycovir.label_keywords import tokenise_with_spans


def _extract_spans(record: dict) -> list[tuple[int, int, str]]:
    """Return (start, end, label) triples from any supported format."""
    # A — Doccano native
    if "label" in record:
        return [(s, e, l) for s, e, l in record["label"]]

    # B — PubAnnotation denotations at top level
    if "denotations" in record:
        return [(d["span"]["begin"], d["span"]["end"], d["obj"])
                for d in record["denotations"]]

    # C — denotations nested inside meta
    if "meta" in record and "denotations" in record.get("meta", {}):
        return [(d["span"]["begin"], d["span"]["end"], d["obj"])
                for d in record["meta"]["denotations"]]

    return []


def convert(jsonl_path: str, conll_path: str, preview: int = 3) -> None:
    Path(conll_path).parent.mkdir(parents=True, exist_ok=True)

    total, skipped = 0, 0
    label_counts: dict[str, int] = {}

    with open(jsonl_path, encoding="utf-8") as fin, \
         open(conll_path, "w", encoding="utf-8") as fout:

        for lineno, raw in enumerate(fin, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                print(f"   ⚠️  Line {lineno}: {exc}")
                continue

            text = record.get("text", "").strip()
            if not text:
                skipped += 1
                continue

            spans = _extract_spans(record)
            total += 1

            # Glycan-aware tokeniser so entities touching parentheses/punctuation
            # (e.g. "(Neu5Acα2-3Galβ1-4GlcNAc).") are preserved accurately.
            tok_spans      = tokenise_with_spans(text)
            tokens         = [t for t, _, _ in tok_spans]
            bio_tags       = ["O"] * len(tokens)

            for start, end, label in spans:
                matched_indices = [
                    i for i, (_, ts, te) in enumerate(tok_spans)
                    if ts >= start and te <= end
                ]
                if not matched_indices:
                    # Fallback: partial overlap for single-token boundaries
                    matched_indices = [
                        i for i, (_, ts, te) in enumerate(tok_spans)
                        if ts < end and te > start and (min(te, end) - max(ts, start)) / max(te - ts, 1) >= 0.5
                    ]
                if matched_indices:
                    label_counts[label] = label_counts.get(label, 0) + 1
                    for k, idx in enumerate(matched_indices):
                        bio_tags[idx] = ("B-" if k == 0 else "I-") + label

            for tok, tag in zip(tokens, bio_tags):
                fout.write(f"{tok} {tag}\n")
            fout.write("\n")

    print(f"\n✅ Conversion complete")
    print(f"   Sentences  : {total}")
    print(f"   Skipped    : {skipped}")
    print(f"   Output     : {conll_path}")
    print(f"\n📊 Label counts:")
    for label, count in sorted(label_counts.items(), key=lambda x: -x[1]):
        print(f"   {label:<22} {count}")

    # Quick preview
    if preview > 0:
        print(f"\n🔎 First {preview} sentences:\n")
        seen = 0
        with open(conll_path, encoding="utf-8") as f:
            for line in f:
                print(line, end="")
                if line == "\n":
                    seen += 1
                    if seen >= preview:
                        break


def _cli():
    p = argparse.ArgumentParser(
        description="Convert Doccano JSONL export → CoNLL BIO format"
    )
    p.add_argument("--input",   required=True, help="Doccano JSONL export file")
    p.add_argument("--output",  required=True, help="Output CoNLL file path")
    p.add_argument("--preview", type=int, default=3,
                   help="Number of sentences to print after conversion (default: 3)")
    args = p.parse_args()
    convert(args.input, args.output, args.preview)


if __name__ == "__main__":
    _cli()
