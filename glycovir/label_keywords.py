"""
glycovir/label_keywords.py
──────────────────────────
Pre-annotation and Doccano label-config generation for the GlycoVir NER pipeline.

Two entry points
----------------
1. pre_annotate_files()  — apply regex patterns to .txt files → Doccano-ready .jsonl
2. generate_label_config() — build a Doccano label JSON from a keyword .txt file

Typical usage
-------------
    from glycovir.label_keywords import pre_annotate_files, generate_label_config

    # Step A — keyword labels (import once into your Doccano project)
    generate_label_config(
        keyword_txt  = "data/IAV_dictionary.txt",
        output_json  = "configs/doccano_labels.json",
    )

    # Step B — pre-annotate raw sentences so Doccano shows suggestions
    pre_annotate_files(
        input_folder  = "data/raw_text/",
        output_folder = "data/pre_annotated/",
        merge         = True,
    )
"""

import re
import json
import itertools
import random
import string
from pathlib import Path


# ══════════════════════════════════════════════════════════════════════
#  PATTERN DICTIONARY
#  Edit or extend these as your annotation schema evolves.
# ══════════════════════════════════════════════════════════════════════

PATTERNS: dict[str, list[str]] = {

    # ── Protein-level mutations ───────────────────────────────────────
    "MUTATION": [
        r'\b[A-Z]\d{1,4}[A-Z]\b',                          # K627E
        r'\b[A-Z][a-z]{2}\d{1,4}[A-Z][a-z]{2}\b',         # Lys627Glu
        r'\b[A-Z]{1,4}\d?-[A-Z]\d{1,4}[A-Z]\b',           # PB2-K627E
        r'[ΔΔ][A-Z]?\d{1,4}(?:-\d{1,4})?',                # ΔR292, Δ144-146
        r'\b\d{1,4}[A-Z]\b',                               # 627K
    ],

    # ── Influenza A subtypes ──────────────────────────────────────────
    "IAV_SUBTYPE": [
        r'\bH\d{1,2}N\d{1,2}\b',                           # H1N1, H3N2
    ],

    # ── Influenza A proteins ──────────────────────────────────────────
    "IAV_PROTEIN": [
        r'\b(HA|NA|PB2|PB1|PA|NP|M1|M2|NS1|NS2|NEP)\b',
    ],

    # ── Glycan monosaccharide residues ────────────────────────────────
    "GLYCAN": [
        r'\b(Glc|Galf|Gal|LGal|Man|All|LAlt|Gul|LIdo|Tal)\b',
        r'\b(Ribf|Rib|Araf|Ara|LAraf|LAra|Xyl|Lyx)\b',
        r'\b(Ery|Tho)\b',
        r'\b(Hep|Lgro-manHep|gro-manHep)\b',
        r'\b(L6dAlt|6dGul|6dTal|Fuc|LFuc|Rha|LRha|Qui|2dGlc|dRib)\b',
        r'\b(Oli|Tyv|Asc|Abe|Par|Dig|Col)\b',
        r'\b(GlcN|GalN|ManN|AllN|LAltN|GulN|LIdoN|TalN)\b',
        r'\b(GlcNAc|GalNAc|ManNAc|AllNAc|LAltNAc|GulNAc|'
        r'LIdoNAc|TalNAc|FucNAc|LFucNAc|LRhaNAc|QuiNAc|'
        r'L6dAltNAc|6dTalNAc)\b',
        r'\b(GlcA|GalA|ManA|AllA|LAltA|GulA|LGulA|LIdoA|TalA)\b',
        r'\b(Sia|Neu|Neu5Ac|Neu5Gc|NeuAc|NeuGc)\b',
        r'\b(sialic\s+acid|N-acetylneuraminic\s+acid|neuraminic\s+acid)\b',
        r'\b(Ery-ol|Ara-ol|Xyl-ol|Rib-ol|Glc-ol|Gal-ol|Man-ol)\b',
        r'\b(Psi|Fruf|Fru|LSor|Tag|Xulf|Sed)\b',
        r'\b(Api|Bac|The|Aco|LAco|Cym|Mur|MurNAc|MurNGc|'
        r'Dha|Kdo|Kdn|Pse|Aci|Leg|4eLeg)\b',
    ],

    # ── Glycan chains (chained residue codes, e.g. Neu5Ac2-3Gal1-4GlcNAc) ──
    "GLYCAN_CHAIN": [
        r'\b(?:[A-Z][a-z]*\d*(?:Ac|Gc)?(?:\d-\d)?){2,}\b',
        r'\b[A-Z][a-z]+\d?-\d-[A-Z][a-z]+\d?-\d-[A-Z][a-z]+\b',
    ],

    # ── Glycosidic linkages and glycosylation terminology ─────────────
    "GLYCOSIDIC_LINKAGE": [
        r'\b[αβ]\d-\d\b',
        r'[αβ]\(\d[→\-]\d\)',
        r'\(\d→\d\)',
        r'\(\d-\d\)',
        r'\b\d,\d-linked\b',
        r'\b\d,\d-glycosidic\b',
        r'\b(alpha|beta)[- ]\d[- ]\d[- ]linked\b',
        r'\b[αβ]\d-\d-linked\b',
        r'\bglycosidic\s+(?:bond|linkage)\b',
        r'\b[A-Z][a-z]+\d?[αβ]\d-\d[A-Z][a-z]+\b',
        r'\b[ON]-glycosidic\b',
        r'\b[ON]-linked\s+glycan\b',
        r'\b[ON]-glycan\b',
        r'\b[ON]-glycosylation\b',
        r'\bN-glycosylation\b',
        r'\bglycosylation\b',
        r'\bglycosylated\b',
        r'\bglycans?\b',
        r'\bN-glycosylat(?:ion|ed)\b',
        r'\bN-glycans?\b',
        r'\bN-[Ll]inked\b',
        r'\bN-glycopeptides?\b',
        r'\bN-glycoproteins?\b',
        r'\bN-glycosidic\b',
        r'\bn-oligosaccharides?\b',
        r'\bO-glycosylat(?:ion|ed)\b',
        r'\bO-glycans?\b',
        r'\bO-[Ll]inked\b',
        r'\bO-glycosidic(?:ally)?\b',
        r'\bO-β\s*-linked\b',
        r'\bo-fuco-oligomers?\b',
        r'\bO-fucosidically\b',
        r'\bO-fucosylat(?:ion|ed)\b',
        r'\bO-[Ff]ucosylation\b',
        r'\bO-fucosyltransferase\b',
        r'\bo-fuco-xylo-glucurono-mannan\b',
        r'\bO-galloyl-beta-[Dd]-[Gg]lucose\b',
        r'\bO-GlcNAc\b',
        r'\bO\s*-GlcNAc-Akt1\b',
        r'\bO-GlcNAcase\b',
        r'\bO-GlcNAc-deficient\b',
        r'\bO-GlcNAc-dependent\b',
        r'\bO-GlcNAc-modification\b',
        r'\bO-GlcNAc-modif(?:ied|ies)\b',
        r'\bO-GlcNAc-occupied\b',
        r'\bO-GlcNAc/phosphate\b',
        r'\bO-GlcNAcylat(?:ion|ed)\b',
        r'\bO-GlcNAcylation-defective\b',
        r'\bO-GlcNAcylation-dependent\b',
        r'\bO-GlcNAcylation(?:mediated|-mediated)\b',
    ],

    # ── Amino acids ───────────────────────────────────────────────────
    "AMINO_ACID": [
        r'\b(Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|'
        r'Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val)\b',
        r'\b(Alanine|Arginine|Asparagine|Aspartate|Cysteine|'
        r'Glutamine|Glutamate|Glycine|Histidine|Isoleucine|'
        r'Leucine|Lysine|Methionine|Phenylalanine|Proline|'
        r'Serine|Threonine|Tryptophan|Tyrosine|Valine)\b',
    ],

    # ── Host species ──────────────────────────────────────────────────
    "HOST": [
        r'\b(human|avian|swine|porcine|equine|canine|'
        r'feline|duck|chicken|turkey|quail|seal|whale)\b',
    ],

    # ── Virus names ───────────────────────────────────────────────────
    "VIRUS": [
        r'\b(influenza\s+[AB]|IAV|IBV|FLUAV|influenza\s+virus|'
        r'influenza\s+A\s+virus)\b',
    ],

    # ── Antiviral drugs ───────────────────────────────────────────────
    "DRUG": [
        r'\b(oseltamivir|zanamivir|peramivir|baloxavir|'
        r'amantadine|rimantadine|Tamiflu|Relenza)\b',
    ],

    # ── Sialic acid receptors ─────────────────────────────────────────
    "RECEPTOR": [
        r'\bα2-[36]-linked\b',
        r'\bα2-[36]\b',
        r'\b(sialic\s+acid\s+receptor|SAα2-[36])\b',
    ],
}

# ── Doccano colour palette for core NER labels ────────────────────────
_CORE_LABEL_STYLES: list[dict] = [
    {"text": "MUTATION",           "background_color": "#E74C3C", "text_color": "#ffffff"},
    {"text": "IAV_SUBTYPE",        "background_color": "#8E44AD", "text_color": "#ffffff"},
    {"text": "IAV_PROTEIN",        "background_color": "#2980B9", "text_color": "#ffffff"},
    {"text": "GLYCAN",             "background_color": "#27AE60", "text_color": "#ffffff"},
    {"text": "GLYCAN_CHAIN",       "background_color": "#1ABC9C", "text_color": "#ffffff"},
    {"text": "AMINO_ACID",         "background_color": "#F39C12", "text_color": "#ffffff"},
    {"text": "HOST",               "background_color": "#D35400", "text_color": "#ffffff"},
    {"text": "VIRUS",              "background_color": "#C0392B", "text_color": "#ffffff"},
    {"text": "DRUG",               "background_color": "#7F8C8D", "text_color": "#ffffff"},
    {"text": "RECEPTOR",           "background_color": "#16A085", "text_color": "#ffffff"},
    {"text": "GLYCOSIDIC_LINKAGE", "background_color": "#F1C40F", "text_color": "#000000"},
]


# ══════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════

def _generate_suffix_key_pool(count: int) -> list[str]:
    """Generate `count` unique suffix-key strings: a-z, 0-9, then aa, ab …"""
    pool: list[str] = []
    chars = string.ascii_lowercase + string.digits
    for level in range(1, 4):
        for combo in itertools.product(chars, repeat=level):
            pool.append("".join(combo))
            if len(pool) == count:
                return pool
    return pool


def _random_colour() -> str:
    return "#{:06X}".format(random.randint(0, 0xFFFFFF))


# ══════════════════════════════════════════════════════════════════════
#  PUBLIC API
# ══════════════════════════════════════════════════════════════════════

def pre_annotate(text: str) -> list[dict]:
    """
    Apply all PATTERNS to *text* and return a list of PubAnnotation-style
    denotation dicts, sorted by span begin position.

    Example output
    --------------
    [
        {"span": {"begin": 0, "end": 3}, "obj": "IAV_PROTEIN"},
        {"span": {"begin": 20, "end": 25}, "obj": "GLYCAN"},
    ]
    """
    denotations: list[dict] = []
    seen_spans: set[tuple[int, int]] = set()

    for label, pattern_list in PATTERNS.items():
        for pattern in pattern_list:
            for m in re.finditer(pattern, text, re.IGNORECASE):
                span = (m.start(), m.end())
                if span not in seen_spans:
                    seen_spans.add(span)
                    denotations.append({
                        "span": {"begin": m.start(), "end": m.end()},
                        "obj":  label,
                    })

    denotations.sort(key=lambda x: x["span"]["begin"])
    return denotations


def pre_annotate_files(
    input_folder: str,
    output_folder: str | None = None,
    merge: bool = False,
) -> None:
    """
    Batch-annotate every .txt file in *input_folder*.

    Parameters
    ----------
    input_folder  : directory containing plain-text .txt files
                    (one sentence per line is recommended)
    output_folder : where to write the .jsonl output files
                    (default: input_folder/pre_annotated/)
    merge         : if True, also write a single combined_annotated.jsonl
    """
    in_path  = Path(input_folder)
    out_path = Path(output_folder) if output_folder else in_path / "pre_annotated"
    out_path.mkdir(parents=True, exist_ok=True)

    txt_files = sorted(in_path.glob("*.txt"))
    if not txt_files:
        print(f"⚠️  No .txt files found in {in_path}")
        return

    print(f"📂 Found {len(txt_files)} .txt file(s)  →  {out_path}\n")

    total_lines    = 0
    total_entities = 0
    summary        = []

    merged_handle = None
    if merge:
        merged_path   = out_path / "combined_annotated.jsonl"
        merged_handle = open(merged_path, "w", encoding="utf-8")

    for txt_file in txt_files:
        try:
            lines = [l.strip() for l in txt_file.read_text("utf-8").splitlines() if l.strip()]
            file_entities = 0
            dest = out_path / (txt_file.stem + "_annotated.jsonl")

            with open(dest, "w", encoding="utf-8") as out_f:
                for line in lines:
                    record = {
                        "text":        line,
                        "meta":        {"source": txt_file.name},
                        "denotations": pre_annotate(line),
                    }
                    json_line = json.dumps(record, ensure_ascii=False) + "\n"
                    out_f.write(json_line)
                    if merged_handle:
                        merged_handle.write(json_line)
                    file_entities += len(record["denotations"])

            total_lines    += len(lines)
            total_entities += file_entities
            summary.append((txt_file.name, len(lines), file_entities))
            print(f"  ✅ {txt_file.name:<45} {len(lines):>5} lines  {file_entities:>6} entities")

        except Exception as exc:
            print(f"  ❌ {txt_file.name} — {exc}")

    if merged_handle:
        merged_handle.close()
        print(f"\n📄 Merged → {merged_path}")

    # Summary log
    log = out_path / "annotation_summary.json"
    log.write_text(json.dumps({
        "total_files":    len(txt_files),
        "total_lines":    total_lines,
        "total_entities": total_entities,
        "files": [{"file": n, "lines": l, "entities": e} for n, l, e in summary],
    }, indent=4), "utf-8")

    print(f"\n{'─'*58}")
    print(f"  Files      : {len(txt_files)}")
    print(f"  Lines      : {total_lines}")
    print(f"  Entities   : {total_entities}")
    print(f"  Summary    : {log}")
    print(f"{'─'*58}")


def generate_label_config(
    keyword_txt: str,
    output_json: str,
    include_core_labels: bool = True,
) -> None:
    """
    Build a Doccano-compatible label config JSON from a plain-text keyword file.

    Parameters
    ----------
    keyword_txt         : path to a .txt file with one keyword per line
    output_json         : path to write the resulting JSON label config
    include_core_labels : if True, the 11 core NER labels are prepended
                          with reserved suffix keys a–k
    """
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)

    keywords = [
        l.strip()
        for l in Path(keyword_txt).read_text("utf-8").splitlines()
        if l.strip()
    ]

    # Suffix keys a–k are reserved for core labels; keywords start after
    reserved = len(_CORE_LABEL_STYLES)
    key_pool = _generate_suffix_key_pool(reserved + len(keywords))
    kw_keys  = key_pool[reserved:]

    keyword_labels = [
        {
            "text":             kw,
            "suffix_key":       kw_keys[i] if i < len(kw_keys) else None,
            "background_color": _random_colour(),
            "text_color":       _random_colour(),
        }
        for i, kw in enumerate(keywords)
    ]

    combined: list[dict] = []
    if include_core_labels:
        core = [dict(lbl) for lbl in _CORE_LABEL_STYLES]
        for i, lbl in enumerate(core):
            lbl["suffix_key"] = key_pool[i]
        combined = core

    combined += keyword_labels

    Path(output_json).write_text(
        json.dumps(combined, indent=4, ensure_ascii=False), "utf-8"
    )

    with_key    = sum(1 for x in combined if x.get("suffix_key"))
    without_key = len(combined) - with_key

    print(f"✅ Label config saved → {output_json}")
    print(f"   Core labels    : {len(_CORE_LABEL_STYLES) if include_core_labels else 0}")
    print(f"   Keyword labels : {len(keyword_labels)}")
    print(f"   With shortcut  : {with_key}")
    print(f"   Without key    : {without_key}  (still importable into Doccano)")
