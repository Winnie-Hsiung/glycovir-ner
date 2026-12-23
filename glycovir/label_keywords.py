"""
glycovir/label_keywords.py
──────────────────────────
Pre-annotation, glycan-aware tokenisation, and Doccano label-config generation
for the GlycoVir NER pipeline.

Key revisions (v2):
- Case-sensitive matching for IUPAC monosaccharide codes, mutations, and 3-letter
  amino acids (prevents false positives on English words like "the", "of", "and",
  "1H", "13C", "D2O").
- Comprehensive IUPAC/CFG glycan chain recognizer supporting linear, branched
  `(...)`/`[...]`, Unicode dashes (`–`, `−`, `→`), German `ß`, sulfated `(6S)` /
  `(SO3--6)`, parenthesized linkages `α(2-3)` / `(α2-3)`, spaced linkages,
  hyphen-linked chains, and mass-spec composition formulas.
- Longest/highest-priority overlap resolution so full glycan chains are never
  fragmented into isolated monosaccharides.
"""

from __future__ import annotations

import itertools
import json
import random
import re
import string
from pathlib import Path


# ══════════════════════════════════════════════════════════════════════
#  UNIFIED GLYCAN CHAIN GRAMMAR (IUPAC / CFG / Literature Variants)
# ══════════════════════════════════════════════════════════════════════

_DASH = r"(?:[-–—−‑→,/]|->)"
_ANOM = r"(?:alpha|beta|[αβßab])"

MONOSACCHARIDE_CORE = (
    r"(?:Neu5,9Ac2|Neu5Ac9Ac|Neu5Ac|Neu5Gc|NeuNAc|NeuNGc|NeuAc|NeuGc|"
    r"GlcNAc|GalNAc|ManNAc|AllNAc|LAltNAc|GulNAc|LIdoNAc|TalNAc|FucNAc|LFucNAc|LRhaNAc|QuiNAc|MurNAc|MurNGc|"
    r"HexNAc|LacNAc|GlcNS|GlcN|GalN|ManN|AllN|GulN|TalN|"
    r"GlcA|GalA|ManA|IdoA|LIdoA|GulA|HexA|dHex|"
    r"Sia|Neu|Kdn|Kdo|Pse|Leg|Hex|"
    r"Galf|Galp|Gal|LGal|Manp|Man|Fucp|Fuc|LFuc|Glc|Xyl|Araf|Ara|Ribf|Rib|Rha|LRha|Qui|Fruf|Fru|Hep|Lac)"
)

_PREFIX_MOD = r"(?:(?:[DL]-|(?:[234689]-O-(?:sulfo|Ac|acetyl|Me|methyl|P)|[234689]S)-))?"
_LINK_COMPACT = rf"(?:[-–—−‑])?(?:[\(\[]?{_ANOM}?\s*\(?\d\s*{_DASH}\s*\d\)?[\)\]]?|{_ANOM}\d)(?:[-–—−‑])?"
_MOD_INNER = r"(?:[234689]S|SO3[-–—−]*\d|[234689]-O-(?:sulfo|Ac|Me))"
_BRANCH_INNER = rf"(?:{_PREFIX_MOD}{MONOSACCHARIDE_CORE}(?:{_LINK_COMPACT}{_PREFIX_MOD}{MONOSACCHARIDE_CORE})*(?:{_LINK_COMPACT})?|{_MOD_INNER})"
_BRANCH_OPT = rf"(?:(?:\({_BRANCH_INNER}\)|\[{_BRANCH_INNER}\])[-–—−‑]?)*"

GLYCAN_CHAIN_PATTERNS: list[tuple[str, int]] = [
    # Repeating unit chains, e.g. Neu5Acα2-6(Galβ1-4GlcNAc)3
    (
        rf"\b{_PREFIX_MOD}{MONOSACCHARIDE_CORE}{_LINK_COMPACT}\({_PREFIX_MOD}{MONOSACCHARIDE_CORE}"
        rf"(?:{_LINK_COMPACT}{_PREFIX_MOD}{MONOSACCHARIDE_CORE})+\)(?:\d+|n)(?![A-Za-z0-9])",
        0,
    ),
    # Full linear / branched / sulfated / Unicode-dash glycan chains
    # e.g. Neu5Acα2-3Galβ1-4GlcNAc, Neu5Acα2-3Galβ1-4(Fucα1-3)GlcNAc,
    #      Manα1-3(Manα1-6)Manβ1-4GlcNAcβ1-4GlcNAc, Neu5Acα2-3Galβ1-4(6S)GlcNAc
    (
        rf"\b{_PREFIX_MOD}{MONOSACCHARIDE_CORE}"
        rf"(?:"
        rf"(?:{_LINK_COMPACT}{_BRANCH_OPT}{_PREFIX_MOD}{MONOSACCHARIDE_CORE})"
        rf"|(?:{_BRANCH_OPT}(?:\({_PREFIX_MOD}{MONOSACCHARIDE_CORE}(?:{_LINK_COMPACT}{_PREFIX_MOD}{MONOSACCHARIDE_CORE})*{_LINK_COMPACT}?\)"
        rf"|\[{_PREFIX_MOD}{MONOSACCHARIDE_CORE}(?:{_LINK_COMPACT}{_PREFIX_MOD}{MONOSACCHARIDE_CORE})*{_LINK_COMPACT}?\])[-–—−‑]?{_PREFIX_MOD}{MONOSACCHARIDE_CORE})"
        rf")+"
        rf"(?:[αβß]|b(?![A-Za-z]))?(?![A-Za-z0-9])",
        0,
    ),
    # Spaced IUPAC chains, e.g. Neu5Ac alpha2-3 Gal beta1-4 GlcNAc
    (
        rf"\b{_PREFIX_MOD}{MONOSACCHARIDE_CORE}"
        rf"(?:\s+(?:alpha|beta|[αβß])?\d\s*{_DASH}\s*\d\s+{_PREFIX_MOD}{MONOSACCHARIDE_CORE})+"
        rf"(?![A-Za-z0-9])",
        0,
    ),
    # Hyphen-linked monosaccharide chains without linkage numbers (3+ residues)
    # e.g. NeuAc-Gal-GlcNAc, Sia-Gal-GlcNAc
    (
        r"\b(?:Neu5Ac|Neu5Gc|NeuAc|NeuGc|NeuNAc|Sia|GlcNAc|GalNAc|Man|Gal|Fuc|Glc)"
        r"(?:[-–—−‑](?:Neu5Ac|Neu5Gc|NeuAc|NeuGc|NeuNAc|Sia|GlcNAc|GalNAc|Man|Gal|Fuc|Glc)){2,}"
        r"(?![A-Za-z0-9])",
        0,
    ),
    # Mass-spectrometry glycan composition formulas, e.g. NeuAc2Hex5HexNAc5Fuc, Hex5HexNAc4NeuAc2
    (
        r"\b(?=[A-Za-z0-9]*\d)"
        r"(?:(?:Neu5Ac|Neu5Gc|NeuAc|NeuGc|HexNAc|GlcNAc|GalNAc|dHex|HexA|Hex|Fuc|Man|Gal|Sia)\d+){2,}"
        r"(?:(?:Neu5Ac|Neu5Gc|NeuAc|NeuGc|HexNAc|GlcNAc|GalNAc|dHex|HexA|Hex|Fuc|Man|Gal|Sia)\d*)*"
        r"(?![A-Za-z0-9])",
        0,
    ),
    # Descriptive sialylated chain phrases
    (
        r"\b(?:α2[-–—−,][36]|alpha[- ]?2[-–—−,][36])[- ]?sialylated\s+(?:N-|O-)?(?:glycans?|oligosaccharides?|LacNAc)\b",
        re.IGNORECASE,
    ),
]

_COMPILED_GLYCAN_CHAINS = [re.compile(p, fl) for p, fl in GLYCAN_CHAIN_PATTERNS]


# ══════════════════════════════════════════════════════════════════════
#  PATTERN DICTIONARY  (pattern, regex_flags)
# ══════════════════════════════════════════════════════════════════════

PATTERNS: dict[str, list[tuple[str, int]]] = {
    "MUTATION": [
        (r"\b[ACDEFGHIKLMNPQRSTVWY]\d{2,4}[ACDEFGHIKLMNPQRSTVWY]\b", 0),              # K627E, Q226L, H275Y
        (r"\b[A-Z][a-z]{2}\d{1,4}[A-Z][a-z]{2}\b", 0),                                # Lys627Glu
        (r"\b(?:HA|NA|PB2|PB1|PA|NP|M1|M2|NS1|NS2|NEP)\d?-[A-Z]\d{1,4}[A-Z]\b", 0),  # PB2-K627E
        (r"[Δ∆][A-Z]?\d{1,4}(?:[-–]\d{1,4})?", 0),                                    # ΔR292, Δ144-146
        (r"\b\d{2,3}[ACDEFGHIKLMNPQRSTVWY]\b", 0),                                    # 627K, 226L
    ],
    "IAV_SUBTYPE": [
        (r"\bH\d{1,2}N\d{1,2}\b", 0),
        (r"\bA\(H\d{1,2}N\d{1,2}\)(?:pdm09)?\b", 0),
    ],
    "IAV_PROTEIN": [
        (r"\b(HA[0-2]?|NA|PB2|PB1(?:-F2)?|PA(?:-X)?|NP|M1|M2|NS1|NS2|NEP)\b", 0),
        (r"\b(hemagglutinin|haemagglutinin|neuraminidase|nucleoprotein)\b", re.IGNORECASE),
    ],
    "GLYCAN_CHAIN": GLYCAN_CHAIN_PATTERNS,
    "GLYCAN": [
        # Case-sensitive IUPAC monosaccharide codes (excludes 'The'/'All'/'Dig' English collisions)
        (r"\b(Glc|Galf|Galp|Gal|LGal|Manp|Man|LAlt|Gul|LIdo|Tal)\b", 0),
        (r"\b(Ribf|Rib|Araf|Ara|LAraf|LAra|Xyl|Lyx)\b", 0),
        (r"\b(Ery|Tho|Hep|Lgro-manHep|gro-manHep)\b", 0),
        (r"\b(L6dAlt|6dGul|6dTal|Fucp|Fuc|LFuc|Rha|LRha|Qui|2dGlc|dRib)\b", 0),
        (r"\b(Oli|Tyv|Asc|Abe|Col)\b", 0),
        (r"\b(GlcN|GalN|ManN|AllN|LAltN|GulN|LIdoN|TalN)\b", 0),
        (r"\b(GlcNAc|GalNAc|ManNAc|AllNAc|LAltNAc|GulNAc|LIdoNAc|TalNAc|FucNAc|LFucNAc|LRhaNAc|QuiNAc|L6dAltNAc|6dTalNAc|HexNAc)\b", 0),
        (r"\b(GlcA|GalA|ManA|AllA|LAltA|GulA|LGulA|LIdoA|TalA|IdoA|HexA)\b", 0),
        (r"\b(Sia|Neu|Neu5Ac|Neu5Gc|NeuNAc|NeuNGc|NeuAc|NeuGc|Neu5,9Ac2|6'-SLN|3'-SLN|6'-SL|3'-SL|SLN|LSTa|LSTb|LSTc|SLe[xa])\b", 0),
        (r"\b(Ery-ol|Ara-ol|Xyl-ol|Rib-ol|Glc-ol|Gal-ol|Man-ol)\b", 0),
        (r"\b(Fruf|Fru|LSor|Xulf|Sed|MurNAc|MurNGc|Kdo|Kdn|Pse|4eLeg)\b", 0),
        # Full carbohydrate / glycan names (case-insensitive)
        (r"\b(sialic\s+acids?|N-acetylneuraminic\s+acid|N-glycolylneuraminic\s+acid|neuraminic\s+acid)\b", re.IGNORECASE),
        (r"\b(sialyllactose|sialyllactosamine|sialyloligosaccharides?|sialoglycans?|sialosides?|sialyl\s+Lewis\s+[Xa]|oligosaccharides?|polysaccharides?|monosaccharides?)\b", re.IGNORECASE),
        (r"\b(N-acetylglucosamine|N-acetylgalactosamine|D-galactose|D-mannose|L-fucose|mannose|fucose|galactose|glucosamine|lactosamine|poly-LacNAc|LacNAc)\b", re.IGNORECASE),
        (r"\b(high-mannose|oligomannose|complex-type|hybrid-type)\s+(?:N-)?glycans?\b", re.IGNORECASE),
    ],
    "GLYCOSIDIC_LINKAGE": [
        (r"\b[αβß]\s*\d[-–—−→,]\d(?:-linked)?\b", 0),
        (r"[αβß]\(\d[-–—−→,]\d\)", 0),
        (r"\(\d→\d\)", 0),
        (r"\b(?:alpha|beta)[-\s]?\d[-–—−,\s]\d(?:[-\s]linked)?\b", re.IGNORECASE),
        (r"\b\d,\d-linked\b", re.IGNORECASE),
        (r"\b\d,\d-glycosidic\b", re.IGNORECASE),
        (r"\bglycosidic\s+(?:bond|linkage)s?\b", re.IGNORECASE),
        (r"\b[ON]-glycosidic(?:ally)?\b", re.IGNORECASE),
        (r"\b[ON]-linked\s+(?:glycans?|oligosaccharides?|glycosylation|sialoglycans?)\b", re.IGNORECASE),
        (r"\b[ON]-glycans?\b", 0),
        (r"\b[ON]-glycosylat(?:ion|ed)\b", re.IGNORECASE),
        (r"\b[ON]-glycopeptides?\b", re.IGNORECASE),
        (r"\b[ON]-glycoproteins?\b", re.IGNORECASE),
        (r"\bN-[Ll]inked\b", 0),
        (r"\bO-[Ll]inked\b", 0),
        (r"\bglycosylation(?:\s+sites?)?\b", re.IGNORECASE),
        (r"\bglycosylated\b", re.IGNORECASE),
        (r"\bglycan\s+shield\b", re.IGNORECASE),
        (r"\bglycans?\b", re.IGNORECASE),
        (r"\bO-fucosylat(?:ion|ed)\b", re.IGNORECASE),
        (r"\bO-fucosyltransferase\b", re.IGNORECASE),
        (r"\bO-GlcNAcylat(?:ion|ed)\b", re.IGNORECASE),
        (r"\bO-GlcNAc(?:ase|-modified|-dependent|-deficient)?\b", 0),
        (r"\bsialylat(?:ion|ed)\b", re.IGNORECASE),
        (r"\bfucosylat(?:ion|ed)\b", re.IGNORECASE),
        (r"\bsulfat(?:ion|ed)\b", re.IGNORECASE),
    ],
    "AMINO_ACID": [
        (r"\b(Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val)(?:\d{1,4})?\b", 0),
        (
            r"\b(Alanine|Arginine|Asparagine|Aspartate|Aspartic\s+acid|Cysteine|"
            r"Glutamine|Glutamate|Glutamic\s+acid|Glycine|Histidine|Isoleucine|"
            r"Leucine|Lysine|Methionine|Phenylalanine|Proline|"
            r"Serine|Threonine|Tryptophan|Tyrosine|Valine)\b",
            re.IGNORECASE,
        ),
    ],
    "HOST": [
        (
            r"\b(humans?|avian|swine|porcine|equine|canine|bovine|ferrets?|mice|murine|"
            r"feline|ducks?|chickens?|turkeys?|quails?|seals?|whales?|gulls?|poultry|wild\s+birds?)\b",
            re.IGNORECASE,
        ),
    ],
    "VIRUS": [
        (
            r"\b(influenza\s+[AB](?:\s+virus(?:es)?)?|IAVs?|IBVs?|FLUAV|HPAI|LPAI|"
            r"influenza\s+virus(?:es)?|avian\s+influenza(?:\s+virus(?:es)?)?)\b",
            re.IGNORECASE,
        ),
    ],
    "DRUG": [
        (
            r"\b(oseltamivir|zanamivir|peramivir|laninamivir|baloxavir|"
            r"amantadine|rimantadine|Tamiflu|Relenza)\b",
            re.IGNORECASE,
        ),
    ],
    "RECEPTOR": [
        (r"\b(?:SA|Sia)[αa]2[-–—−,][36](?:-linked)?\b", 0),
        (r"\b(?:sialic\s+acid|glycan|sialoglycan|human-type|avian-type)\s+receptors?\b", re.IGNORECASE),
        (r"\breceptor[- ]binding\s+(?:site|domain|pocket|specificity|preference|avidity|affinity)s?\b", re.IGNORECASE),
        (r"\bRBS\b", 0),
    ],
}

_LABEL_PRIORITY = {
    "GLYCAN_CHAIN": 4,
    "MUTATION": 3,
    "IAV_SUBTYPE": 3,
    "GLYCAN": 2,
    "GLYCOSIDIC_LINKAGE": 2,
    "RECEPTOR": 2,
    "IAV_PROTEIN": 2,
    "AMINO_ACID": 1,
    "HOST": 1,
    "VIRUS": 1,
    "DRUG": 1,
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
#  GLYCAN-AWARE TOKENISER (preserves intact glycan chain spans!)
# ══════════════════════════════════════════════════════════════════════

_WORD_TOKEN_RE = re.compile(
    r"[A-Za-z0-9αβßΔ∆]+(?:['’]s|[-–—−‑→][A-Za-z0-9αβßΔ∆]+)*|[.,;:!?()\[\]\"'/]"
)


def tokenise_with_spans(text: str) -> list[tuple[str, int, int]]:
    """
    Tokenise *text* into (token, start_char, end_char) while keeping complete
    glycan chains (including parentheses/brackets/dashes/arrows/commas) intact
    as single atomic tokens so BiLSTM-CRF + CharCNN see the full glycan chain.
    """
    # Step 1: Locate non-overlapping glycan chain spans
    chain_hits: list[tuple[int, int]] = []
    for rx in _COMPILED_GLYCAN_CHAINS:
        for m in rx.finditer(text):
            chain_hits.append((m.start(), m.end()))
    chain_hits.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
    protected: list[tuple[int, int]] = []
    for s, e in chain_hits:
        if not any(not (e <= ps or s >= pe) for ps, pe in protected):
            protected.append((s, e))
    protected.sort()

    # Step 2: Tokenise gaps around protected glycan chains
    tokens: list[tuple[str, int, int]] = []
    cursor = 0
    for ps, pe in protected:
        if ps > cursor:
            for m in _WORD_TOKEN_RE.finditer(text, cursor, ps):
                tokens.append((m.group(0), m.start(), m.end()))
        chain_tok = text[ps:pe]
        if " " in chain_tok:
            # Spaced glycan chains (e.g. "Neu5Ac alpha2-3 Gal beta1-4 GlcNAc") become multi-token B-/I- spans
            for m in re.finditer(r"\S+", chain_tok):
                tokens.append((m.group(0), ps + m.start(), ps + m.end()))
        else:
            tokens.append((chain_tok, ps, pe))
        cursor = pe

    if cursor < len(text):
        for m in _WORD_TOKEN_RE.finditer(text, cursor, len(text)):
            tokens.append((m.group(0), m.start(), m.end()))

    return tokens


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
    Apply all PATTERNS to *text* with longest/highest-priority overlap
    resolution and return PubAnnotation-style denotation dicts.
    """
    candidates: list[dict] = []

    for label, pattern_list in PATTERNS.items():
        prio = _LABEL_PRIORITY.get(label, 1)
        for item in pattern_list:
            pattern, flags = item if isinstance(item, tuple) else (item, 0)
            for m in re.finditer(pattern, text, flags):
                candidates.append({
                    "begin": m.start(),
                    "end": m.end(),
                    "obj": label,
                    "priority": prio,
                })

    # Longest span first, then highest label priority, then earliest start
    candidates.sort(key=lambda c: (-(c["end"] - c["begin"]), -c["priority"], c["begin"]))
    accepted: list[dict] = []
    for cand in candidates:
        if not any(not (cand["end"] <= a["begin"] or cand["begin"] >= a["end"]) for a in accepted):
            accepted.append(cand)

    accepted.sort(key=lambda c: c["begin"])
    return [
        {"span": {"begin": a["begin"], "end": a["end"]}, "obj": a["obj"]}
        for a in accepted
    ]


def pre_annotate_files(
    input_folder: str,
    output_folder: str | None = None,
    merge: bool = False,
) -> None:
    """Batch-annotate every .txt file in *input_folder*."""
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
    """Build a Doccano-compatible label config JSON from a plain-text keyword file."""
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)

    keywords = [
        l.strip()
        for l in Path(keyword_txt).read_text("utf-8").splitlines()
        if l.strip()
    ]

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
