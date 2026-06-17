"""
GlycoVir NER
============
Named-entity recognition pipeline for influenza A virus glycobiology literature.

Quick start
-----------
>>> from glycovir.label_keywords import pre_annotate_files, generate_label_config
>>> from glycovir.train import run_training
>>> from glycovir.annotate import run_pubmed_annotation, run_jsonl_annotation
"""

__version__ = "1.0.0"
__author__  = "GlycoVir Project"

from glycovir.label_keywords import (
    PATTERNS,
    pre_annotate,
    pre_annotate_files,
    generate_label_config,
)
from glycovir.train import (
    load_conll,
    run_training,
    BiLSTM_CRF,
    CRF,
    CharCNN,
)
from glycovir.annotate import (
    load_model,
    annotate_records,
    run_pubmed_annotation,
    run_jsonl_annotation,
)

__all__ = [
    "PATTERNS",
    "pre_annotate",
    "pre_annotate_files",
    "generate_label_config",
    "load_conll",
    "run_training",
    "BiLSTM_CRF",
    "CRF",
    "CharCNN",
    "load_model",
    "annotate_records",
    "run_pubmed_annotation",
    "run_jsonl_annotation",
]
