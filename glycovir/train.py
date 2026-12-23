"""
glycovir/train.py
─────────────────
BiLSTM-CRF NER training pipeline for the GlycoVir project.

Workflow
--------
    CoNLL file  →  vocab  →  BiLSTM-CRF  →  train / evaluate  →  checkpoint

Typical usage
-------------
    python -m glycovir.train \\
        --conll  data/processed/glycan_ner.conll \\
        --outdir results/

Or from Python:
    from glycovir.train import run_training
    run_training(conll_file="data/processed/glycan_ner.conll", outdir="results/")
"""

import os
import json
import random
import argparse
from datetime import datetime
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader

try:
    import pandas as pd
    _PANDAS = True
except ImportError:
    _PANDAS = False

try:
    from sklearn.model_selection import train_test_split
    from seqeval.metrics import classification_report, f1_score as seq_f1
except ImportError as exc:
    raise ImportError(
        "Missing dependency: pip install scikit-learn seqeval\n"
        f"Original error: {exc}"
    )


# ══════════════════════════════════════════════════════════════════════
#  HYPER-PARAMETERS  (override via run_training() kwargs or CLI flags)
# ══════════════════════════════════════════════════════════════════════

DEFAULTS = dict(
    seed        = 42,
    batch_size  = 32,
    epochs      = 30,
    lr          = 1e-3,
    word_embed  = 100,
    char_embed  = 30,
    char_out    = 50,
    hidden_dim  = 256,
    dropout     = 0.5,
    max_word_len= 64,
)


# ══════════════════════════════════════════════════════════════════════
#  MODEL COMPONENTS
# ══════════════════════════════════════════════════════════════════════

class CRF(nn.Module):
    """Pure-PyTorch CRF layer (no external package required)."""

    def __init__(self, num_tags: int, batch_first: bool = True):
        super().__init__()
        self.num_tags          = num_tags
        self.batch_first       = batch_first
        self.transitions       = nn.Parameter(torch.randn(num_tags, num_tags) * 0.1)
        self.start_transitions = nn.Parameter(torch.randn(num_tags) * 0.1)
        self.end_transitions   = nn.Parameter(torch.randn(num_tags) * 0.1)

    # ── forward algorithm (partition function) ────────────────────────
    def _forward_alg(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        _, seq_len, _ = emissions.shape
        score = self.start_transitions + emissions[:, 0]
        for t in range(1, seq_len):
            next_score = torch.logsumexp(
                score.unsqueeze(2) + self.transitions + emissions[:, t].unsqueeze(1),
                dim=1,
            )
            score = torch.where(mask[:, t].unsqueeze(1), next_score, score)
        return torch.logsumexp(score + self.end_transitions, dim=1)

    # ── gold-sequence score ───────────────────────────────────────────
    def _score_sentence(
        self,
        emissions: torch.Tensor,
        tags:      torch.Tensor,
        mask:      torch.Tensor,
    ) -> torch.Tensor:
        _, seq_len, _ = emissions.shape
        score  = self.start_transitions[tags[:, 0]]
        score += emissions[:, 0].gather(1, tags[:, 0].unsqueeze(1)).squeeze(1)
        for t in range(1, seq_len):
            active  = mask[:, t].float()
            score  += self.transitions[tags[:, t - 1], tags[:, t]] * active
            score  += emissions[:, t].gather(1, tags[:, t].unsqueeze(1)).squeeze(1) * active
        last_idx  = mask.long().sum(1) - 1
        last_tags = tags.gather(1, last_idx.unsqueeze(1)).squeeze(1)
        return score + self.end_transitions[last_tags]

    def forward(
        self,
        emissions: torch.Tensor,
        tags:      torch.Tensor,
        mask:      torch.Tensor | None = None,
        reduction: str = "mean",
    ) -> torch.Tensor:
        if mask is None:
            mask = torch.ones(emissions.shape[:2], dtype=torch.bool, device=emissions.device)
        llh = self._score_sentence(emissions, tags, mask) - self._forward_alg(emissions, mask)
        return llh.mean() if reduction == "mean" else llh.sum()

    def decode(self, emissions: torch.Tensor, mask: torch.Tensor | None = None) -> list[list[int]]:
        if mask is None:
            mask = torch.ones(emissions.shape[:2], dtype=torch.bool, device=emissions.device)
        batch_size, seq_len, _ = emissions.shape
        score   = self.start_transitions + emissions[:, 0]
        history = []
        for t in range(1, seq_len):
            next_score = score.unsqueeze(2) + self.transitions + emissions[:, t].unsqueeze(1)
            best_score, best_prev = next_score.max(dim=1)
            history.append(best_prev)
            score = torch.where(mask[:, t].unsqueeze(1), best_score, score)
        score += self.end_transitions
        paths = []
        for b in range(batch_size):
            n = mask[b].sum().item()
            _, best_last = score[b].max(dim=0)
            path = [best_last.item()]
            for hist in reversed(history[:n - 1]):
                best_last = hist[b][best_last]
                path.append(best_last.item())
            path.reverse()
            paths.append(path)
        return paths


class CharCNN(nn.Module):
    """Character-level CNN encoder."""

    def __init__(
        self,
        vocab_size:  int,
        embed_dim:   int = DEFAULTS["char_embed"],
        out_channels:int = DEFAULTS["char_out"],
        kernel_size: int = 3,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv  = nn.Conv1d(embed_dim, out_channels, kernel_size, padding=1)
        self.pool  = nn.AdaptiveMaxPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.embed(x).permute(0, 2, 1)
        return self.pool(torch.relu(self.conv(e))).squeeze(-1)


class BiLSTM_CRF(nn.Module):
    """
    Bidirectional LSTM with character CNN features and a CRF output layer.

    Architecture
    ------------
    word embedding  ──┐
                      ├──► BiLSTM ──► linear ──► CRF
    char CNN        ──┘
    """

    def __init__(
        self,
        word_vocab: int,
        char_vocab: int,
        num_tags:   int,
        word_embed: int = DEFAULTS["word_embed"],
        char_out:   int = DEFAULTS["char_out"],
        hidden_dim: int = DEFAULTS["hidden_dim"],
        dropout:    float = DEFAULTS["dropout"],
    ):
        super().__init__()
        self.word_embed = nn.Embedding(word_vocab, word_embed, padding_idx=0)
        self.char_cnn   = CharCNN(char_vocab)
        self.dropout    = nn.Dropout(dropout)
        self.bilstm     = nn.LSTM(
            word_embed + char_out,
            hidden_dim // 2,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout,
        )
        self.hidden2tag = nn.Linear(hidden_dim, num_tags)
        self.crf        = CRF(num_tags, batch_first=True)

    def _get_emissions(self, word_ids: torch.Tensor, char_ids: torch.Tensor) -> torch.Tensor:
        we      = self.word_embed(word_ids)
        B, S, W = char_ids.shape
        ce      = self.char_cnn(char_ids.view(B * S, W)).view(B, S, -1)
        x, _    = self.bilstm(self.dropout(torch.cat([we, ce], dim=-1)))
        return self.hidden2tag(self.dropout(x))

    def loss(
        self,
        word_ids: torch.Tensor,
        char_ids: torch.Tensor,
        tags:     torch.Tensor,
        mask:     torch.Tensor,
    ) -> torch.Tensor:
        return -self.crf(self._get_emissions(word_ids, char_ids), tags, mask=mask, reduction="mean")

    def predict(
        self,
        word_ids: torch.Tensor,
        char_ids: torch.Tensor,
        mask:     torch.Tensor,
    ) -> list[list[int]]:
        return self.crf.decode(self._get_emissions(word_ids, char_ids), mask=mask)


# ══════════════════════════════════════════════════════════════════════
#  DATASET
# ══════════════════════════════════════════════════════════════════════

class NERDataset(Dataset):
    def __init__(self, sentences, word2idx, char2idx, tag2idx, max_word_len=30):
        self.sentences   = sentences
        self.word2idx    = word2idx
        self.char2idx    = char2idx
        self.tag2idx     = tag2idx
        self.max_word_len= max_word_len

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        sentence = self.sentences[idx]
        word_ids = [self.word2idx.get(w.lower(), 1) for w, _ in sentence]
        char_ids = [[self.char2idx.get(c, 1) for c in w[:self.max_word_len]] for w, _ in sentence]
        o_idx    = self.tag2idx.get("O", 0)
        tag_ids  = [self.tag2idx.get(t, o_idx) for _, t in sentence]
        return word_ids, char_ids, tag_ids


def _collate_fn(batch, max_word_len=30):
    word_seqs, char_seqs, tag_seqs = zip(*batch)
    max_seq = max(len(s) for s in word_seqs)

    word_pad = torch.zeros(len(batch), max_seq, dtype=torch.long)
    for i, s in enumerate(word_seqs):
        word_pad[i, :len(s)] = torch.tensor(s)

    char_pad = torch.zeros(len(batch), max_seq, max_word_len, dtype=torch.long)
    for i, sent_chars in enumerate(char_seqs):
        for j, ch_seq in enumerate(sent_chars):
            l = min(len(ch_seq), max_word_len)
            char_pad[i, j, :l] = torch.tensor(ch_seq[:l])

    tag_pad = torch.zeros(len(batch), max_seq, dtype=torch.long)
    for i, t in enumerate(tag_seqs):
        tag_pad[i, :len(t)] = torch.tensor(t)

    mask = torch.zeros(len(batch), max_seq, dtype=torch.bool)
    for i, s in enumerate(word_seqs):
        mask[i, :len(s)] = True

    return word_pad, char_pad, tag_pad, mask


# ══════════════════════════════════════════════════════════════════════
#  CONLL LOADER
# ══════════════════════════════════════════════════════════════════════

def load_conll(path: str) -> list[list[tuple[str, str]]]:
    """
    Read a CoNLL-2003 BIO file.

    Returns
    -------
    List of sentences; each sentence is a list of (token, BIO-tag) pairs.
    """
    sentences, current = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip()
            if line == "":
                if current:
                    sentences.append(current)
                    current = []
            else:
                parts = line.split()
                if len(parts) == 2:
                    current.append((parts[0], parts[1]))
    if current:
        sentences.append(current)
    return sentences


# ══════════════════════════════════════════════════════════════════════
#  EVALUATION
# ══════════════════════════════════════════════════════════════════════

def evaluate(model, loader, idx2tag, device, split_name="Dev", report_path=None):
    model.eval()
    all_true, all_pred = [], []

    with torch.no_grad():
        for word_ids, char_ids, tags, mask in loader:
            word_ids = word_ids.to(device)
            char_ids = char_ids.to(device)
            mask     = mask.to(device)
            preds    = model.predict(word_ids, char_ids, mask)

            for pred_seq, true_seq, m in zip(preds, tags, mask):
                length    = m.sum().item()
                all_pred.append([idx2tag[p] for p in pred_seq[:length]])
                all_true.append([idx2tag[t.item()] for t in true_seq[:length]])

    f1     = seq_f1(all_true, all_pred)
    report = classification_report(all_true, all_pred)
    print(f"\n📊 {split_name} Evaluation\n{report}")

    if report_path:
        Path(report_path).write_text(
            f"{split_name} Classification Report\n{'='*60}\n\n{report}\n\nF1: {f1:.4f}\n",
            "utf-8",
        )
    return f1, all_true, all_pred, report


# ══════════════════════════════════════════════════════════════════════
#  MAIN TRAINING FUNCTION
# ══════════════════════════════════════════════════════════════════════

def run_training(
    conll_file:  str,
    outdir:      str  = "results",
    seed:        int  = DEFAULTS["seed"],
    batch_size:  int  = DEFAULTS["batch_size"],
    epochs:      int  = DEFAULTS["epochs"],
    lr:          float= DEFAULTS["lr"],
    word_embed:  int  = DEFAULTS["word_embed"],
    char_embed:  int  = DEFAULTS["char_embed"],
    char_out:    int  = DEFAULTS["char_out"],
    hidden_dim:  int  = DEFAULTS["hidden_dim"],
    dropout:     float= DEFAULTS["dropout"],
    max_word_len:int  = DEFAULTS["max_word_len"],
) -> None:
    """
    Full training pipeline.

    Parameters
    ----------
    conll_file   : path to CoNLL BIO file (output of convert_doccano.py)
    outdir       : directory for models, reports, and logs
    """
    random.seed(seed)
    torch.manual_seed(seed)

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    model_dir  = Path(outdir) / "models"
    result_dir = Path(outdir) / "reports"
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    model_path      = model_dir / "best_bilstm_crf.pt"
    dev_report_path = result_dir / f"dev_report_{timestamp}.txt"
    test_report_path= result_dir / f"test_report_{timestamp}.txt"
    summary_path    = result_dir / f"run_summary_{timestamp}.json"
    log_path        = result_dir / f"training_log_{timestamp}.csv"

    print(f"\n🖥️  Device  : {device}")
    print(f"📂 CoNLL   : {conll_file}")
    print(f"📁 Output  : {outdir}\n")

    # ── Load & split ──────────────────────────────────────────────────
    print("📂 Loading CoNLL …")
    all_sents = load_conll(conll_file)
    print(f"   Total sentences : {len(all_sents)}")

    train_sents, temp = train_test_split(all_sents, test_size=0.20, random_state=seed)
    dev_sents, test_sents = train_test_split(temp, test_size=0.50, random_state=seed)
    print(f"   Train {len(train_sents)} | Dev {len(dev_sents)} | Test {len(test_sents)}")

    # ── Vocabularies ──────────────────────────────────────────────────
    print("\n🔤 Building vocabularies …")
    word_counts, char_counts, tag_set = Counter(), Counter(), set()
    for sentence in train_sents:
        for word, tag in sentence:
            word_counts[word.lower()] += 1
            for ch in word:
                char_counts[ch] += 1
            tag_set.add(tag)

    word2idx = {"<PAD>": 0, "<UNK>": 1, **{w: i + 2 for i, (w, _) in enumerate(word_counts.most_common())}}
    char2idx = {"<PAD>": 0, "<UNK>": 1, **{c: i + 2 for i, (c, _) in enumerate(char_counts.most_common())}}
    tag2idx  = {t: i for i, t in enumerate(sorted(tag_set))}
    idx2tag  = {i: t for t, i in tag2idx.items()}

    print(f"   Word vocab : {len(word2idx)}  |  Char vocab : {len(char2idx)}  |  Tags : {sorted(tag_set)}")

    # ── DataLoaders ───────────────────────────────────────────────────
    from functools import partial
    collate = partial(_collate_fn, max_word_len=max_word_len)
    make_loader = lambda sents, shuffle: DataLoader(
        NERDataset(sents, word2idx, char2idx, tag2idx, max_word_len),
        batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
    )
    train_loader = make_loader(train_sents, True)
    dev_loader   = make_loader(dev_sents, False)
    test_loader  = make_loader(test_sents, False)

    # ── Model ─────────────────────────────────────────────────────────
    model = BiLSTM_CRF(
        len(word2idx), len(char2idx), len(tag2idx),
        word_embed=word_embed, char_out=char_out,
        hidden_dim=hidden_dim, dropout=dropout,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", patience=3, factor=0.5)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n🏗️  Trainable parameters : {total_params:,}\n")

    # ── Training loop ─────────────────────────────────────────────────
    best_f1   = 0.0
    history   = []
    print(f"{'Epoch':>6}  {'Train Loss':>12}  {'Dev F1':>8}  {'Best':>5}")
    print("─" * 38)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, n_batches = 0.0, 0

        for word_ids, char_ids, tags, mask in train_loader:
            word_ids, char_ids = word_ids.to(device), char_ids.to(device)
            tags,     mask     = tags.to(device),     mask.to(device)
            optimizer.zero_grad()
            loss = model.loss(word_ids, char_ids, tags, mask)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches  += 1

        avg_loss = total_loss / n_batches
        dev_f1, _, _, dev_report = evaluate(model, dev_loader, idx2tag, device,
                                             split_name=f"Epoch {epoch} Dev")
        scheduler.step(dev_f1)
        current_lr = optimizer.param_groups[0]["lr"]

        history.append({"epoch": epoch, "train_loss": avg_loss,
                         "dev_f1": dev_f1, "lr": current_lr})

        is_best = dev_f1 > best_f1
        if is_best:
            best_f1 = dev_f1
            torch.save({
                "epoch": epoch, "model_state": model.state_dict(),
                "word2idx": word2idx, "char2idx": char2idx,
                "tag2idx": tag2idx, "idx2tag": idx2tag, "best_f1": best_f1,
                "max_word_len": max_word_len,
            }, model_path)
            dev_report_path.write_text(dev_report, "utf-8")

        print(f"{epoch:>6}  {avg_loss:>12.4f}  {dev_f1:>8.4f}  {'⭐' if is_best else ''}")

    # ── Save training log ─────────────────────────────────────────────
    if _PANDAS:
        import pandas as pd
        pd.DataFrame(history).to_csv(log_path, index=False)
    else:
        with open(log_path, "w") as f:
            f.write("epoch,train_loss,dev_f1,lr\n")
            for row in history:
                f.write(f"{row['epoch']},{row['train_loss']:.6f},{row['dev_f1']:.6f},{row['lr']:.2e}\n")

    # ── Final test evaluation ─────────────────────────────────────────
    print(f"\n✅ Training done. Best Dev F1 : {best_f1:.4f}")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    test_f1, _, _, _ = evaluate(model, test_loader, idx2tag, device,
                                 split_name="TEST (Final)",
                                 report_path=str(test_report_path))
    print(f"🏁 Final Test F1 : {test_f1:.4f}")

    # ── Summary JSON ──────────────────────────────────────────────────
    summary = {
        "timestamp": timestamp, "device": str(device),
        "epochs": epochs, "batch_size": batch_size, "lr": lr,
        "best_dev_f1": best_f1, "final_test_f1": test_f1,
        "train_sentences": len(train_sents),
        "dev_sentences": len(dev_sents),
        "test_sentences": len(test_sents),
        "word_vocab_size": len(word2idx), "char_vocab_size": len(char2idx),
        "num_tags": len(tag2idx), "model_path": str(model_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), "utf-8")
    print(f"📁 Summary → {summary_path}")


# ══════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════

def _cli():
    p = argparse.ArgumentParser(description="Train the GlycoVir BiLSTM-CRF NER model")
    p.add_argument("--conll",         required=True,            help="Path to CoNLL BIO file")
    p.add_argument("--outdir",        default="results",        help="Output directory")
    p.add_argument("--epochs",  type=int,   default=DEFAULTS["epochs"])
    p.add_argument("--batch",   type=int,   default=DEFAULTS["batch_size"])
    p.add_argument("--lr",      type=float, default=DEFAULTS["lr"])
    p.add_argument("--hidden",  type=int,   default=DEFAULTS["hidden_dim"])
    p.add_argument("--dropout", type=float, default=DEFAULTS["dropout"])
    p.add_argument("--seed",    type=int,   default=DEFAULTS["seed"])
    args = p.parse_args()

    run_training(
        conll_file  = args.conll,
        outdir      = args.outdir,
        epochs      = args.epochs,
        batch_size  = args.batch,
        lr          = args.lr,
        hidden_dim  = args.hidden,
        dropout     = args.dropout,
        seed        = args.seed,
    )


if __name__ == "__main__":
    _cli()
