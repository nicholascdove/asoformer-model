"""Training CLI for ASOFormer ablation and final-model runs.

Port of ``~/asoformer_recovered/train_ASOFormer_v0_0_ablation.py`` (427 lines)
and its launcher ``train_ASOFormer_v0_0_ablation.sh`` onto this package's
public interfaces (``asoformer.paths``, ``asoformer.data``,
``asoformer.model``), with ``argparse`` in place of positional ``sys.argv``
parsing.

Usage
-----
::

    python -m asoformer.train --variant full --split random --fold 1 \\
        --config configs/final_model.yaml --out results/my_run

``--fold`` is 1-5 (leave-one-fold-out cross-validation: train on the other
four, validate on the held-out one) or 999 for the published "final model"
convention: train on all five folds, validate against the reserved test
partition (``asoformer.data.load_fold(split, "test")``). This is the same
convention documented for the historical ``metrics_fold_999.csv`` files.

Differences from the recovered source, itemized
-------------------------------------------------
- Every hardcoded path and the source's GCS credential-token handling are
  gone; data is located through ``asoformer.paths.data_root()`` (via
  ``asoformer.data.load_fold``), and outputs go wherever ``--out`` says.
- ``clean_df()`` (the source's filters 3+4 only) is replaced by
  ``asoformer.data.apply_manuscript_filters``, which also reapplies filters
  1+2 (``out_of_range``, ``steric_blocker``). The fold parquets this CLI
  reads have already had all four filters applied by preprocessing, so both
  counts are expected to be exactly zero on every call here; a non-zero
  count means preprocessing did not run, and this fails loudly (via
  ``assert``) rather than silently training on unfiltered data.
- The training label is ``inhibition_proportion`` (percent / 100), matching
  the source's own ``train_df["inhibition_proportion"]``, not
  ``inhibition_percent``.
- ``num_heads=2`` and ``pad_amount=30`` are passed to the model constructor
  as explicit literals below rather than sourced from config: the source
  hardcoded ``num_heads=2`` and never passed ``pad_amount`` at all (so every
  published run trained at the constructor's default of 30). Pinning both
  here makes the values visible instead of silently inherited -- see
  ``asoformer.model.load_checkpoint`` for the identical reasoning.
- ``features_tag()`` is ported verbatim so output filenames keep the
  source's convention (``metrics_fold_{fold}_{tag}.csv``, e.g.
  ``metrics_fold_1_nt.csv`` for the sequence-only variant), which
  ``tools/extract_artifacts.py`` and Figure 2 both depend on. The tag is
  derived from the active feature set, not from ``--variant``'s name.

Published runs used one NVIDIA H100 per training job (see
``scripts/train_ablations.sh`` and ``scripts/train_final.sh``, which run
this module directly with no scheduler directives).
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import spearmanr

from .data import VALID_SPLITS, apply_manuscript_filters, load_fold
from .encoding import to_dna
from .model import ASOFormer, FEATURE_SETS

# Early-stopping / logging cadence, ported verbatim from the recovered source.
MIN_DELTA = 0.0001
PATIENCE = 5
VALIDATE_EVERY = 10
SAVE_EVERY = 100

# Leave-one-fold-out cross-validation folds the launchers looped over
# (mirrors configs/hyperparameter_grid.yaml's fixed.folds). Fold 999 is the
# separate "train on everything, validate on the reserved test split"
# convention used for the published final models.
TRAIN_FOLDS = (1, 2, 3, 4, 5)
FINAL_FOLD = 999

# Hardcoded / never-swept in the recovered source -- see module docstring.
NUM_HEADS = 2
PAD_AMOUNT = 30

# Fixed display order for feature tags, matching the recovered source's
# features_tag() so filenames are stable regardless of dict ordering.
FEATURE_ORDER = ["nt", "ss", "sugar", "backbone"]

# Hyperparameters that must be present (either in the config file or via a
# CLI override) to construct the model.
REQUIRED_HPARAMS = ("dim_model", "num_layers", "dim_feedforward",
                    "transformer_dropout", "head")


def features_tag(features):
    """Short, filename-safe tag identifying an active feature set.

    Ported verbatim from the recovered source's ``features_tag()``.

    >>> features_tag(["nt"])
    'nt'
    >>> features_tag(["nt", "ss"])
    'nt-ss'
    """
    return "-".join(f for f in FEATURE_ORDER if f in features)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train ASOFormer on one ablation variant / split / fold.",
    )
    parser.add_argument(
        "--variant", required=True, choices=sorted(FEATURE_SETS),
        help="Ablation feature set to train (selects asoformer.model.FEATURE_SETS).",
    )
    parser.add_argument(
        "--split", required=True, choices=sorted(VALID_SPLITS),
        help="Manuscript CV split strategy.",
    )
    parser.add_argument(
        "--fold", required=True, type=int,
        help="Validation fold 1-5 (leave-one-fold-out), or 999 for the "
             "final-model convention: train on all 5 folds, validate "
             "against the reserved test partition.",
    )
    parser.add_argument(
        "--config", default="configs/final_model.yaml",
        help="YAML hyperparameter file: either a per-split mapping "
             "(configs/final_model.yaml) or a grid definition "
             "(configs/hyperparameter_grid.yaml, in which case the first "
             "value of every grid axis is used -- sufficient to smoke-test "
             "the training loop, not a substitute for the real 32-trial "
             "sweep the launcher scripts performed).",
    )
    parser.add_argument(
        "--out", required=True, type=Path,
        help="Output directory for the metrics CSV and checkpoints.",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override the config's epoch count (e.g. for a quick smoke test).",
    )
    parser.add_argument(
        "--device", default=None,
        help="torch device string. Defaults to cuda if available, else cpu.",
    )
    return parser


def load_hyperparams(config_path, split: str) -> dict:
    """Load a flat hyperparameter dict for ``split`` from ``config_path``.

    Two config shapes are supported:

    - Per-split (``configs/final_model.yaml``): top-level keys are split
      names, each mapping to a flat hyperparameter dict.
    - Grid (``configs/hyperparameter_grid.yaml``): top-level ``grid`` (lists
      per axis) and ``fixed`` (scalars/lists). The first value of every grid
      axis is combined with ``fixed`` to produce one concrete trial.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Hyperparameter config {path} not found. Pass --config pointing "
            "to configs/final_model.yaml or configs/hyperparameter_grid.yaml."
        )
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path} did not parse to a mapping.")

    if "grid" in raw:
        hparams = dict(raw.get("fixed", {}))
        hparams.pop("folds", None)  # CV topology, not a model/training hyperparameter
        for axis, values in raw["grid"].items():
            hparams[axis] = values[0]
        return hparams

    if split not in raw:
        raise ValueError(
            f"{path} has no entry for split {split!r}. Known splits in this "
            f"config: {sorted(raw)}."
        )
    return dict(raw[split])


def _spearman_or_nan(preds: np.ndarray, targets: np.ndarray) -> float:
    if preds.size < 2 or np.std(preds) == 0 or np.std(targets) == 0:
        return float("nan")
    return float(spearmanr(preds, targets).statistic)


def evaluate(model: ASOFormer, loader, pooling: str):
    """One full pass over ``loader`` in eval mode. Returns (rmse, spearman)."""
    model.eval()
    preds_list, targets_list = [], []
    with torch.no_grad():
        for nt1, ss1, sg1, bb1, nt2, ss2, sg2, bb2, label in loader:
            pred = model(nt1, ss1, sg1, bb1, nt2, ss2, sg2, bb2, pooling=pooling)
            preds_list.append(pred.detach().cpu())
            targets_list.append(label.detach().cpu())
    preds = torch.cat(preds_list).numpy()
    targets = torch.cat(targets_list).numpy()
    rmse = float(np.sqrt(np.mean((preds - targets) ** 2)))
    return rmse, _spearman_or_nan(preds, targets)


def _load_split_frame(split: str, fold: int) -> pd.DataFrame:
    """Assemble the train/validation frames for one fold.

    fold in 1-5: leave-one-fold-out -- validate on that fold, train on the
    other four (pd.concat of the remaining four, ignore_index=True).
    fold == 999: train on all 5 folds, validate against the reserved test
    partition (the published "final model" convention; see module
    docstring).

    This mirrors the verified semantics of the recovered source's
    `define_cvs` (src/modeling/prod/utils.py): glob `*train*` sorted, pop
    the 0-based `fold - 1`'th file as validation and concat the rest as
    training, or (fold == 999) read the first `*test*` file as validation
    against all five train folds. Two deliberate differences from that
    source, both because this uses asoformer.data.load_fold instead of a
    raw glob:
      - Return order here is (train_df, validation_df); the source returns
        (valid_df, train_df). Purely an internal convention -- verified
        against which dataframe is used for what, not just call-site order.
      - An out-of-range fold (e.g. 6) surfaces as load_fold's actionable
        FileNotFoundError ("...train_6.parquet not found. Run `make data`
        ..."), not the source's bare IndexError from popping past the end
        of a 5-element list.
    """
    if fold == FINAL_FOLD:
        train_df = pd.concat(
            [load_fold(split, f) for f in TRAIN_FOLDS], ignore_index=True
        )
        validation_df = load_fold(split, "test")
    else:
        train_df = pd.concat(
            [load_fold(split, f) for f in TRAIN_FOLDS if f != fold],
            ignore_index=True,
        )
        validation_df = load_fold(split, fold)
    return train_df, validation_df


def _filter_and_check(df: pd.DataFrame, name: str):
    """Apply the manuscript filters and fail loudly if they were not already
    applied upstream. Fold parquets are produced by preprocessing that
    already ran these same filters (asoformer.data.apply_manuscript_filters,
    called from preprocess/atlas/04_add_binding_site_structure.py), so
    out_of_range and steric_blocker must both be zero here -- non-zero means
    preprocessing did not run, and training would silently proceed on
    unfiltered data if this were not checked.
    """
    filtered, report = apply_manuscript_filters(df)
    print(f"{datetime.now()}...{name} filter report: {report}")
    assert report["out_of_range"] == 0, (
        f"{name}: apply_manuscript_filters found {report['out_of_range']} "
        "out-of-range rows in data that should already be filtered. "
        "Preprocessing did not run on this data."
    )
    assert report["steric_blocker"] == 0, (
        f"{name}: apply_manuscript_filters found {report['steric_blocker']} "
        "steric-blocker rows in data that should already be filtered. "
        "Preprocessing did not run on this data."
    )
    return filtered


def build_model(variant: str, hparams: dict, device: torch.device) -> ASOFormer:
    missing = [k for k in REQUIRED_HPARAMS if k not in hparams]
    if missing:
        raise ValueError(
            f"Hyperparameter config is missing required key(s) {missing} "
            f"needed to build the model. Got: {sorted(hparams)}."
        )
    return ASOFormer.from_features(
        FEATURE_SETS[variant],
        device=device,
        dim_model=hparams["dim_model"],
        num_layers=hparams["num_layers"],
        dim_feedforward=hparams["dim_feedforward"],
        pe_dropout=hparams.get("pe_dropout", 0.0),
        transformer_dropout=hparams["transformer_dropout"],
        head=hparams["head"],
        num_heads=NUM_HEADS,
        pad_amount=PAD_AMOUNT,
    )


def _encode(model: ASOFormer, df: pd.DataFrame, *, shuffle: bool):
    """Build a DataLoader from one fold's dataframe.

    Column names verified against the recovered source and the real fold
    parquets (see module docstring): seqs1/ss1 are the ASO strand, seqs2/ss2
    the target strand. Sequences are passed through to_dna() defensively --
    encode_streams raises on unknown characters (e.g. RNA 'U') rather than
    silently zeroing them the way the original implementation did. The
    target strand carries no chemical modifications.
    """
    return model.encode_and_load(
        seqs1=df["aso_seq_5_to_3"].map(to_dna),
        ss1=df["ss_aso_5_to_3"],
        seqs2=df["target_seq_5_to_3"].map(to_dna),
        ss2=df["ss_target_5_to_3"],
        sugar_mods1=df["sugar_mods"].tolist(),
        backbone_mods1=df["backbone_mods"].tolist(),
        sugar_mods2=None,
        backbone_mods2=None,
        shuffle=shuffle,
        labels=df["inhibition_proportion"].to_numpy(dtype="float32"),
    )


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)

    hparams = load_hyperparams(args.config, args.split)
    epochs = args.epochs if args.epochs is not None else int(hparams.get("epochs", 1000))
    pooling = hparams.get("pooling", "mean")
    alpha = float(hparams.get("alpha", 0.0))

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    features = FEATURE_SETS[args.variant]
    tag = features_tag(features)
    print(f"{datetime.now()}...variant={args.variant} (tag={tag!r}) "
          f"split={args.split} fold={args.fold} device={device}")

    print(f"{datetime.now()}...loading data...")
    train_df, validation_df = _load_split_frame(args.split, args.fold)
    train_df = _filter_and_check(train_df, "train")
    validation_df = _filter_and_check(validation_df, "validation")

    model = build_model(args.variant, hparams, device)

    print(f"{datetime.now()}...encoding and building dataloaders...")
    train_loader = _encode(model, train_df, shuffle=True)
    val_loader = _encode(model, validation_df, shuffle=False)

    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad), lr=1e-4
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / f"model_fold_{args.fold}_{tag}_best.pt"
    metrics_path = out_dir / f"metrics_fold_{args.fold}_{tag}.csv"

    history = []
    best_spearman = float("-inf")
    checks_without_improvement = 0

    torch.manual_seed(0)
    # alpha's tail-weighting term uses the training label's own median as its
    # center; with alpha=0 (every published run) the term is inert anyway.
    center = float(train_df["inhibition_proportion"].median())

    print(f"{datetime.now()}...starting training ({epochs} epochs max)...")
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_preds, epoch_targets = [], []

        for nt1, ss1, sg1, bb1, nt2, ss2, sg2, bb2, label in train_loader:
            pred = model(nt1, ss1, sg1, bb1, nt2, ss2, sg2, bb2, pooling=pooling)

            weights = 1.0 + alpha * torch.abs(label - center)
            weights = weights / weights.mean()
            loss = (weights * (pred - label) ** 2).mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

            epoch_preds.append(pred.detach().cpu())
            epoch_targets.append(label.detach().cpu())

        train_preds = torch.cat(epoch_preds).numpy()
        train_targets = torch.cat(epoch_targets).numpy()
        train_rmse = float(np.sqrt(np.mean((train_preds - train_targets) ** 2)))
        train_spearman = _spearman_or_nan(train_preds, train_targets)

        # Column names match the historical, verified metrics CSV schema
        # (num_layer / dim_feed_forward, not this module's num_layers /
        # dim_feedforward) so any tooling built against the published files
        # (e.g. tools/extract_artifacts.py) reads freshly generated CSVs the
        # same way.
        row = {
            "time": datetime.now(),
            "epoch": epoch,
            "features": tag,
            "train_rmse": train_rmse,
            "train_spearman": train_spearman,
            "val_rmse": np.nan,
            "val_spearman": np.nan,
            "pe_dropout": hparams.get("pe_dropout", 0.0),
            "transformer_dropout": hparams["transformer_dropout"],
            "dim_model": hparams["dim_model"],
            "num_layer": hparams["num_layers"],
            "dim_feed_forward": hparams["dim_feedforward"],
            "pooling": pooling,
            "alpha": alpha,
            "head": hparams["head"],
        }

        stop_early = False
        if VALIDATE_EVERY and epoch % VALIDATE_EVERY == 0:
            val_rmse, val_spearman = evaluate(model, val_loader, pooling)
            row["val_rmse"] = val_rmse
            row["val_spearman"] = val_spearman

            if val_spearman > best_spearman + MIN_DELTA:
                best_spearman = val_spearman
                checks_without_improvement = 0
                torch.save(model.state_dict(), best_ckpt)
                print(f"{datetime.now()}...VALID epoch={epoch} val_rmse={val_rmse:.4f} "
                      f"val_spearman={val_spearman:.4f} [new best -- model saved]")
            else:
                checks_without_improvement += 1
                print(f"{datetime.now()}...VALID epoch={epoch} val_rmse={val_rmse:.4f} "
                      f"val_spearman={val_spearman:.4f} "
                      f"[no improvement {checks_without_improvement}/{PATIENCE}]")
                if checks_without_improvement >= PATIENCE:
                    print(f"{datetime.now()}...Early stopping at epoch {epoch}. "
                          f"Best val_spearman={best_spearman:.4f}")
                    history.append(row)
                    stop_early = True

        history.append(row)
        pd.DataFrame(history).to_csv(metrics_path, index=False)

        if SAVE_EVERY and epoch % SAVE_EVERY == 0:
            torch.save(model.state_dict(),
                       out_dir / f"model_fold_{args.fold}_{tag}_epoch_{epoch}.pt")

        if stop_early:
            break

    print(f"{datetime.now()}...done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
