"""Batch inference CLI for a trained ASOFormer checkpoint.

Reads a CSV of ASO/target rows using the same column schema
``asoformer.train`` trains against (``aso_seq_5_to_3``, ``ss_aso_5_to_3``,
``target_seq_5_to_3``, ``ss_target_5_to_3``, and optionally ``sugar_mods`` /
``backbone_mods`` for the ASO strand -- the target strand carries no
modifications), scores every row with a checkpoint loaded via
``asoformer.model.load_checkpoint``, and writes the input back out with a
``predicted_inhibition_score`` column appended.

``predicted_inhibition_score`` is in the same units as the training label,
``inhibition_proportion`` (a fraction, not a percent) -- see
``asoformer.train``'s module docstring for why the model was trained
against that column rather than ``inhibition_percent``.

Usage
-----
::

    python -m asoformer.predict --checkpoint checkpoints/asoformer_random.pt \\
        --input my_asos.csv --out predictions.csv
"""

import argparse
import ast
import sys
from pathlib import Path

import pandas as pd

from .encoding import to_dna
from .model import load_checkpoint

REQUIRED_COLUMNS = ("aso_seq_5_to_3", "ss_aso_5_to_3",
                    "target_seq_5_to_3", "ss_target_5_to_3")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score ASO/target pairs with a trained ASOFormer checkpoint.",
    )
    parser.add_argument("--checkpoint", required=True, type=Path,
                        help="Path to a state_dict checkpoint (see asoformer.model.load_checkpoint).")
    parser.add_argument("--input", required=True, type=Path,
                        help="CSV of rows to score.")
    parser.add_argument("--out", required=True, type=Path,
                        help="Where to write the input plus predicted_inhibition_score.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    return parser


def _mods_column(df: pd.DataFrame, name: str):
    """Recover a per-row list-of-tokens modification column.

    Absent entirely for a plain sequence-only input (returns None, matching
    encode_and_load's "no modification data" default). When present, values
    may already be Python lists (e.g. a parquet round-tripped through this
    repo) or CSV-stringified lists (`"['MOE', 'MOE', ...]"`, since CSV has no
    native list type) -- ast.literal_eval recovers the latter.
    """
    if name not in df.columns:
        return None

    def _parse(value):
        return value if isinstance(value, list) else ast.literal_eval(value)

    return df[name].map(_parse).tolist()


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint {args.checkpoint} not found.")
    if not args.input.exists():
        raise FileNotFoundError(f"Input CSV {args.input} not found.")

    df = pd.read_csv(args.input)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{args.input} is missing required column(s): {missing}")

    model, hparams = load_checkpoint(str(args.checkpoint), device=args.device)
    model.eval()

    loader = model.encode_and_load(
        seqs1=df["aso_seq_5_to_3"].map(to_dna),
        ss1=df["ss_aso_5_to_3"],
        seqs2=df["target_seq_5_to_3"].map(to_dna),
        ss2=df["ss_target_5_to_3"],
        sugar_mods1=_mods_column(df, "sugar_mods"),
        backbone_mods1=_mods_column(df, "backbone_mods"),
        batch_size=args.batch_size,
        shuffle=False,
    )
    preds = model.predict_inhibition(loader, pooling=hparams.get("pooling", "mean"))

    out_df = df.copy()
    out_df["predicted_inhibition_score"] = preds
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)
    print(f"Wrote {len(out_df)} predictions to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
