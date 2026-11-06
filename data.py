"""ASO Atlas loading and the filters described in the manuscript's Methods.

Filters, in order, with the removals reported in the paper:
  1. inhibition_percent outside (-100, 100), STRICT   \\
  2. steric_blocking == True (a boolean column)        /  together 2,694 (1.4%)
  3. missing/invalid ss_aso_5_to_3 or ss_target_5_to_3  11,891 more (6.2%)
  4. modification arrays inconsistent with sequence length

The published chain, reproducible from the preprocessing scripts:
  190,927 raw -> 188,233 after filters 1+2 -> 176,342 after filter 3.
Verified against the source pipeline's own arithmetic cells.

Fold parquets under aso_atlas/<split>/ are already filtered -- the source
pipeline (add_binding_site_ss.py) applied these filters at the END of
preprocessing, before writing the splits. `load_fold` therefore does NOT
call `apply_manuscript_filters`; doing so would be a silent no-op on
already-filtered data at best, and would double-count removals in any
report built on top of it. `apply_manuscript_filters` exists so the
published filter chain is expressed once, in tested library code -- Task
25's preprocessing script is the one that calls it, upstream of where
`load_fold` reads.
"""

import pandas as pd

from .paths import data_root

VALID_DOTBRACKET = set(".()")


VALID_SPLITS = frozenset({"random", "gene_strat", "patent_strat"})


def load_fold(split: str, fold) -> pd.DataFrame:
    """Load one ASO Atlas partition. `fold` is 1-5 or the string 'test'."""
    if split not in VALID_SPLITS:
        raise ValueError(
            f"Unknown split {split!r}. Valid splits: {sorted(VALID_SPLITS)}."
        )
    name = "test" if fold == "test" else f"train_{fold}"
    path = data_root() / "aso_atlas" / split / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `make data` to fetch the ASO Atlas splits."
        )
    return pd.read_parquet(path)


def _structure_valid(value) -> bool:
    return isinstance(value, str) and bool(value) and set(value) <= VALID_DOTBRACKET


REQUIRED_COLUMNS = ("inhibition_percent", "steric_blocking", "aso_seq_5_to_3",
                    "ss_aso_5_to_3", "ss_target_5_to_3")


def apply_manuscript_filters(df: pd.DataFrame):
    """Apply the published filters. Returns (filtered_df, removal_counts).

    Callers must supply the pre-filter schema: `REQUIRED_COLUMNS`, plus
    whatever optional modification columns (`sugar_mods`, `backbone_mods`)
    `_lengths_agree` checks when present. The required columns are checked
    upfront and raise a `ValueError` naming every missing one -- a missing
    column must never silently skip its filter, which is the failure mode
    this function exists to avoid (an earlier draft guarded a nonexistent
    `mechanism` column the same way and silently let every steric blocker
    through). A bare `KeyError` on first use would technically fail loudly
    too, but wouldn't explain *why*: the most likely way to hit this is by
    calling the function on already-filtered fold data instead of raw
    atlas rows, so the message says so explicitly.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"apply_manuscript_filters expects raw ASO Atlas columns; missing "
            f"{missing}. Note the fold parquets under aso_atlas/ are ALREADY "
            f"filtered -- this function is called during preprocessing, not at "
            f"load time. Got columns: {sorted(df.columns)}"
        )

    report = {"out_of_range": 0, "steric_blocker": 0,
              "invalid_structure": 0, "length_mismatch": 0}
    out = df.copy()

    # STRICT inequalities, matching add_binding_site_ss.py, which produced the
    # published counts: 190,927 raw -> 188,233 after these two filters.
    #
    # `out_of_range` and `steric_blocker` are order-dependent partitions of
    # that joint 2,694: the source pipeline applied both conditions as one
    # combined boolean and reported only their sum. A row failing both is
    # attributed here to whichever filter runs first (out_of_range), so
    # neither key alone is a published figure -- only out_of_range +
    # steric_blocker == 2,694 is. Do not log either key individually as a
    # manuscript number.
    keep = (out["inhibition_percent"] > -100) & (out["inhibition_percent"] < 100)
    report["out_of_range"] = int((~keep).sum())
    out = out[keep]

    keep = out["steric_blocking"] == False  # noqa: E712 - boolean column
    report["steric_blocker"] = int((~keep).sum())
    out = out[keep]

    ss_cols = ["ss_aso_5_to_3", "ss_target_5_to_3"]
    keep = out[ss_cols].map(_structure_valid).all(axis=1)
    report["invalid_structure"] = int((~keep).sum())
    out = out[keep]

    def _absent(value) -> bool:
        """None or scalar NaN both mean 'no modification data for this row'."""
        return value is None or (isinstance(value, float) and pd.isna(value))

    def _lengths_agree(row) -> bool:
        n = len(row["aso_seq_5_to_3"])
        for col in ("ss_aso_5_to_3", "sugar_mods", "backbone_mods"):
            if col in row.index and not _absent(row[col]) and len(row[col]) != n:
                return False
        return True

    keep = out.apply(_lengths_agree, axis=1)
    report["length_mismatch"] = int((~keep).sum())
    out = out[keep]

    out["inhibition_proportion"] = out["inhibition_percent"] / 100

    return out.reset_index(drop=True), report
