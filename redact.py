"""Column-level redaction for in-house gene data (DDR2, KANK2, IQGAP3).

Sequences, structures and target coordinates for these genes are withheld
under institutional restriction. Redaction is allow-by-default with an
explicit denylist, plus a regex for the families that recur with varying
suffixes (_x/_y from pandas merges, and the misspelled 'binging_site_strand'
present in the source data).

`redact()`/`assert_clean()` are a denylist: they remove what we know to be
restricted, which fails OPEN if a restricted column shows up that nobody
anticipated. `write_redacted()` is the fail-CLOSED chokepoint: it additionally
requires the caller to state exactly which columns it expects, and aborts the
write if anything unrecognised survives or anything expected is missing.
Every table committed under results/ should go through write_redacted, not
a bare to_csv.
"""

import re
import pandas as pd

FORBIDDEN_COLUMNS = frozenset({
    "rna_context", "Sequence", "sequence",
    "binding_site_chrom", "binding_site_start", "binding_site_end",
    "binding_site_strand", "binging_site_strand",
    "mouse_chrom", "mouse_start", "mouse_end", "mouse_strand",
    "exon_id", "link", "ASO_name", "Designer",
    "motifs_inc_activity", "motifs_dec_activity",
    "smiles", "targets", "flank_seq_5_to_3", "target_seq_5_to_3",
    "local_start", "local_end", "global_start", "global_end",
    "flank_local_start", "flank_local_end",
    "flank_global_start", "flank_global_end",
    "chrom", "strand", "Strand", "gene_id",
})

# Casefolded once at import time: membership checks below compare a
# casefolded column name against this, so "Chrom", "CHROM", "STRAND" and
# "binding_site_Strand" are caught, not just the exact-case spellings above.
_FORBIDDEN_CASEFOLD = frozenset(c.casefold() for c in FORBIDDEN_COLUMNS)

_FORBIDDEN_RE = re.compile(
    r"(^|_)(seq|sequence)(_|$)"      # any *_seq*/*_sequence* column, any prefix
    r"|(^|_)structure(_|$)"          # any *_structure* column, any prefix
    r"|_ss_\d_to_\d"                 # dot-bracket structure strings
    r"|^ss_"
    r"|^aso_ss"
    r"|^motifs_",
    re.I,
)


def _is_forbidden(col: str) -> bool:
    s = str(col)
    base = re.sub(r"_[xy]$", "", s, flags=re.I)
    return (s.casefold() in _FORBIDDEN_CASEFOLD
            or base.casefold() in _FORBIDDEN_CASEFOLD
            or bool(_FORBIDDEN_RE.search(s)))


def redact(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with all restricted columns removed."""
    drop = [c for c in df.columns if _is_forbidden(c)]
    return df.drop(columns=drop)


def assert_clean(df: pd.DataFrame) -> None:
    """Raise if any restricted column is present. Call before writing results/."""
    bad = [c for c in df.columns if _is_forbidden(c)]
    if bad:
        raise ValueError(
            "Restricted columns present, refusing to write: " + ", ".join(map(str, bad))
        )


def write_redacted(df: pd.DataFrame, path, allowed_columns) -> pd.DataFrame:
    """Redact, verify against an explicit allowlist, then write.

    redact() is a denylist: it removes what we know to be restricted. That
    fails OPEN -- a restricted column nobody anticipated survives. This
    wrapper additionally requires the caller to state exactly which columns
    it expects, so an unrecognised column aborts the write instead of being
    published. Every committed table goes through here.
    """
    out = redact(df)
    assert_clean(out)
    unexpected = [c for c in out.columns if c not in allowed_columns]
    if unexpected:
        raise ValueError(
            f"Refusing to write {path}: unexpected column(s) {unexpected}. "
            "If these are legitimate, add them to the caller's allowlist "
            "after confirming they carry no restricted content."
        )
    missing = [c for c in allowed_columns if c not in out.columns]
    if missing:
        raise ValueError(f"Refusing to write {path}: expected column(s) absent {missing}")
    out.to_csv(path, index=False)
    return out
