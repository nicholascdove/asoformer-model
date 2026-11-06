"""Feature-stream encoding for ASOFormer.

Four parallel per-nucleotide streams (identity, secondary structure, sugar
modification, backbone modification) are encoded to integer arrays and
center-padded. Index 0 is pad in every vocabulary.

Vocabularies are frozen: they must match the trained checkpoints exactly.

Unknown characters raise. The original implementation used .get(ch, 0), which
mapped RNA 'U' to the pad index silently -- a 20-mer with 3 U's lost 15% of its
positions with no error. Call to_dna() first if inputs may be RNA.
"""

import numpy as np

NT_VOCAB = {"C": 1, "A": 2, "G": 3, "N": 4, "T": 5}
SS_VOCAB = {".": 1, "(": 2, ")": 3}
SUGAR_VOCAB = {"MOE": 1, "DNA": 2, "cEt": 3, "cET": 3, "OMe": 4, "F": 5}
BACKBONE_VOCAB = {"PO": 1, "PS": 2}


def to_dna(seq: str) -> str:
    """Uppercase and convert RNA uracil to thymine."""
    return seq.upper().replace("U", "T")


def _lookup(tokens, vocab, kind):
    out = []
    for tok in tokens:
        try:
            out.append(vocab[tok])
        except KeyError:
            raise ValueError(
                f"Unknown {kind} token {tok!r}. Known: {sorted(vocab)}. "
                "For RNA input, convert with to_dna() first."
            ) from None
    return out


def _center_pad(arr, pad_amount):
    total = pad_amount - len(arr)
    if total < 0:
        raise ValueError(
            f"Sequence of length {len(arr)} exceeds pad_amount={pad_amount}."
        )
    left = total // 2
    return np.pad(arr, (left, total - left), "constant", constant_values=0)


def encode_streams(sequences, structures, sugar_mods, backbone_mods, pad_amount):
    """Encode four feature streams to int64 arrays of shape (n, pad_amount)."""
    nt_rows, ss_rows, sugar_rows, bb_rows = [], [], [], []

    for i, (seq, ss) in enumerate(zip(sequences, structures)):
        if len(seq) != len(ss):
            raise ValueError(
                f"Row {i}: sequence length {len(seq)} != structure length {len(ss)}."
            )
        nt = _lookup(seq, NT_VOCAB, "nucleotide")
        st = _lookup(ss, SS_VOCAB, "structure")

        if sugar_mods is None:
            sg = [0] * len(seq)
        else:
            if len(sugar_mods[i]) != len(seq):
                raise ValueError(
                    f"Row {i}: sugar_mods length {len(sugar_mods[i])} != "
                    f"sequence length {len(seq)}."
                )
            sg = _lookup(sugar_mods[i], SUGAR_VOCAB, "sugar modification")

        if backbone_mods is None:
            bb = [0] * len(seq)
        else:
            if len(backbone_mods[i]) != len(seq):
                raise ValueError(
                    f"Row {i}: backbone_mods length {len(backbone_mods[i])} != "
                    f"sequence length {len(seq)}."
                )
            bb = _lookup(backbone_mods[i], BACKBONE_VOCAB, "backbone modification")

        nt_rows.append(_center_pad(nt, pad_amount))
        ss_rows.append(_center_pad(st, pad_amount))
        sugar_rows.append(_center_pad(sg, pad_amount))
        bb_rows.append(_center_pad(bb, pad_amount))

    return (
        np.asarray(nt_rows, dtype=np.int64),
        np.asarray(ss_rows, dtype=np.int64),
        np.asarray(sugar_rows, dtype=np.int64),
        np.asarray(bb_rows, dtype=np.int64),
    )
