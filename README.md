# asoformer-model

The model code for **ASOFormer**, a Transformer that predicts RNase H-dependent gapmer
inhibition from an antisense oligonucleotide (ASO) and its RNA target binding site.

> **ASOFormer: a Transformer-based model for predicting antisense oligonucleotide
> efficacy to support therapeutic candidate prioritization**
> Dove NC, Min Y, Iş Ö, Clay C, Ertekin-Taner N, Wickland DP\*, Wang X\*
> (\*corresponding authors). Mayo Clinic. Manuscript in preparation, 2026.

This is the pared-down model package only. The checkpoints, configs, figure and table
code, result tables, preprocessing and tests live in the full companion repository,
[nicholascdove/asoformer](https://github.com/nicholascdove/asoformer).

## Model

The ASO strand and its target site are each encoded as four per-nucleotide streams:

| Stream | Vocabulary |
|---|---|
| Nucleotide identity | `C A G N T` |
| Secondary structure (dot-bracket) | `. ( )` |
| Sugar modification | `MOE DNA cEt OMe F` |
| Backbone modification | `PO PS` |

Sugar and backbone modifications exist on the ASO strand only. Sequences are
center-padded to 30 positions. Vocabularies are frozen to match the published
checkpoints, and unknown characters raise an error instead of being mapped to padding.
Convert RNA input with `to_dna()` first.

## Contents

| File | Purpose |
|---|---|
| `model.py` | The `ASOFormer` model and `load_checkpoint` |
| `encoding.py` | Feature-stream vocabularies and encoding |
| `predict.py` | Batch scoring CLI |
| `train.py` | Training CLI (ablation variants, split strategies, CV folds) |
| `data.py` | ASO Atlas fold loading and the manuscript's filters |
| `paths.py` | Resolves `ASOFORMER_DATA` and `ASOFORMER_PRIVATE_DATA` |

## Setup

The files are the contents of the `asoformer` Python package (they import each other as
`asoformer.*` and read their version from the installed distribution). Use them from the
full repository, or install that repository directly:

```bash
pip install 'asoformer @ git+https://github.com/nicholascdove/asoformer@v1.0.0'
```

Python 3.10, PyTorch 2.3, `numpy<2`, pandas and scipy.

## Scoring ASOs

Checkpoints are in the full repository (`checkpoints/asoformer_{random,gene_strat,patent_strat}.pt`).

```bash
python -m asoformer.predict \
    --checkpoint checkpoints/asoformer_random.pt \
    --input my_asos.csv \
    --out predictions.csv
```

The input CSV needs `aso_seq_5_to_3`, `ss_aso_5_to_3`, `target_seq_5_to_3` and
`ss_target_5_to_3`. `sugar_mods` and `backbone_mods` are optional (Python list literals
with exactly one token per nucleotide). The output is the input plus
`predicted_inhibition_score`, a fraction rather than a percent.

## Training

```bash
python -m asoformer.train --variant full --split random --fold 1 \
    --config configs/final_model.yaml --out runs/my_run
```

`--variant` selects the ablation feature set, `--split` is `random`, `gene_strat` or
`patent_strat`, and `--fold` is 1-5 for cross-validation or 999 to train on all folds and
validate on the held-out test partition. Fold data is read from `$ASOFORMER_DATA`
(default `./data`); the full repository's `make data` fetches it.

## License

No license is set yet. No rights beyond viewing are granted until one is chosen.

## Citation

Cite the manuscript above. Machine-readable metadata is in `CITATION.cff` in the full
repository.
