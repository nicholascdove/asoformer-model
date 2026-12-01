# asoformer-model

The model code for **ASOFormer**, a Transformer that predicts RNase H-dependent gapmer
inhibition from an antisense oligonucleotide (ASO) and its RNA target binding site.

> **ASOFormer: a Transformer-based model for predicting antisense oligonucleotide
> efficacy to support therapeutic candidate prioritization**
> Dove NC, Min Y, Iş Ö, Clay C, Ertekin-Taner N, Wickland DP\*, Wang X\*
> (\*corresponding authors). Mayo Clinic. Manuscript in preparation, 2026.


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

## Predicting for a set of inputs

Score a CSV of ASO/target pairs with a trained checkpoint (the published checkpoints are
in the [full repository](https://github.com/nicholascdove/asoformer)):

```bash
python -m asoformer.predict \
    --checkpoint checkpoints/asoformer_random.pt \
    --input my_asos.csv \
    --out predictions.csv
```

The input CSV needs `aso_seq_5_to_3`, `ss_aso_5_to_3`, `target_seq_5_to_3` and
`ss_target_5_to_3` (sequences 5'->3', structures in dot-bracket, each the same length as
its sequence). `sugar_mods` and `backbone_mods` are optional, given as Python list
literals with exactly one token per nucleotide. RNA input is converted to DNA
automatically.

The output is the input plus a `predicted_inhibition_score` column, a fraction rather than
a percent. Use `--device cuda` and `--batch-size` to tune speed.


