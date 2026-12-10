# Antifungal Peptide Screening

Research workflow scripts for antifungal peptide prediction and cross-model analysis.

## Scope

This private repository contains workflow adapters recovered from successful verification runs. It does not redistribute candidate sequences, prediction tables, model weights, third-party model implementations, or server logs.

## Scripts

- `scripts/antifungal/`: CSV and FASTA prediction adapters.
- `scripts/fungai/`: BLOSUM classifier training and inference wrapper.
- `scripts/fungiguard/`: random-forest inference adapter.
- `scripts/maple/`: resumable batched inference wrapper.
- `scripts/esm2_afppred/`: CPU inference adapter.
- `environments/`: observed dependency snapshots, not portable installation guarantees.

These are archived workflow adapters, not a one-command installer. Some require a locally configured working directory and metadata files. Inspect each script before use. Obtain upstream implementations and weights separately and preserve their licenses.

## Upstream projects

- Antifungal: https://github.com/JinZhangLab/antifungal
- Fung-AI: https://github.com/jhuapl-bio/fungai
- FungiGuard: https://github.com/yulab2021/FungiGuard
- MAPLE: https://github.com/Harkool/MAPLE
- ESM2-AFPpred: https://github.com/shallFun4Learning/AFP_DL

## Analysis conventions

Fung-AI verification uses newly trained BLOSUM weights (20 epochs, batch size 16, seed 4, final-epoch checkpoint; no validation set). Length eligibility is strictly 10 < L < 35. Missing predictions remain unavailable, never negative.

FungiGuard classifiers are separate scenarios, not five independent tools counted together. Positive-set intersections are inclusive; models outside a combination may also be positive. Scores from different models are not averaged.

## Status and rights

The wrappers have passed syntax checks only in this publication preparation step. Historical successful runs do not establish portability. No project-wide license is assigned pending the author's decision. Upstream software retains its own licensing terms.
