# PORTAL-NF

**P**rivacy-preserving **O**pen-set **R**isk-calibrated **T**abular
**A**dversarial **L**earning for cross-domain NetFlow intrusion detection.

PORTAL-NF is a publication-oriented PyTorch Lightning codebase for testing
whether a detector trained on several network environments transfers to a
completely held-out environment. It uses small, real subsets of four official
University of Queensland NetFlow-v3 datasets. It never generates training or
test rows.

No codebase can guarantee IEEE acceptance or prove novelty by itself. The
research claims in [docs/PAPER_BLUEPRINT.md](docs/PAPER_BLUEPRINT.md) are framed
as hypotheses that must survive the included baselines, ablations, repeated
seeds, and held-out-domain evaluation.

## Core Method

- Removes raw IP addresses and absolute timestamps from model inputs.
- Replaces endpoint identity with privacy-preserving network-scope indicators.
- Uses feature-token masked reconstruction before supervised fine-tuning.
- Applies gradient reversal to suppress source-dataset signatures.
- Adds an auxiliary seven-family attack taxonomy.
- Calibrates conformal prediction sets on source validation traffic only.
- Tests on a dataset that is never used for fitting, scaling, or calibration.

## Data

The CPU preparation command accesses the public UQRDM API, obtains a temporary
signed S3 URL, reads ZIP metadata with HTTP ranges, and streams the compressed
CSV. Full mode scans each real dataset and keeps a deterministic, family-aware
reservoir subset in compressed NumPy form.

| Dataset | Official record |
|---|---|
| NF-UNSW-NB15-v3 | [UQ:6e0eda1](https://espace.library.uq.edu.au/view/UQ:6e0eda1) |
| NF-ToN-IoT-v3 | [UQ:44d7c5e](https://espace.library.uq.edu.au/view/UQ:44d7c5e) |
| NF-BoT-IoT-v3 | [UQ:73c4ebc](https://espace.library.uq.edu.au/view/UQ:73c4ebc) |
| NF-CICIDS2018-v3 | [UQ:ece9b83](https://espace.library.uq.edu.au/view/UQ:ece9b83) |

The paper profile selects 50,000 rows per dataset. This is approximately
0.2% to 2.1% of each source, depending on source size.

The repository does not redistribute those datasets. The MIT license applies
only to this code; downloaded data remains subject to the license shown on each
UQ record, including its commercial-use restrictions.

## Local CPU Smoke Test

PowerShell:

```powershell
python -m pip install -e ".[dev]"
python -m portal_nf.prepare --config configs/smoke.yaml
python -m pytest
python -m portal_nf.train --config configs/smoke.yaml --stage pretrain --resume none
python -m portal_nf.train --config configs/smoke.yaml --stage finetune --resume none
python -m portal_nf.evaluate --config configs/smoke.yaml
```

The smoke profile downloads only enough compressed bytes to select 512 real
rows from each of two datasets, trains a small model, and exports evaluation
artifacts.

## Outputs

Every run writes below `artifacts/runs/<run-id>/`:

- `pretrain/checkpoints/` and `finetune/checkpoints/`
- `*/recovery/recovery-step=*.ckpt`
- `*/metrics/epoch_metrics.jsonl`
- `*/logs/session-*/metrics.csv`
- `finetune/evaluation/metrics.json`
- `finetune/evaluation/confusion_matrix.csv`
- `finetune/evaluation/per_attack.csv`
- `finetune/evaluation/predictions.csv.gz`

See [docs/LIGHTNING_AI_RUNBOOK.md](docs/LIGHTNING_AI_RUNBOOK.md) for the exact
free-CPU and L4 commands, including cross-account resume.
"# 16June26_IEEE" 
"# 16June26_IEEE" 
