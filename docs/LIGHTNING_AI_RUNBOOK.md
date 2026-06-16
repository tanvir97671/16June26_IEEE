# Lightning AI Runbook

Run commands from the repository root. Lightning Studios normally use Linux,
so the commands below use `python`. Lightning Studios already provide one
managed conda environment; do not create a separate `.venv` inside the Studio.

## Phase 1: Free CPU

Keep the Studio on free CPU from repository setup through completion of data
preparation and tests.

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[gpu,dev]"

python -m portal_nf.prepare --config configs/l4.yaml
python -m pytest
```

Do not turn on the L4 until both of these exist:

```text
data/processed/paper/preparation_summary.json
data/processed/paper/NF-CSE-CIC-IDS2018-v3.npz
```

Preparation scans about 1.38 GB of compressed public archives but stores only
the configured real subsets. This stage is network- and CPU-bound, so paying
for an L4 here provides no useful benefit.

## Phase 2: Turn On L4

The L4 starts here:

```bash
nvidia-smi
python -m portal_nf.tune_batch --config configs/l4.yaml
```

The tuner uses real prepared rows, BF16, forward/backward passes, and measured
throughput. It catches out-of-memory candidates and writes the selected batch
size to:

```text
artifacts/hardware/l4_tuning.json
```

Run masked-feature pretraining:

```bash
cd /teamspace/studios/this_studio/16June26_IEEE
python -m pip install -e ".[gpu,dev]"
python -m portal_nf.train \
  --config configs/l4.yaml \
  --stage pretrain \
  --resume auto
```

Run supervised domain-generalized fine-tuning:

```bash
cd /teamspace/studios/this_studio/16June26_IEEE
python -m portal_nf.train \
  --config configs/l4.yaml \
  --stage finetune \
  --resume auto \
  --encoder-checkpoint auto
```

The paid L4 phase ends when fine-tuning prints:

```text
[done] best checkpoint: ...
```

At that point, switch the Studio back to free CPU.

## Phase 3: Free CPU Again

Evaluation, conformal calibration, bootstrap confidence intervals, and CSV/JSON
exports do not require an L4:

```bash
python -m portal_nf.evaluate --config configs/l4.yaml
```

Results appear in:

```text
artifacts/runs/portal_holdout_cicids_seed42/finetune/evaluation/
```

## Checkpoint Timing and Resume

The L4 profile writes:

- best and last epoch checkpoints under `checkpoints/`
- a full recovery checkpoint every 20 minutes under `recovery/`
- `recovery/latest.txt`, which points to the newest periodic checkpoint
- non-destructive CSV logs under `logs/session-*/metrics.csv`

`--resume auto` restores model weights, optimizer, scheduler, epoch, and global
step. It selects the newest valid periodic or epoch checkpoint.

If a previous run stopped with a fused-AdamW gradient-clipping error, update the
repository, reinstall editable mode, and resume:

```bash
cd /teamspace/studios/this_studio/16June26_IEEE
python -m pip install -e ".[gpu,dev]"
python -m portal_nf.train --config configs/l4.yaml --stage pretrain --resume auto
```

To resume explicitly:

```bash
python -m portal_nf.train \
  --config configs/l4.yaml \
  --stage finetune \
  --resume artifacts/runs/portal_holdout_cicids_seed42/finetune/recovery/recovery-step=000001234.ckpt
```

## Resume on Another Lightning Account

Before leaving the first account, archive the prepared subsets, tuning report,
and run directory:

```bash
tar -czf portal-transfer.tgz \
  data/processed/paper \
  artifacts/hardware \
  artifacts/runs/portal_holdout_cicids_seed42
```

Upload and extract `portal-transfer.tgz` in the same repository layout on the
other account:

```bash
tar -xzf portal-transfer.tgz
python -m pip install -e ".[gpu]"
python -m portal_nf.train \
  --config configs/l4.yaml \
  --stage finetune \
  --resume auto
```

The checkpoint contains no account-specific data path. `resolved_config.json`
may record an old absolute config path for provenance, but training uses the
new command's config and local relative data paths.

## Four Held-Out Folds

For a complete leave-one-dataset-out paper, repeat pretraining, fine-tuning,
and evaluation with a unique run ID for each held-out dataset:

```bash
python -m portal_nf.train --config configs/l4.yaml --stage pretrain \
  --held-out NF-UNSW-NB15-v3 --run-id portal_holdout_unsw_seed42 --resume auto
python -m portal_nf.train --config configs/l4.yaml --stage finetune \
  --held-out NF-UNSW-NB15-v3 --run-id portal_holdout_unsw_seed42 --resume auto
```

Use these held-out values:

```text
NF-UNSW-NB15-v3
NF-ToN-IoT-v3
NF-BoT-IoT-v3
NF-CSE-CIC-IDS2018-v3
```

Run at least seeds `42`, `137`, and `2026` for the final paper. Change both
`seed` and `run.id` in a copied config so every result remains traceable.

## Baselines and Ablations

Use a distinct run ID. Baselines start directly at fine-tuning and do not load
a pretrained encoder:

```bash
python -m portal_nf.train --config configs/l4.yaml --stage finetune \
  --variant mlp --run-id mlp_holdout_cicids_seed42 \
  --encoder-checkpoint none --resume auto

python -m portal_nf.train --config configs/l4.yaml --stage finetune \
  --variant plain_transformer --run-id transformer_holdout_cicids_seed42 \
  --encoder-checkpoint none --resume auto
```

Ablations use a distinct run ID and receive the corresponding PORTAL
pretraining checkpoint explicitly:

```bash
python -m portal_nf.train --config configs/l4.yaml --stage finetune \
  --variant no_domain --run-id no_domain_holdout_cicids_seed42 \
  --encoder-checkpoint artifacts/runs/portal_holdout_cicids_seed42/pretrain/checkpoints/last.ckpt \
  --resume none
```
