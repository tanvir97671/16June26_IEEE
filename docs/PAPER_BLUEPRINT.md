# Paper Blueprint

## Working Title

**PORTAL-NF: Privacy-Preserving Domain-Invariant Feature Transformers with
Selective Risk Control for Cross-Environment Network Intrusion Detection**

## Abstract Structure

1. State that within-dataset performance overestimates deployment transfer.
2. Introduce four NetFlow-v3 environments and leave-one-dataset-out testing.
3. Summarize endpoint abstraction, masked feature pretraining, domain
   adversarial learning, family supervision, and conformal abstention.
4. Report mean and worst-domain results with confidence intervals.
5. State limitations: tiny real subsets and empirical, not guaranteed,
   conformal coverage under shift.

## Figures

1. Data and leakage-control diagram.
2. PORTAL-NF architecture.
3. Held-out AUPRC/MCC by dataset and model.
4. Risk-coverage curves.
5. UMAP only as descriptive analysis, never as primary evidence.

## Tables

1. Dataset provenance, official size, selected size, attack families.
2. Four-fold main comparison.
3. Ablations.
4. Calibration and selective prediction.
5. Runtime, peak memory, and samples/second from L4 logs.

## Reproducibility Checklist

- Commit hash and environment versions.
- Exact config and seed per run.
- Preparation manifests with selected percentages.
- All checkpoints and `epoch_metrics.jsonl`.
- Mean, standard deviation, and fold-level values.
- No target-domain tuning.
- Failed runs and excluded runs disclosed.

## Submission Positioning

The strongest fit is cybersecurity, IoT/sensor networks, communication
systems, or computer networks. Select a conference whose scope explicitly
includes network security and machine learning. Re-run the literature search
against the conference deadline because the current review is dated
June 16, 2026.

