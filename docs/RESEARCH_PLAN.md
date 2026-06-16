# Research Plan

## Problem

Within-dataset random splits often reward environment fingerprints instead of
transferable attack behavior. PORTAL-NF asks a harder question:

> Can a detector trained on several NetFlow environments preserve attack
> recall, calibration, and selective reliability on a completely unseen
> dataset?

## Proposed Contributions

1. A shared 53-feature NetFlow-v3 evaluation protocol using four public,
   independently collected intrusion datasets.
2. Privacy-preserving endpoint abstraction that excludes raw addresses and
   absolute timestamps while retaining scope and topology cues.
3. Masked feature-token pretraining followed by attack, attack-family, and
   adversarial domain objectives.
4. Source-calibrated conformal prediction sets evaluated under domain shift,
   including empirical coverage, singleton acceptance, and selective error.
5. Reproducible tiny-subset experiments with exact manifests, periodic
   checkpoints, per-attack metrics, and held-out-domain confidence intervals.

These are candidate contributions, not guaranteed novelty claims. Before
submission, search the target conference proceedings and IEEE Xplore again.

## Differentiation From Recent Work

- [A Comprehensive Cross-Dataset Analysis of Tabular Representation Learning for Network Intrusion Detection (2026)](https://arxiv.org/abs/2605.02519)
  emphasizes broad tabular representation comparison. PORTAL-NF adds
  privacy-preserving canonicalization, domain adversarial training, and
  selective conformal evaluation.
- [Temporal Dynamics of Cyber Threats: Cross-Dataset Generalization in Network Intrusion Detection (2025)](https://arxiv.org/abs/2503.04404)
  motivates chronological and cross-dataset testing. PORTAL-NF uses temporal
  ordering for source splits and a fully held-out target domain.
- [Cross-Dataset Generalization in Machine Learning Network Intrusion Detection (2024)](https://arxiv.org/abs/2402.10974)
  documents the generalization problem. PORTAL-NF tests a concrete
  domain-invariant, pretrained feature-token architecture.
- [FlowTransformer (2024)](https://doi.org/10.1016/j.eswa.2023.122564)
  provides a transformer framework for flow-based intrusion detection.
  PORTAL-NF focuses on leave-one-environment-out transfer and risk control.
- [Domain-Adversarial Training of Neural Networks](https://jmlr.org/papers/v17/15-239.html)
  supplies the gradient reversal principle.
- [A Tutorial on Conformal Prediction](https://jmlr.org/papers/v9/shafer08a.html)
  supplies the finite-sample calibration framework. Coverage is reported
  empirically because exchangeability is not guaranteed under dataset shift.

## Leakage Controls

- The held-out dataset is excluded from pretraining, fine-tuning, scaling, and
  conformal calibration.
- Robust scaling is fit only on chronological source-training splits.
- Raw IPs and absolute timestamps never enter the model.
- Dataset identity is used only as a training label for gradient reversal.
- Test labels are used only after prediction for final metrics.
- Every baseline receives the same prepared rows and split indices.

## Required Experiment Matrix

Main models:

1. MLP
2. Plain feature Transformer
3. PORTAL-NF

Ablations:

1. PORTAL without domain loss
2. PORTAL without family loss
3. PORTAL without masked reconstruction
4. PORTAL without pretrained encoder

Evaluation:

- four held-out datasets
- at least three random seeds
- AUROC, AUPRC, F1, MCC, balanced accuracy
- Brier score and 15-bin ECE
- attack-family macro F1
- empirical conformal coverage, acceptance, and selective error
- per-attack detection rate
- 95% bootstrap confidence intervals

Use paired fold-seed results for significance testing. Do not treat individual
flow rows as independent replicates in a significance test.

## Failure Criteria

The proposed method should not be presented as successful if:

- it improves source validation but not held-out AUPRC/MCC;
- conformal acceptance collapses to near zero;
- gains disappear across seeds;
- raw IP/timestamp inclusion is necessary for the reported gain;
- one held-out dataset accounts for the entire average improvement.

