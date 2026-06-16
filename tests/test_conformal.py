import numpy as np

from portal_nf.evaluate import _conformal_metrics, _conformal_threshold


def test_conformal_outputs_are_bounded() -> None:
    labels = np.asarray([0, 0, 1, 1, 1, 0])
    probabilities = np.asarray([0.1, 0.3, 0.8, 0.6, 0.9, 0.2])
    threshold = _conformal_threshold(labels, probabilities, alpha=0.2)
    metrics = _conformal_metrics(labels, probabilities, threshold)
    assert 0.0 <= threshold <= 1.0
    assert 0.0 <= metrics["coverage"] <= 1.0
    assert 0.0 <= metrics["singleton_acceptance_rate"] <= 1.0

