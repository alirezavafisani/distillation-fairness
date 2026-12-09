import numpy as np

from fairness import dpd, eod


def test_dpd_is_gap_in_positive_rate():
    preds = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    groups = np.array(["female"] * 4 + ["male"] * 4)
    # female 2/4 positive, male 1/4 positive
    assert dpd(preds, groups) == 25.0


def test_eod_takes_the_bigger_of_tpr_and_fpr_gaps():
    labels = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    preds = np.array([1, 1, 0, 0, 1, 0, 1, 1])
    groups = np.array(["female"] * 4 + ["male"] * 4)
    # TPR female 1.0, male 0.5 -> gap 50. FPR female 0.0, male 1.0 -> gap 100.
    assert eod(labels, preds, groups) == 100.0


def test_fair_model_scores_zero():
    labels = np.array([1, 0, 1, 0])
    preds = np.array([1, 0, 1, 0])
    groups = np.array(["female", "female", "male", "male"])
    assert dpd(preds, groups) == 0.0
    assert eod(labels, preds, groups) == 0.0
