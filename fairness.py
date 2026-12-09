import numpy as np


def gap(values):
    return round(float(max(values) - min(values)) * 100, 2)


def dpd(preds, groups):
    # Demographic parity difference: how far apart the groups' positive rates are.
    return gap([preds[groups == g].mean() for g in np.unique(groups)])


def eod(labels, preds, groups):
    # Equalized odds difference: the bigger of the true positive rate gap and the false positive rate gap.
    tpr = [preds[(groups == g) & (labels == 1)].mean() for g in np.unique(groups)]
    fpr = [preds[(groups == g) & (labels == 0)].mean() for g in np.unique(groups)]
    return max(gap(tpr), gap(fpr))
