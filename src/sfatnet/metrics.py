import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score


def eer_auc(labels, scores):
    """Positivo = fake (1). Ritorna EER %, AUC %, soglia all'EER."""
    fpr, tpr, thr = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return 100 * (fpr[i] + fnr[i]) / 2, 100 * roc_auc_score(labels, scores), float(thr[i])