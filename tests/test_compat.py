import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.compat import roc_auc_binary, roc_curve_binary


def test_roc_helpers_ignore_nonfinite_scores():
    y_true = np.array([1, 1, 0, 0])
    y_score = np.array([0.9, np.nan, 0.2, np.inf], dtype=float)
    fpr, tpr, thresholds = roc_curve_binary(y_true, y_score)
    assert len(fpr) >= 2
    assert np.isfinite(fpr).all()
    assert np.isfinite(tpr).all()
    auc = roc_auc_binary(y_true, y_score)
    assert np.isfinite(auc)
