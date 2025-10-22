import numpy as np
from sklearn.calibration import calibration_curve

def reliability_bins(y_true, y_prob, n_bins=10):
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)
    return {'mean_pred': mean_pred.tolist(), 'frac_pos': frac_pos.tolist()}
