import numpy as np


def clean(raw, low=1.0, high=40.0, notch=60.0):
    raw = raw.copy()
    if notch and notch < high:
        raw.notch_filter(notch, verbose="ERROR")
    raw.filter(low, high, verbose="ERROR")
    return raw


def make_crops(X, y, sfreq, win=2.0, step=0.5):
    """cut every trial into overlapping windows, window gets the trial label"""
    w = int(win * sfreq)
    s = int(step * sfreq)
    xs, ys = [], []
    for trial, label in zip(X, y):
        for a in range(0, trial.shape[1] - w + 1, s):
            xs.append(trial[:, a:a + w])
            ys.append(label)
    return np.array(xs), np.array(ys)
