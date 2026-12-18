import numpy as np
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

from .preprocess import make_crops


def csp_lda(n_components=6):
    return make_pipeline(CSP(n_components=n_components, reg="ledoit_wolf", log=True), LDA())


def cross_val(X, y, sfreq, model_fn=csp_lda, folds=5, seed=0):
    """split by trial first, crop after, so windows of one trial never leak into test"""
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    true, pred = [], []
    for tr, te in skf.split(X, y):
        Xa, ya = make_crops(X[tr], y[tr], sfreq)
        Xb, yb = make_crops(X[te], y[te], sfreq)
        m = model_fn()
        m.fit(Xa, ya)
        pred.append(m.predict(Xb))
        true.append(yb)
    return np.concatenate(true), np.concatenate(pred)
