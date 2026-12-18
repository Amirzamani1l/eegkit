import numpy as np

from eegkit.models import csp_lda, cross_val
from eegkit.preprocess import make_crops
from eegkit.stream import Smoother, windows
from eegkit.synth import fake_trials


def test_crops_shape():
    X, y, sf = fake_trials(n=10)
    Xc, yc = make_crops(X, y, sf, win=2.0, step=0.5)
    assert Xc.shape[1:] == (16, 320)
    assert len(Xc) == len(yc) == 10 * 5


def test_csp_lda_finds_signal():
    X, y, sf = fake_trials(n=60)
    true, pred = cross_val(X, y, sf, csp_lda)
    assert (true == pred).mean() > 0.8


def test_windows_count():
    X, y, sf = fake_trials(n=2)
    assert len(list(windows(X[0], sf))) == 5


def test_smoother_moves_toward_input():
    s = Smoother(alpha=0.5)
    for _ in range(10):
        s.update(1.0)
    assert s.p > 0.95
