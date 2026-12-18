import numpy as np


def fake_trials(n=60, n_ch=16, sfreq=160, secs=4, seed=0):
    """random data with a mu rhythm that drops on one side, only for tests and offline demo"""
    rng = np.random.default_rng(seed)
    T = int(secs * sfreq)
    t = np.arange(T) / sfreq
    y = np.tile([0, 1], n // 2)
    rng.shuffle(y)
    X = rng.standard_normal((n, n_ch, T))
    for i in range(n):
        for ch in (3, 12):
            phase = rng.uniform(0, 2 * np.pi)
            X[i, ch] += 2.5 * np.sin(2 * np.pi * 10 * t + phase)
        # imagining right hand weakens the rhythm on the left side, and the other way round
        weak = 3 if y[i] == 1 else 12
        X[i, weak] *= 0.4
    return X, y, float(sfreq)
