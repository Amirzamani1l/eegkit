def windows(trial, sfreq, win=2.0, step=0.5):
    """replay a recorded trial like a live signal, one window every `step` seconds"""
    w = int(win * sfreq)
    s = int(step * sfreq)
    for a in range(0, trial.shape[1] - w + 1, s):
        yield (a + w) / sfreq, trial[:, a:a + w]


def p_right(model, window):
    return float(model.predict_proba(window[None])[0, 1])


class Smoother:
    def __init__(self, alpha=0.5):
        self.alpha = alpha
        self.p = 0.5

    def update(self, p):
        self.p = self.alpha * p + (1 - self.alpha) * self.p
        return self.p
