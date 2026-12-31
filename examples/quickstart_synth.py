"""Quickstart: CSP + LDA on synthetic EEG data — no dataset download needed.

Generates fake motor-imagery trials with a planted mu-rhythm difference
(eegkit.synth.fake_trials), then evaluates the CSP+LDA baseline with
trial-level cross-validation, exactly like the real PhysioNet pipeline.

Run from the repository root:

    python examples/quickstart_synth.py

Expected output: accuracy well above chance (the synthetic signal is
deliberately easy). This checks your installation end to end; for real
data see train.py.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eegkit.models import csp_lda, cross_val
from eegkit.synth import fake_trials


def main():
    X, y, sfreq = fake_trials(n=60)
    print(f"synthetic trials: {X.shape[0]} trials, {X.shape[1]} channels, "
          f"{X.shape[2]} samples @ {sfreq:.0f} Hz")
    true, pred = cross_val(X, y, sfreq, csp_lda)
    accuracy = (true == pred).mean()
    print(f"CSP+LDA cross-validated accuracy: {accuracy:.1%} "
          f"({len(true)} windows, chance = 50%)")


if __name__ == "__main__":
    main()
