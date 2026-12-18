import argparse

import numpy as np

from eegkit.load import IMAGERY_RUNS, MOVEMENT_RUNS, MOTOR, get_trials
from eegkit.models import csp_lda, cross_val
from eegkit.plots import confusion

ap = argparse.ArgumentParser()
ap.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
ap.add_argument("--all-channels", action="store_true", help="use all 64 instead of motor area")
ap.add_argument("--movement", action="store_true", help="add the real-movement runs as extra trials")
args = ap.parse_args()

channels = None if args.all_channels else MOTOR
runs = IMAGERY_RUNS + MOVEMENT_RUNS if args.movement else IMAGERY_RUNS

all_true, all_pred = [], []
for s in args.subjects:
    X, y, sf = get_trials(s, channels=channels, runs=runs)
    true, pred = cross_val(X, y, sf, csp_lda)
    print(f"subject {s:3d}  trials {len(y):3d}  acc {(true == pred).mean():.3f}")
    all_true.append(true)
    all_pred.append(pred)

true = np.concatenate(all_true)
pred = np.concatenate(all_pred)
print(f"mean acc {np.mean(true == pred):.3f}")
confusion(true, pred, title="CSP + LDA")
print("saved figures/confusion.png")
