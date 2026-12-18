import argparse

import numpy as np
from sklearn.model_selection import train_test_split

from eegkit.game import run
from eegkit.models import csp_lda
from eegkit.preprocess import make_crops

ap = argparse.ArgumentParser()
ap.add_argument("--subject", type=int, default=1)
ap.add_argument("--model", choices=["csp", "eegnet"], default="csp")
ap.add_argument("--trials", type=int, default=8)
ap.add_argument("--fake", action="store_true", help="synthetic data, no download")
ap.add_argument("--headless", action="store_true")
args = ap.parse_args()

if args.fake:
    from eegkit.synth import fake_trials
    X, y, sf = fake_trials()
else:
    from eegkit.load import get_trials
    X, y, sf = get_trials(args.subject)

tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=1)
Xa, ya = make_crops(X[tr], y[tr], sf)

if args.model == "eegnet":
    from eegkit.eegnet import EEGNetClassifier
    model = EEGNetClassifier().fit(Xa, ya)
else:
    model = csp_lda().fit(Xa, ya)

acc = run(model, X[te], y[te], sf, n_trials=args.trials, headless=args.headless)
if acc is not None:
    print(f"trial accuracy in demo: {acc:.2f}")
