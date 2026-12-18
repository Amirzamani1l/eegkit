import argparse

import numpy as np
from sklearn.model_selection import train_test_split

from eegkit.load import get_trials
from eegkit.preprocess import make_crops
from eegkit.eegnet import EEGNetClassifier
from eegkit.plots import confusion

ap = argparse.ArgumentParser()
ap.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
ap.add_argument("--epochs", type=int, default=60)
args = ap.parse_args()

# eegnet needs more data than csp, so all chosen subjects go into one model
Xs, ys = [], []
for s in args.subjects:
    X, y, sf = get_trials(s, low=4.0, high=38.0)
    Xs.append(X)
    ys.append(y)
X = np.concatenate(Xs)
y = np.concatenate(ys)

tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=0)
Xa, ya = make_crops(X[tr], y[tr], sf)
Xb, yb = make_crops(X[te], y[te], sf)

clf = EEGNetClassifier(epochs=args.epochs).fit(Xa, ya, verbose=True)
pred = clf.predict(Xb)
print(f"test acc {np.mean(pred == yb):.3f}  ({len(yb)} windows)")
confusion(yb, pred, "figures/confusion_eegnet.png", "EEGNet")
