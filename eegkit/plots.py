import os
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


def _prep(path):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def psd_compare(raw_before, raw_after, path="figures/psd.png"):
    _prep(path)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    raw_before.compute_psd(fmax=60, verbose="ERROR").plot(axes=axes[0], show=False)
    raw_after.compute_psd(fmax=60, verbose="ERROR").plot(axes=axes[1], show=False)
    axes[0].set_title("raw")
    axes[1].set_title("filtered")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def confusion(y_true, y_pred, path="figures/confusion.png", title=""):
    _prep(path)
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["left", "right"], ax=ax, colorbar=False)
    ax.set_title(title)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
