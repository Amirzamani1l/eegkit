import numpy as np
import torch
from torch import nn

from eegkit.eegnet import EEGNet, EEGNetClassifier


def test_fit_four_classes_original_labels():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((16, 4, 128)).astype(np.float32)
    y = np.array([1, 2, 3, 4] * 4)
    clf = EEGNetClassifier(epochs=1, device="cpu").fit(X, y)
    proba = clf.predict_proba(X)
    assert proba.shape == (16, 4)
    assert set(clf.predict(X)).issubset({1, 2, 3, 4})


def test_shape_probe_does_not_pollute_batchnorm():
    net = EEGNet(n_ch=4, n_times=128)
    for module in net.modules():
        if isinstance(module, nn.BatchNorm2d):
            assert torch.all(module.running_mean == 0)
            assert torch.all(module.running_var == 1)
