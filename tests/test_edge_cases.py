"""Edge cases for the streaming helpers (Smoother, windows)."""

import numpy as np

from eegkit.stream import Smoother, windows


def test_smoother_starts_at_chance():
    assert Smoother().p == 0.5


def test_smoother_stays_within_unit_interval():
    s = Smoother(alpha=0.3)
    for p in (0.0, 1.0, 1.0, 0.0, 0.5, 1.0, 0.0):
        value = s.update(p)
        assert 0.0 <= value <= 1.0


def test_smoother_alpha_one_follows_input():
    s = Smoother(alpha=1.0)
    assert s.update(0.9) == 0.9
    assert s.update(0.1) == 0.1


def test_smoother_alpha_zero_never_moves():
    s = Smoother(alpha=0.0)
    for _ in range(5):
        assert s.update(1.0) == 0.5


def test_smoother_moves_down_toward_zero():
    s = Smoother(alpha=0.5)
    for _ in range(10):
        s.update(0.0)
    assert s.p < 0.05


def test_windows_exact_fit_yields_one():
    trial = np.zeros((4, 320))  # exactly one 2s window at 160 Hz
    result = list(windows(trial, 160))
    assert len(result) == 1
    end_time, window = result[0]
    assert end_time == 2.0
    assert window.shape == (4, 320)


def test_windows_shorter_than_window_yields_nothing():
    trial = np.zeros((4, 100))  # shorter than one 2s window at 160 Hz
    assert list(windows(trial, 160)) == []


def test_windows_end_times_increase_by_step():
    trial = np.zeros((2, 640))  # 4s at 160 Hz
    end_times = [t for t, _ in windows(trial, 160, win=2.0, step=0.5)]
    assert end_times == [2.0, 2.5, 3.0, 3.5, 4.0]


def test_windows_custom_size():
    trial = np.zeros((3, 1000))
    result = list(windows(trial, 100, win=1.0, step=1.0))
    assert len(result) == 10
    assert all(window.shape == (3, 100) for _, window in result)
