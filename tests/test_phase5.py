import numpy as np
import pytest

from scripts import phase5


def test_paired_ci_on_a_constant_difference_is_that_constant():
    a = np.random.default_rng(1).random(200)
    r = phase5.paired_ci(lambda i: (a[i] + 0.3).mean() - a[i].mean(), len(a))
    assert r["value"] == pytest.approx(0.3) and r["ci95"] == pytest.approx([0.3, 0.3])
    assert r["share_of_resamples_above_0"] == 1


def test_paired_ci_interval_covers_the_value_and_is_repeatable():
    a = np.random.default_rng(2).normal(size=500)
    r = phase5.paired_ci(lambda i: a[i].mean(), len(a))
    assert r["ci95"][0] < r["value"] < r["ci95"][1]
    assert r == phase5.paired_ci(lambda i: a[i].mean(), len(a))   # fixed seed


def test_phase5_cannot_load_test_days(monkeypatch):
    monkeypatch.delenv("TAXICAST_FINAL_RUN", raising=False)
    with pytest.raises(PermissionError):
        phase5.main("test")
