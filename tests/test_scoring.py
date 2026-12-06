import numpy as np
import pytest

from scripts.scoring import DAY_BINS, active_cells, inputs, outage_bins, sample_targets, score


def busy_day():
    g = np.zeros((288, 4, 4), np.uint8)
    g[:, 0, 0] = 1
    return g


def test_outage_only_counts_daytime_empty_bins():
    g = busy_day()
    g[10] = 0    # 4:50 am, night: not an outage
    g[100] = 0   # daytime: outage
    g[DAY_BINS.stop] = 0   # 11 pm: not an outage
    assert np.flatnonzero(outage_bins(g)).tolist() == [100]


def test_samples_touching_an_outage_are_dropped():
    g = busy_day()
    assert sample_targets(g).tolist() == list(range(7, 288))   # 281 samples, first target bin 7
    g[100] = 0
    ts = sample_targets(g)
    # bin 100 is in the window (t-7 .. t) of targets 100 to 107, as input or as target
    assert not set(range(100, 108)) & set(ts)
    assert {99, 108} <= set(ts) and len(ts) == 281 - 8


def test_inputs_are_six_maps_ending_two_bins_before_target():
    g = np.zeros((288, 1, 1))
    g[:, 0, 0] = np.arange(288)
    assert inputs(g, [20])[0, :, 0, 0].tolist() == [13, 14, 15, 16, 17, 18]


def test_active_cells():
    a, b = np.zeros((3, 2, 2)), np.zeros((3, 2, 2))
    a[1, 0, 1], b[2, 1, 1] = 1, 3
    assert active_cells([a, b]).tolist() == [[False, True], [False, True]]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # the daytime scope has no busy cell, so its means are empty
def test_score_errors_ignore_inactive_cells_and_split_daytime():
    active = np.array([[True, True], [True, False]])
    true = np.zeros((2, 2, 2))
    true[0, 0, 1] = 2    # night sample, busy cell, predicted 0: error 2
    pred = np.zeros((2, 2, 2))
    pred[0, 0, 0] = 3    # night sample, empty active cell: error 3
    pred[1, 1, 1] = 99   # daytime sample, inactive cell: ignored
    r = score(pred, true, np.array([0, 100]), active)
    a = r["all_hours"]
    assert a["mae"] == pytest.approx(5 / 6)
    assert a["rmse"] == pytest.approx(np.sqrt(13 / 6))
    assert a["mae_busy_cells"] == pytest.approx(2)
    assert r["daytime"]["rmse"] == 0 and r["daytime"]["samples"] == 1


def test_top10_hit_rate_counts_true_hotspots_found():
    active = np.ones((1, 12), bool)
    true = np.zeros((1, 1, 12))
    true[0, 0, :5] = [5, 4, 3, 2, 1]                  # only 5 busy cells, so 5 true hotspots
    pred = np.zeros((1, 1, 12))
    pred[0, 0, [0, 1, 7]] = [1, 1, 1]                 # 3 predicted, 2 right
    assert score(pred, true, np.array([100]), active)["daytime"]["top10_hit_rate"] == pytest.approx(2 / 5)


def test_hotspot_ties_at_tenth_value_all_count():
    active = np.ones((1, 20), bool)
    true = np.ones((1, 1, 20))                        # 20 cells tied at 1: any 10 of them are right
    pred = np.zeros((1, 1, 20))
    pred[0, 0, 10:] = 1
    assert score(pred, true, np.array([100]), active)["daytime"]["top10_hit_rate"] == 1


def test_predicted_ties_are_not_broken_by_cell_index():
    active = np.ones((1, 400), bool)
    true = np.zeros((1, 1, 400))
    true[0, 0, 390:] = 1                              # the 10 hotspots are the last cells
    pred = np.ones((1, 1, 400))                       # a flat forecast: every cell tied
    hit = [score(pred, true, np.array([100]), active)["daytime"]["top10_hit_rate"] for _ in range(2)]
    assert hit[0] == hit[1]                           # fixed seed: same answer every run
    stack = np.repeat(pred, 200, 0), np.repeat(true, 200, 0)
    many = score(*stack, np.full(200, 100), active)["daytime"]["top10_hit_rate"]
    assert 0 < many < 0.1                             # about 10 / 400 by chance, not 0 as index order gives


def test_all_zeros_has_no_hotspots():
    active = np.ones((1, 3), bool)
    true = np.array([[[1.0, 0, 2]]])
    assert score(np.zeros_like(true), true, np.array([100]), active)["daytime"]["top10_hit_rate"] == 0
