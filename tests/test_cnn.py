import numpy as np
import pytest
import torch

from scripts import cnn, config, grids


@pytest.fixture
def fake_grids(tmp_path, monkeypatch):
    """Tiny grids on disk for train and val days only. Every map of a train day is all 1, of a val day all 2."""
    monkeypatch.delenv("TAXICAST_FINAL_RUN", raising=False)
    monkeypatch.setattr(grids, "GRID_DIR", tmp_path)
    for split, v in (("train", 1), ("val", 2)):
        for d in config.SPLIT[split]:
            np.save(tmp_path / f"{d}.npy", np.full((288, 4, 4), v, np.uint8))


def test_training_samples_come_from_train_days_only(fake_grids):
    data = cnn.Samples(grids.load_grids("train"))
    assert data.days == config.SPLIT["train"]
    x, y = data.batch(torch.arange(len(data)), tod=True)
    assert len(data) == 21 * (288 - 7)
    assert (x[:, :6] == 1).all() and (y == 1).all()   # no val (2) or test values anywhere
    assert x.shape == (len(data), 8, 4, 4)


def test_batch_inputs_are_six_maps_ending_two_bins_before_target():
    g = np.zeros((288, 1, 1), np.uint8)
    g[:, 0, 0] = np.arange(288) % 256
    data = cnn.Samples({"d": g})
    x, y = data.batch(torch.tensor([13]), tod=False)   # target bin 20
    assert x[0, :, 0, 0].tolist() == [13, 14, 15, 16, 17, 18] and y.item() == 20


def test_cnn_cannot_load_test_days(fake_grids):
    with pytest.raises(PermissionError):
        cnn.load_grids("test")


def test_unet_output_shape():
    assert cnn.UNet(8, 4)(torch.zeros(2, 8, 64, 64)).shape == (2, 64, 64)
