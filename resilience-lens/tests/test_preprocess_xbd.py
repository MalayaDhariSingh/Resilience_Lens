"""Unit tests for xBD polygon rasterization and tensor encoding."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import resolve_project_path
from src.data.preprocess_xbd import rasterize_xbd_label
from src.data.xbd_dataset import encode_pre_post_pair


def test_rasterize_xbd_label(tmp_path: Path) -> None:
    """Polygon rasterization assigns damage class IDs 1..4 and building mask 1."""
    sample = {
        "metadata": {"width": 64, "height": 64},
        "features": {
            "xy": [
                {
                    "properties": {"feature_type": "building", "subtype": "destroyed"},
                    "wkt": "POLYGON ((10 10, 20 10, 20 20, 10 20, 10 10))",
                },
                {
                    "properties": {"feature_type": "building", "subtype": "no-damage"},
                    "wkt": "POLYGON ((30 30, 40 30, 40 40, 30 40, 30 30))",
                },
            ]
        },
    }
    lbl_path = tmp_path / "sample_post_disaster.json"
    lbl_path.write_text(json.dumps(sample), encoding="utf-8")

    dmg, bld = rasterize_xbd_label(lbl_path)
    assert dmg.shape == (64, 64)
    assert bld.shape == (64, 64)
    assert dmg[15, 15] == 4
    assert dmg[35, 35] == 1
    assert dmg[0, 0] == 0
    assert bld[15, 15] == 1
    assert bld[35, 35] == 1
    assert bld[0, 0] == 0


def test_encode_pre_post_pair_shape() -> None:
    """encode_pre_post_pair returns a (6, H, W) float32 tensor."""
    pre = np.zeros((256, 256, 3), dtype=np.uint8)
    post = np.ones((256, 256, 3), dtype=np.uint8) * 255
    t = encode_pre_post_pair(pre, post)
    assert tuple(t.shape) == (6, 256, 256)


def test_held_out_events_are_event_disjoint():
    from src.config import load_config

    splits = load_config("data")["xbd"]["split_events"]
    train = set(splits["train"])
    val = set(splits["val"])
    test = set(splits["test"])
    assert train.isdisjoint(val)
    train_val_test = train | val | test
    assert len(train_val_test) == len(train) + len(val) + len(test)
    assert {"hurricane-michael", "joplin-tornado", "sunda-tsunami"}.issubset(test)


def test_processed_manifest_events_are_disjoint():
    manifest = resolve_project_path("data/processed/manifest_full.csv")
    if manifest.exists():
        df = pd.read_csv(manifest)
        events = {split: set(df[df["split"] == split]["event"].astype(str)) for split in ("train", "val", "test")}
        assert events["train"].isdisjoint(events["val"])
        assert events["train"].isdisjoint(events["test"])
        assert events["val"].isdisjoint(events["test"])
