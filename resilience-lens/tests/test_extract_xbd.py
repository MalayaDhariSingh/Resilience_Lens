"""Unit tests for src.data.extract_xbd."""

from pathlib import Path

from src.data.extract_xbd import parse_disaster_event, scan_extracted_xbd


def test_parse_disaster_event() -> None:
    assert parse_disaster_event("midwest-flooding_00000172_post_disaster.png") == "midwest-flooding"
    assert parse_disaster_event("hurricane-florence_00000387_pre_disaster.json") == "hurricane-florence"


def test_scan_extracted_xbd_empty_tmp(tmp_path: Path) -> None:
    """scan_extracted_xbd counts pairs and labels accurately on synthetic directory."""
    img_dir = tmp_path / "train" / "images"
    lbl_dir = tmp_path / "train" / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    (img_dir / "socal-fire_00000001_pre_disaster.png").write_bytes(b"png")
    (img_dir / "socal-fire_00000001_post_disaster.png").write_bytes(b"png")
    (lbl_dir / "socal-fire_00000001_pre_disaster.json").write_text("{}", encoding="utf-8")
    (lbl_dir / "socal-fire_00000001_post_disaster.json").write_text("{}", encoding="utf-8")

    summary = scan_extracted_xbd(tmp_path)
    assert "train" in summary
    assert summary["train"]["socal-fire"]["pairs"] == 1
    assert summary["train"]["socal-fire"]["post_labels"] == 1
