"""Unit tests for YAML configuration loading."""

from src.config import load_config


def test_all_configs_load() -> None:
    """Every required YAML config in configs/ should load cleanly."""
    for name in ("data", "model", "cloud", "recovery", "depth_damage", "scenarios"):
        cfg = load_config(name)
        assert isinstance(cfg, dict)
        assert len(cfg) > 0


def test_data_config_classes() -> None:
    """Data config defines 5 damage classes (0-4) and 256x256 crops."""
    cfg = load_config("data")
    assert cfg["xbd"]["crop_size"] == 256
    assert cfg["xbd"]["num_classes"] == 5
    assert set(cfg["xbd"]["class_names"].keys()) == {0, 1, 2, 3, 4}
