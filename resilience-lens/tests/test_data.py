"""Unit tests for src.data module."""

from src.data.check_data import DataStatus, check_datasets, format_data_instructions


def test_check_datasets_returns_status() -> None:
    """check_datasets should return a valid DataStatus without raising."""
    status = check_datasets()
    assert isinstance(status, DataStatus)
    msg = format_data_instructions(status)
    assert isinstance(msg, str) and len(msg) > 0
