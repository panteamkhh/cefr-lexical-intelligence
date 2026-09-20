"""Tests for the Phase 1 data-cleaning pipeline."""

import pandas as pd
import pytest

from src.data_cleaning import clean_dataset

COLUMNS = ["#", "phrase", "level", "main category", "sub category"]


def _write_raw(tmp_path, rows):
    path = tmp_path / "raw.csv"
    pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)
    return path


def test_removes_exact_duplicates(tmp_path):
    raw = _write_raw(
        tmp_path,
        [
            [1, "go home", "A1", "Daily_Life", "Home"],
            [2, "go home", "A1", "Daily_Life", "Home"],
            [3, "go home", "A1", "Daily_Life", "Home"],
        ],
    )

    cleaned = clean_dataset(raw, tmp_path / "clean.csv")

    assert len(cleaned) == 1


def test_drops_index_like_columns(tmp_path):
    raw = _write_raw(
        tmp_path,
        [
            [1, "go home", "A1", "Daily_Life", "Home"],
            [2, "come back", "A2", "Daily_Life", "Movement"],
        ],
    )

    cleaned = clean_dataset(raw, tmp_path / "clean.csv")

    assert "#" not in cleaned.columns
    assert not any(column.startswith("unnamed") for column in cleaned.columns)


def test_phrase_is_lowercased_and_trimmed(tmp_path):
    raw = _write_raw(
        tmp_path,
        [[1, "  Go Home  ", "A1", "Daily_Life", "Home"]],
    )

    cleaned = clean_dataset(raw, tmp_path / "clean.csv")

    assert cleaned.loc[0, "phrase"] == "go home"


def test_missing_phrase_column_raises(tmp_path):
    path = tmp_path / "raw.csv"
    pd.DataFrame({"level": ["A1"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="phrase"):
        clean_dataset(path, tmp_path / "clean.csv")


def test_rows_with_missing_phrase_are_dropped(tmp_path):
    raw = _write_raw(
        tmp_path,
        [
            [1, None, "A1", "Daily_Life", "Home"],
            [2, "go home", "A1", "Daily_Life", "Home"],
        ],
    )

    cleaned = clean_dataset(raw, tmp_path / "clean.csv")

    assert len(cleaned) == 1
    assert cleaned.loc[0, "phrase"] == "go home"


def test_conflicting_levels_are_kept(tmp_path):
    raw = _write_raw(
        tmp_path,
        [
            [1, "run", "A1", "Daily_Life", "Movement"],
            [2, "run", "B2", "Daily_Life", "Movement"],
        ],
    )

    cleaned = clean_dataset(raw, tmp_path / "clean.csv")

    assert len(cleaned) == 2
    assert set(cleaned["level"]) == {"A1", "B2"}


def test_writes_csv_output(tmp_path):
    raw = _write_raw(tmp_path, [[1, "go home", "A1", "Daily_Life", "Home"]])
    output = tmp_path / "clean.csv"

    clean_dataset(raw, output)

    assert output.exists()
    assert len(pd.read_csv(output)) == 1
