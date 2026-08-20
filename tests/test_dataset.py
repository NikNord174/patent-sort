import pytest

from src.datatools import dataset
from tests.conftest import write_table
from tests.test_tables import ABSTRACT_HEADER, CPC_HEADER, PATENT_HEADER
from tests.test_tables import cpc_row

CLASSES = ["Y02E", "Y02T", "Y02W"]


def patent_row(patent: str, date: str) -> list:
    return [patent, "utility", date, "title", "B2", "10", "0", "f"]


def write_corpus(tmp_path) -> None:
    write_table(tmp_path, "g_cpc_current", CPC_HEADER, [
        cpc_row("1", "Y02E"),
        cpc_row("2", "Y02T"),
        cpc_row("3", "Y02E"),
        cpc_row("3", "Y02T", "1"),      # ambiguous, dropped
        cpc_row("4", "Y02W"),
        cpc_row("5", "Y02E"),
        cpc_row("6", "Y02E"),
    ])
    write_table(tmp_path, "g_patent", PATENT_HEADER, [
        patent_row("1", "2020-05-01"),
        patent_row("2", "2012-01-15"),
        patent_row("4", "2008-01-01"),  # outside the window
        patent_row("5", "2021-03-03"),
        patent_row("6", "2022-07-07"),
    ])
    write_table(tmp_path, "g_patent_abstract", ABSTRACT_HEADER, [
        ["A  solar   cell.", "1"],
        ["An engine.", "2"],
        ["", "5"],                      # missing abstract
        ["A solar cell.", "6"],         # family duplicate of patent 1
    ])


def test_build_drops_counts_and_sorts(tmp_path) -> None:
    write_corpus(tmp_path)
    frame, stats = dataset.build(
        tmp_path, CLASSES, "2010-01-01", "2024-12-31")
    assert list(frame.columns) == dataset.DATASET_COLUMNS
    # Sorted by grant date: the engine precedes the solar cell. The
    # 2022 family duplicate of patent 1 is gone, the 2020 original kept
    assert frame["patent_id"].tolist() == ["2", "1"]
    assert frame["label"].tolist() == ["Y02T", "Y02E"]
    assert frame["abstract"].tolist() == ["An engine.", "A solar cell."]
    assert stats == {
        "y02_patents": 6,
        "multi_subclass": 1,
        "outside_window": 1,
        "missing_abstract": 1,
        "duplicate_abstract": 1,
        "kept": 2,
    }
    dropped = (stats["multi_subclass"] + stats["outside_window"]
               + stats["missing_abstract"] + stats["duplicate_abstract"])
    assert dropped + stats["kept"] == stats["y02_patents"]


def test_build_rejects_subclass_outside_config(tmp_path) -> None:
    write_corpus(tmp_path)
    with pytest.raises(ValueError, match="Y02W"):
        dataset.build(tmp_path, ["Y02E", "Y02T"],
                      "2010-01-01", "2024-12-31")
