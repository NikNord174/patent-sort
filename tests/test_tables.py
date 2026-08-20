from src.datatools import tables
from tests.conftest import write_table

CPC_HEADER = ["patent_id", "cpc_sequence", "cpc_section", "cpc_class",
              "cpc_subclass", "cpc_group", "cpc_type"]
PATENT_HEADER = ["patent_id", "patent_type", "patent_date",
                 "patent_title", "wipo_kind", "num_claims", "withdrawn",
                 "filename"]
ABSTRACT_HEADER = ["patent_abstract", "patent_id"]


def cpc_row(patent: str, subclass: str, sequence: str = "0") -> list:
    return [patent, sequence, subclass[0], subclass[:3], subclass,
            f"{subclass}10/50", "additional"]


def test_single_subclass_kept_multi_dropped(tmp_path) -> None:
    path = write_table(tmp_path, "cpc", CPC_HEADER, [
        cpc_row("1", "Y02E"),
        cpc_row("1", "Y02E", "1"),      # same subclass twice is fine
        cpc_row("2", "Y02E"),
        cpc_row("2", "Y02T", "1"),      # two subclasses: ambiguous
        cpc_row("3", "H01L"),           # no Y02 tag at all
    ])
    labels, stats = tables.y02_single_labels(path)
    assert labels == {"1": "Y02E"}
    assert stats == {"y02_patents": 2, "multi_subclass": 1}


def test_grant_dates_window_bounds_inclusive(tmp_path) -> None:
    def patent_row(patent: str, date: str) -> list:
        return [patent, "utility", date, "title", "B2", "10", "0", "f"]

    path = write_table(tmp_path, "patent", PATENT_HEADER, [
        patent_row("1", "2010-01-01"),
        patent_row("2", "2024-12-31"),
        patent_row("3", "2009-12-31"),
        patent_row("4", "2015-06-01"),
    ])
    dates, outside = tables.grant_dates(
        path, {"1", "2", "3"}, "2010-01-01", "2024-12-31")
    assert dates == {"1": "2010-01-01", "2": "2024-12-31"}
    assert outside == 1                 # patent 4 was never asked for


def test_abstracts_filter_and_collapse_whitespace(tmp_path) -> None:
    path = write_table(tmp_path, "abstract", ABSTRACT_HEADER, [
        ['A  "solar"\ncell.', "1"],
        ["Unwanted.", "2"],
    ])
    assert list(tables.abstracts(path, {"1"})) == [
        ("1", 'A "solar" cell.')]
