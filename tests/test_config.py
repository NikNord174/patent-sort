from datetime import date

from src.datatools import config


def test_window_is_pinned_and_ordered() -> None:
    cfg = config.load_config()
    start = config.parse_day(cfg["window"]["start"])
    end = config.parse_day(cfg["window"]["end"])
    assert start == date(2010, 1, 1)
    assert end == date(2024, 12, 31)
    assert start < end


def test_eight_unique_y02_classes() -> None:
    classes = config.load_config()["classes"]
    assert len(classes) == 8
    assert len(set(classes)) == 8
    assert all(name.startswith("Y02") for name in classes)


def test_source_names_the_five_tables() -> None:
    source = config.load_config()["source"]
    assert source["zenodo_record"]
    assert len(source["files"]) == 5
    assert len(set(source["files"])) == 5


def test_split_boundaries_ordered_and_inside_window() -> None:
    cfg = config.load_config()
    window_start = config.parse_day(cfg["window"]["start"])
    window_end = config.parse_day(cfg["window"]["end"])
    val_start = config.parse_day(cfg["split"]["val_start"])
    test_start = config.parse_day(cfg["split"]["test_start"])
    assert window_start < val_start < test_start < window_end


def test_parse_day_accepts_string_and_date() -> None:
    assert config.parse_day("2010-01-01") == date(2010, 1, 1)
    assert config.parse_day(date(2010, 1, 1)) == date(2010, 1, 1)
