import pytest
import pandas as pd

from src.validation.splits import SETS, random_split, temporal_split

VAL_START = "2023-01-01"
TEST_START = "2024-01-01"


@pytest.fixture
def granted() -> pd.Series:
    # Shuffled on purpose: splits must not rely on input order
    days = pd.date_range("2010-06-01", "2024-06-01", periods=30)
    return pd.Series(days.strftime("%Y-%m-%d")).sample(
        frac=1, random_state=1, ignore_index=True)


def assert_partition(sets: pd.DataFrame) -> None:
    assert (sets[list(SETS)].sum(axis=1) == 1).all()


def test_every_patent_lands_in_exactly_one_set(granted) -> None:
    assert_partition(temporal_split(granted, VAL_START, TEST_START))
    assert_partition(random_split(granted, VAL_START, TEST_START, 0))


def test_temporal_sets_are_time_ordered(granted) -> None:
    sets = temporal_split(granted, VAL_START, TEST_START)
    assert granted[sets["train"]].max() < granted[sets["val"]].min()
    assert granted[sets["val"]].max() < granted[sets["test"]].min()


def test_boundary_patent_goes_to_the_later_set() -> None:
    on_boundary = pd.Series([VAL_START])
    sets = temporal_split(on_boundary, VAL_START, TEST_START)
    assert bool(sets.loc[0, "val"])


def test_unordered_boundaries_raise(granted) -> None:
    with pytest.raises(ValueError):
        temporal_split(granted, TEST_START, VAL_START)


def test_random_split_keeps_temporal_sizes(granted) -> None:
    temporal = temporal_split(granted, VAL_START, TEST_START)
    random = random_split(granted, VAL_START, TEST_START, 0)
    assert random.sum().equals(temporal.sum())


def test_random_split_mixes_time(granted) -> None:
    sets = random_split(granted, VAL_START, TEST_START, 0)
    assert granted[sets["train"]].max() > granted[sets["val"]].min()


def test_random_split_is_seeded(granted) -> None:
    same = random_split(granted, VAL_START, TEST_START, 0)
    again = random_split(granted, VAL_START, TEST_START, 0)
    other = random_split(granted, VAL_START, TEST_START, 1)
    assert same.equals(again)
    assert not same.equals(other)
