import pandas as pd

from scripts.eda import class_table, junk_report, sample_block, year_mix


def make_dataset() -> pd.DataFrame:
    def patent(patent_id: str, label: str, words: int,
               grant_date: str, abstract: str | None = None) -> dict:
        return {
            "patent_id": patent_id,
            "grant_date": grant_date,
            "label": label,
            "abstract": abstract or " ".join(["word"] * words),
        }

    return pd.DataFrame([
        patent("1", "Y02E", 100, "2020-03-01"),
        patent("2", "Y02E", 120, "2020-06-01"),
        patent("3", "Y02E", 10, "2021-01-01"),
        patent("4", "Y02T", 90, "2021-05-01",
               abstract=" ".join(["word"] * 100)),
    ])


def test_class_table_counts_and_shares() -> None:
    table = class_table(make_dataset())
    assert table.loc["Y02E", "patents"] == 3
    assert float(table["share"].sum()) == 1.0


def test_year_mix_counts() -> None:
    mix = year_mix(make_dataset())
    assert mix.loc["2020", "Y02E"] == 2
    assert mix.loc["2021", "Y02E"] == 1
    assert mix.loc["2021", "Y02T"] == 1


def test_junk_report_flags_short_and_duplicates() -> None:
    junk = junk_report(make_dataset())
    assert junk["short_abstracts"] == 1
    # Patent 4 repeats patent 1's 100-word abstract verbatim
    assert junk["duplicated_abstracts"] == 1


def test_sample_block_prints_ids_and_labels() -> None:
    block = sample_block(make_dataset(), seed=0, per_class=1)
    assert "[Y02E]" in block and "[Y02T]" in block
