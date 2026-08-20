"""Print a first look at the assembled corpus.

Class sizes, abstract lengths, the class mix per year, a junk check,
and a few random abstracts per class for eyeballing. Reads
data/dataset.parquet; run make dataset first.
"""
import sys
import argparse

import pandas as pd

from src.datatools.loading import read_corpus

SHORT_WORDS = 30


def class_table(dataset: pd.DataFrame) -> pd.DataFrame:
    counts = dataset["label"].value_counts()
    return pd.DataFrame({
        "patents": counts,
        "share": (counts / len(dataset)).round(3),
    })


def length_table(dataset: pd.DataFrame) -> pd.DataFrame:
    words = dataset["abstract"].str.split().str.len()
    table = words.groupby(dataset["label"]).agg(
        median="median",
        p10=lambda lengths: lengths.quantile(0.1),
        p90=lambda lengths: lengths.quantile(0.9),
    )
    return table.astype(int).sort_values("median", ascending=False)


def year_mix(dataset: pd.DataFrame) -> pd.DataFrame:
    with_year = dataset.assign(year=dataset["grant_date"].str[:4])
    mix = with_year.pivot_table(
        index="year", columns="label", values="patent_id",
        aggfunc="count")
    return mix.fillna(0).astype(int)


def junk_report(dataset: pd.DataFrame) -> dict:
    """Short abstracts, and identical abstracts on several patents.

    Patents in one family (continuations, divisionals) often share an
    abstract verbatim; across split years that is a leakage channel,
    so the count is watched here.
    """
    words = dataset["abstract"].str.split().str.len()
    return {
        "short_abstracts": int((words < SHORT_WORDS).sum()),
        "duplicated_abstracts": int(
            dataset["abstract"].duplicated().sum()),
    }


def sample_block(dataset: pd.DataFrame, seed: int, per_class: int) -> str:
    lines = []
    for label, group in dataset.groupby("label"):
        picks = group.sample(min(per_class, len(group)),
                             random_state=seed)
        for _, patent in picks.iterrows():
            lines.append(
                f"[{label}] {patent.patent_id} {patent.grant_date}")
            lines.append(f"  {patent.abstract[:180]}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples", type=int, default=2,
                        help="abstracts to print per class")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    dataset = read_corpus()
    junk = junk_report(dataset)

    print(f"patents: {len(dataset)}")
    print("\n== class counts ==")
    print(class_table(dataset).to_string())
    print("\n== abstract length, words ==")
    print(length_table(dataset).to_string())
    print("\n== patents per year and class ==")
    print(year_mix(dataset).to_string())
    print("\n== junk check ==")
    print(f"abstracts under {SHORT_WORDS} words: "
          f"{junk['short_abstracts']}")
    print(f"duplicated abstracts: {junk['duplicated_abstracts']}")
    print(f"\n== samples, seed {args.seed} ==")
    print(sample_block(dataset, args.seed, args.samples))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"failed: {error!r}", file=sys.stderr)
        sys.exit(1)
