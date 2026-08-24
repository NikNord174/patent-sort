"""Draw where Dutch companies sit in the climate-tech patent map.

Joins the corpus labels with PatentsView assignees and their
countries, compares the class mix of NL-assigned patents against the
whole corpus, prints the top Dutch organizations, and saves the
figure to docs/dutch_climate.png.
"""
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from src.datatools.config import RAW_DIR, load_config
from src.datatools.loading import read_corpus
from src.datatools.tables import stream_tsv

FIGURE_PATH = Path("docs/dutch_climate.png")
ASSIGNEE_FILE = "g_assignee_disambiguated.tsv.zip"
LOCATION_FILE = "g_location_disambiguated.tsv.zip"
TOP_ORGANIZATIONS = 12


def country_by_location() -> dict:
    rows = stream_tsv(RAW_DIR / LOCATION_FILE)
    columns = next(rows)
    location, country = columns["location_id"], columns["disambig_country"]
    return {row[location]: row[country] for row in rows}


def dutch_patents(labels: dict) -> tuple[Counter, Counter]:
    """Count NL-assigned corpus patents per class and organization."""
    countries = country_by_location()
    rows = stream_tsv(RAW_DIR / ASSIGNEE_FILE)
    columns = next(rows)
    patent = columns["patent_id"]
    organization = columns["disambig_assignee_organization"]
    location = columns["location_id"]
    by_class, by_organization = Counter(), Counter()
    seen = set()
    for row in rows:
        if row[patent] not in labels or row[patent] in seen:
            continue
        if countries.get(row[location]) != "NL":
            continue
        seen.add(row[patent])
        by_class[labels[row[patent]]] += 1
        by_organization[row[organization] or "(individual)"] += 1
    return by_class, by_organization


def diagram(shares: pd.DataFrame, total_nl: int, path: Path) -> None:
    figure, axes = plt.subplots(figsize=(7, 4.5))
    positions = range(len(shares))
    axes.barh([p + 0.2 for p in positions], shares["corpus"],
              height=0.36, color="0.8", label="whole corpus")
    axes.barh([p - 0.2 for p in positions], shares["nl"],
              height=0.36, color="tab:orange",
              label=f"Dutch assignees (n={total_nl:,})")
    axes.set_yticks(list(positions), shares.index)
    axes.invert_yaxis()
    axes.set_xlabel("share of patents")
    axes.legend(loc="lower right")
    axes.grid(axis="x", color="0.9")
    figure.tight_layout()
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, dpi=150)


def main() -> None:
    config = load_config()
    corpus = read_corpus()
    labels = dict(zip(corpus["patent_id"], corpus["label"]))
    by_class, by_organization = dutch_patents(labels)
    total_nl = sum(by_class.values())

    shares = pd.DataFrame({
        "nl": pd.Series(by_class) / total_nl,
        "corpus": corpus["label"].value_counts() / len(corpus),
    }).loc[sorted(config["classes"])].fillna(0)
    print(f"NL-assigned corpus patents: {total_nl:,}")
    print(shares.round(3).to_string())
    print("\ntop NL organizations")
    for organization, count in by_organization.most_common(
            TOP_ORGANIZATIONS):
        print(f"{count:>6,}  {organization}")

    diagram(shares, total_nl, FIGURE_PATH)
    print(f"\nsaved {FIGURE_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"failed: {error!r}", file=sys.stderr)
        sys.exit(1)
