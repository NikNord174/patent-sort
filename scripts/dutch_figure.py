"""Draw where Dutch companies sit in the climate-tech patent map.

Joins the corpus labels with PatentsView assignees and their
countries, compares the class mix of NL-assigned patents against the
whole corpus, prints the top Dutch organizations, and saves the
figure to docs/dutch_climate.png.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from src.datatools.config import RAW_DIR, load_config
from src.datatools.loading import read_corpus
from src.datatools.tables import stream_tsv
from src.figures.style import (
    BLUE, GRAY, INK, MUTED, readable, style)

FIGURE_PATH = Path("docs/dutch_climate.png")
LINKEDIN_PATH = Path("docs/dutch_climate_li.png")
CATEGORIES_PATH = Path("docs/dutch_categories.png")
WAVES_PATH = Path("docs/dutch_waves.png")
ASSIGNEE_FILE = "g_assignee_disambiguated.tsv.zip"
LOCATION_FILE = "g_location_disambiguated.tsv.zip"
TOP_ORGANIZATIONS = 12
TYPEFACE = {"font.family": "Avenir Next",
            "font.weight": "medium",
            "text.color": INK,
            "axes.labelweight": "medium"}


def country_by_location() -> dict:
    rows = stream_tsv(RAW_DIR / LOCATION_FILE)
    columns = next(rows)
    location, country = columns["location_id"], columns["disambig_country"]
    return {row[location]: row[country] for row in rows}


def dutch_patents(corpus: pd.DataFrame) -> pd.DataFrame:
    """One row per NL-assigned corpus patent: label, year, company."""
    labels = dict(zip(corpus["patent_id"], corpus["label"]))
    years = dict(zip(corpus["patent_id"],
                     corpus["grant_date"].str[:4].astype(int)))
    countries = country_by_location()
    rows = stream_tsv(RAW_DIR / ASSIGNEE_FILE)
    columns = next(rows)
    patent = columns["patent_id"]
    organization = columns["disambig_assignee_organization"]
    location = columns["location_id"]
    records, seen = [], set()
    for row in rows:
        if row[patent] not in labels or row[patent] in seen:
            continue
        if countries.get(row[location]) != "NL":
            continue
        seen.add(row[patent])
        records.append((labels[row[patent]], years[row[patent]],
                        row[organization] or "(individual)"))
    return pd.DataFrame(records,
                        columns=["label", "year", "organization"])


def diagram(shares: pd.DataFrame, total_nl: int, path: Path) -> None:
    with plt.rc_context(TYPEFACE):
        order = shares.sort_values("nl", ascending=False).index
        figure, axes = plt.subplots(figsize=(8, 4.6))
        positions = np.arange(len(order))
        axes.bar(positions - 0.21, shares.loc[order, "nl"],
                 width=0.4, color=BLUE,
                 label=f"Dutch assignees ({total_nl:,} patents)")
        axes.bar(positions + 0.21, shares.loc[order, "corpus"],
                 width=0.4, color=GRAY, label="whole corpus")
        axes.set_xticks(positions, readable(order), fontsize=10)
        axes.yaxis.set_major_formatter(
            PercentFormatter(1, decimals=0))
        axes.set_ylabel("share of climate patents", fontsize=11,
                        color=MUTED)
        axes.legend(frameon=False, fontsize=10.5, labelcolor=INK)
        style(axes)
        axes.tick_params(colors=MUTED, labelsize=10.5, length=0)
        figure.tight_layout()
        path.parent.mkdir(exist_ok=True)
        figure.savefig(path, dpi=150)


def _spread(values: dict, gap: float) -> dict:
    """Nudge label heights apart so close shares stay readable."""
    placed = {}
    last = None
    for key in sorted(values, key=values.get, reverse=True):
        height = values[key]
        if last is not None and last - height < gap:
            height = last - gap
        placed[key] = height
        last = height
    return placed


def composition_diagram(shares: pd.DataFrame, total_nl: int,
                        path: Path) -> None:
    """The world's mix vs the Dutch mix as two 100% columns, every
    segment connected; the Buildings wedge balloons at the base."""
    from src.figures.style import CLASS_NAMES, DARKGRAY, ORANGE

    # Buildings anchors the base; Energy and Transport are kept
    # apart so the two orange segments never touch
    stack = ["Y02B", "Y02E", "Y02D", "Y02T", "Y02P", "Y02A",
             "Y02W", "Y02C"]
    colors = {"Y02B": BLUE, "Y02E": ORANGE, "Y02T": ORANGE,
              "Y02D": GRAY, "Y02P": DARKGRAY, "Y02A": GRAY,
              "Y02W": DARKGRAY, "Y02C": GRAY}
    strong = {"Y02B", "Y02E", "Y02T"}
    width = 0.46

    figure, axes = plt.subplots(figsize=(10, 6.2))
    edges = {0: [0.0], 1: [0.0]}
    for column, series in ((0, shares["corpus"]), (1, shares["nl"])):
        bottom = 0.0
        for label in stack:
            axes.bar(column, series[label], width, bottom=bottom,
                     color=colors[label], edgecolor="white",
                     linewidth=1.2)
            bottom += series[label]
            edges[column].append(bottom)
    for index, label in enumerate(stack):
        axes.fill_between(
            [width / 2, 1 - width / 2],
            [edges[0][index], edges[1][index]],
            [edges[0][index + 1], edges[1][index + 1]],
            color=colors[label], alpha=0.16, linewidth=0)

    world_mid = {label: (edges[0][i] + edges[0][i + 1]) / 2
                 for i, label in enumerate(stack)}
    nl_mid = {label: (edges[1][i] + edges[1][i + 1]) / 2
              for i, label in enumerate(stack)}
    left = _spread(world_mid, 0.034)
    right = _spread(nl_mid, 0.034)
    for label in stack:
        emphasis = label in strong
        axes.text(-width / 2 - 0.05, left[label],
                  f"{CLASS_NAMES[label]}  "
                  f"{shares.loc[label, 'corpus']:.0%}",
                  ha="right", va="center", fontsize=10,
                  color=INK if emphasis else MUTED,
                  fontweight="bold" if emphasis else "normal")
        tail = "  " + CLASS_NAMES[label] if emphasis else ""
        axes.text(1 + width / 2 + 0.05, right[label],
                  f"{shares.loc[label, 'nl']:.0%}{tail}", ha="left",
                  va="center", fontsize=10.5,
                  color=INK if emphasis else MUTED,
                  fontweight="bold" if emphasis else "normal")

    for position, name in ((0, "World"), (1, "Netherlands")):
        axes.text(position, -0.035, name, ha="center", va="top",
                  fontsize=12, color=INK, fontweight="bold")

    axes.set_title(
        "The Netherlands patents light bulbs, not wind turbines",
        fontsize=16.5, color=INK, fontweight="bold", loc="left",
        pad=42)
    axes.text(0, 1.065,
              "Share of climate-tech patents by technology: the "
              f"world vs {total_nl:,} Dutch-assigned · US patents "
              "2010–2024",
              transform=axes.transAxes, fontsize=10.5, color=MUTED)
    axes.text(0, -0.06,
              "blue = overweight vs the world, orange = "
              "underweight · CPC Y02 classifications · "
              "PatentsView / USPTO",
              transform=axes.transAxes, fontsize=8.5, color=MUTED)

    axes.set_xlim(-1.05, 2.05)
    axes.set_ylim(-0.1, 1.05)
    axes.set_xticks([])
    axes.set_yticks([])
    for side in axes.spines.values():
        side.set_visible(False)
    figure.tight_layout()
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, dpi=150)


def categories_diagram(by_class: pd.Series, path: Path) -> None:
    """The Dutch slice alone: patent counts per technology."""
    order = by_class.sort_values(ascending=False)
    figure, axes = plt.subplots(figsize=(9, 4.8))
    axes.bar(np.arange(len(order)), order, width=0.62, color=BLUE)
    for position, count in enumerate(order):
        axes.text(position, count + 14, f"{count:,}", ha="center",
                  va="bottom", fontsize=10, color=INK,
                  fontweight="bold")
    axes.set_xticks(np.arange(len(order)), readable(order.index),
                    fontsize=9.5)
    axes.set_ylabel("Dutch-assigned patents, 2010–2024",
                    fontsize=10.5, color=MUTED)
    axes.set_title("Dutch climate patents by technology",
                   fontsize=14, color=INK, fontweight="bold",
                   loc="left", pad=14)
    style(axes)
    figure.tight_layout()
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, dpi=150)


# Philips-family curves share a blue ramp (one lab, four names);
# the other hues are a validated categorical palette
WAVE_COMPANIES = {
    "KONINKLIJKE PHILIPS ELECTRONICS NV":
        ("Philips Electronics", "#a9c8ec"),
    "KONINKLIJKE PHILIPS N.V.": ("Philips N.V.", "#6ba3e3"),
    "PHILIPS LIGHTING HOLDING B.V.":
        ("Philips Lighting", "#2a78d6"),
    "SIGNIFY HOLDING B.V.": ("Signify", "#1c4f91"),
    "NXP B.V.": ("NXP", "#d97706"),
    "SABIC Global Technologies B.V.": ("SABIC", "#9a7423"),
    "DSM IP ASSETS B.V.": ("DSM", "#2f9e8f"),
    "Nederlandse Organisatie voor toegepast-natuurwetenschappelijk "
    "onderzoek TNO": ("TNO", "#b0503c"),
    "ASML Netherlands B.V.": ("ASML", "#7b5ea7"),
    "GE Renewable Technologies Wind B.V.": ("GE Wind", "#bd5f8f"),
}


def waves_diagram(dutch: pd.DataFrame, path: Path) -> None:
    """Yearly output of the top Dutch patenters: the Philips
    dynasty passes the torch through its renames and spin-offs."""
    from scipy.interpolate import PchipInterpolator

    years = np.arange(2010, 2025)
    dense = np.linspace(2010, 2024, 320)
    with plt.rc_context(TYPEFACE):
        figure, axes = plt.subplots(figsize=(10, 5.4))
        peaks = []
        for organization, (name, color) in WAVE_COMPANIES.items():
            counts = (dutch.loc[dutch["organization"] == organization,
                                "year"].value_counts()
                      .reindex(years, fill_value=0).sort_index())
            rolled = counts.rolling(
                3, center=True, min_periods=1).mean()
            # A monotone spline keeps the waves flowing without the
            # overshoot a plain cubic would invent
            wave = PchipInterpolator(years, rolled)(dense).clip(0)
            axes.fill_between(dense, wave, color=color, alpha=0.18,
                              linewidth=0)
            axes.plot(dense, wave, color=color, linewidth=2.4,
                      label=name, solid_capstyle="round")
            if "Philips" in name or name == "Signify":
                peaks.append((dense[wave.argmax()], wave.max(), name))
        for year, height, name in peaks:
            # The first wave's label sits inside its own pale fill,
            # clear of the legend column above it
            lift = -8.5 if name == "Philips Electronics" else 2.2
            axes.text(year, height + lift, name, ha="center",
                      fontsize=12, color=INK, fontweight="bold")

        axes.set_title("One lab, changing names",
                       fontsize=19, color=INK, fontweight="bold",
                       loc="left", pad=36)
        axes.text(0, 1.075, "How Dutch climate patenting passed "
                  "between Philips, its spin-offs, and the rest of "
                  "the top ten",
                  transform=axes.transAxes, fontsize=12,
                  color=MUTED, fontweight="medium")
        axes.text(0, -0.11, "Patents per year, smoothed 3-year "
                  "average · US patents with CPC Y02 climate tags · "
                  "PatentsView / USPTO",
                  transform=axes.transAxes, fontsize=9.5,
                  color=MUTED, fontweight="medium")
        axes.set_xticks(list(years)[::2])
        axes.set_yticks([0, 40, 80], ["0", "40", "80 patents/yr"],
                        fontsize=10)
        axes.set_ylim(0, 92)
        axes.legend(frameon=False, fontsize=9, labelcolor=INK,
                    ncol=1, loc="upper left", labelspacing=0.32,
                    handlelength=1.5, borderaxespad=0.1)
        style(axes)
        axes.tick_params(colors=MUTED, labelsize=11, length=0)
        axes.spines["left"].set_visible(False)
        figure.tight_layout()
        path.parent.mkdir(exist_ok=True)
        figure.savefig(path, dpi=150)


def main() -> None:
    config = load_config()
    corpus = read_corpus()
    dutch = dutch_patents(corpus)
    total_nl = len(dutch)
    by_class = dutch["label"].value_counts()

    shares = pd.DataFrame({
        "nl": by_class / total_nl,
        "corpus": corpus["label"].value_counts() / len(corpus),
    }).loc[sorted(config["classes"])].fillna(0)
    print(f"NL-assigned corpus patents: {total_nl:,}")
    print(shares.round(3).to_string())
    print("\ntop NL organizations")
    top = dutch["organization"].value_counts()
    for organization, count in top.head(TOP_ORGANIZATIONS).items():
        print(f"{count:>6,}  {organization}")

    diagram(shares, total_nl, FIGURE_PATH)
    composition_diagram(shares, total_nl, LINKEDIN_PATH)
    categories_diagram(by_class, CATEGORIES_PATH)
    waves_diagram(dutch, WAVES_PATH)
    print(f"\nsaved {FIGURE_PATH}, {LINKEDIN_PATH}, "
          f"{CATEGORIES_PATH}, {WAVES_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"failed: {error!r}", file=sys.stderr)
        sys.exit(1)
