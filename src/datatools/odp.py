"""Parse the USPTO Open Data Portal products for the epilogue.

The corpus mirror ends at 2024-12-31; later grants come from two ODP
products: the CPC Master Classification File (grant dates and the
current CPC view - Y02 tags arrive in sweeps after grant, so the
at-issue weekly XML cannot label) and the weekly grant bibliographic
XML (abstracts). Both formats differ from PatentsView, hence
parsers separate from tables.py.
"""
import re
import statistics
import zipfile
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from typing import Iterator


def _local(tag: str) -> str:
    return tag.rpartition("}")[2]


def mcf_records(zip_path: Path,
                start_number: int) -> Iterator[tuple]:
    """Yield (patent_number, grant_date, y02_subclasses) records.

    The archive holds ~258 chunks of 50,000 patent numbers each,
    named by their first number; only chunks that can reach
    start_number are opened.
    """
    with zipfile.ZipFile(zip_path) as archive:
        for name in sorted(archive.namelist()):
            match = re.search(r"_(\d{8})\.xml$", name)
            if not match or int(match.group(1)) + 50_000 <= start_number:
                continue
            with archive.open(name) as handle:
                yield from _mcf_file(handle)


def _mcf_file(handle) -> Iterator[tuple]:
    for _, element in ElementTree.iterparse(handle, events=("end",)):
        if _local(element.tag) != "CPCMasterClassificationRecord":
            continue
        number = date = None
        subclasses = set()
        for node in element.iter():
            local = _local(node.tag)
            text = (node.text or "").strip()
            if local == "PatentNumber":
                number = text
            elif local == "GrantDate":
                date = text
            elif local == "CPCClassification":
                parts = {_local(child.tag): (child.text or "").strip()
                         for child in node}
                code = (parts.get("CPCSection", "")
                        + parts.get("Class", "")
                        + parts.get("Subclass", ""))
                if code.startswith("Y02"):
                    subclasses.add(code)
        element.clear()
        if number and date:
            yield number, date, subclasses


def best_weeklies(directory: Path) -> list[Path]:
    """One file per week: the highest revision wins, date order."""
    best: dict = {}
    for path in sorted(directory.glob("ipgb*.zip")):
        match = re.match(
            r"ipgb(\d{8})_wk\d+(?:_r(\d+))?\.zip", path.name)
        if not match:
            continue
        stamp, revision = match.group(1), int(match.group(2) or 0)
        if stamp not in best or revision > best[stamp][0]:
            best[stamp] = (revision, path)
    return [pair[1] for _, pair in sorted(best.items())]


def weekly_abstracts(path: Path, wanted: set) -> Iterator[tuple]:
    """Yield (patent_id, abstract) for wanted ids from one weekly.

    The file concatenates thousands of standalone XML documents, so
    it is split on the declarations; a cheap id check skips the full
    parse for the ~95% of grants that carry no Y02 label.
    """
    with zipfile.ZipFile(path) as archive:
        inner = next(name for name in archive.namelist()
                     if name.endswith(".xml"))
        text = archive.read(inner).decode("utf-8", errors="replace")
    for chunk in text.split("<?xml ")[1:]:
        match = re.search(r"<doc-number>([^<]+)</doc-number>", chunk)
        if not match or match.group(1) not in wanted:
            continue
        try:
            root = ElementTree.fromstring("<?xml " + chunk)
        except ElementTree.ParseError:
            # A DTD-only entity the parser cannot resolve: counted
            # by the caller as a missing abstract
            continue
        for node in root.iter("abstract"):
            abstract = " ".join("".join(node.itertext()).split())
            if abstract:
                yield match.group(1), abstract
            break


def maturity_cut(monthly: dict) -> str:
    """Last month before Y02 tagging density collapses.

    Y02 tags keep arriving after grant, so trailing months are
    undertagged. Walking forward, the cut is the month before the
    first one that falls under half the 2025 monthly median.
    """
    median = statistics.median(
        count for month, count in monthly.items()
        if month.startswith("2025"))
    cut = None
    for month in sorted(monthly):
        if monthly[month] < median / 2:
            break
        cut = month
    return cut
