"""Stream the zipped PatentsView TSV tables without extracting them."""
import csv
import io
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Iterator

# Abstract rows run long
csv.field_size_limit(10_000_000)


def stream_tsv(path: Path) -> Iterator:
    """Yield a {column: index} map, then each data row of the inner TSV.

    Args:
        path (Path): A .tsv.zip archive holding one TSV file.

    Yields:
        dict | list[str]: The column map first, then raw rows.
    """
    with zipfile.ZipFile(path) as archive:
        inner = archive.namelist()[0]
        with archive.open(inner) as handle:
            text = io.TextIOWrapper(handle, encoding="utf-8", newline="")
            # The tables are tab-delimited with CSV-quoted fields, so
            # abstracts may carry embedded newlines inside the quotes
            reader = csv.reader(text, delimiter="\t")
            header = next(reader)
            yield {name: index for index, name in enumerate(header)}
            yield from reader


def y02_single_labels(path: Path) -> tuple[dict, dict]:
    """Map each patent to its single Y02 subclass.

    A patent tagged with more than one distinct Y02 subclass has no
    unambiguous ground truth; it is dropped and counted.

    Args:
        path (Path): The g_cpc_current archive.

    Returns:
        tuple[dict, dict]: patent_id -> subclass, and drop counts.
    """
    rows = stream_tsv(path)
    columns = next(rows)
    id_index = columns["patent_id"]
    subclass_index = columns["cpc_subclass"]
    subclasses = defaultdict(set)
    for row in rows:
        if row[subclass_index].startswith("Y02"):
            subclasses[row[id_index]].add(row[subclass_index])
    labels = {patent: subs.pop() for patent, subs in subclasses.items()
              if len(subs) == 1}
    stats = {
        "y02_patents": len(subclasses),
        "multi_subclass": len(subclasses) - len(labels),
    }
    return labels, stats


def grant_dates(path: Path, ids: set,
                start: str, end: str) -> tuple[dict, int]:
    """Grant dates for the given patents, window bounds inclusive.

    ISO date strings order lexicographically, so the window filter
    compares them directly.

    Args:
        path (Path): The g_patent archive.
        ids (set): Patents to keep.
        start (str): First grant date kept, YYYY-MM-DD.
        end (str): Last grant date kept, YYYY-MM-DD.

    Returns:
        tuple[dict, int]: patent_id -> date, and the outside count.
    """
    rows = stream_tsv(path)
    columns = next(rows)
    id_index = columns["patent_id"]
    date_index = columns["patent_date"]
    dates: dict = {}
    outside = 0
    for row in rows:
        if row[id_index] not in ids:
            continue
        if start <= row[date_index] <= end:
            dates[row[id_index]] = row[date_index]
        else:
            outside += 1
    return dates, outside


def abstracts(path: Path, ids: set) -> Iterator[tuple[str, str]]:
    """Yield (patent_id, abstract) for the given patents.

    Internal whitespace is collapsed to single spaces: the raw file
    carries newlines and runs of blanks inside abstracts.
    """
    rows = stream_tsv(path)
    columns = next(rows)
    id_index = columns["patent_id"]
    text_index = columns["patent_abstract"]
    for row in rows:
        if row[id_index] in ids:
            yield row[id_index], " ".join(row[text_index].split())
