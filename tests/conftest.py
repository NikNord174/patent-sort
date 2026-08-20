"""Shared test helper: write tiny zipped TSV tables."""
import csv
import io
import zipfile
from pathlib import Path


def write_table(directory: Path, name: str, header: list[str],
                rows: list[list[str]]) -> Path:
    """Write rows as name.tsv inside name.tsv.zip under directory.

    Fields are CSV-quoted like the real PatentsView files, so an
    abstract may carry an embedded newline.
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter="\t", quoting=csv.QUOTE_ALL)
    writer.writerow(header)
    writer.writerows(rows)
    path = directory / f"{name}.tsv.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{name}.tsv", buffer.getvalue())
    return path
