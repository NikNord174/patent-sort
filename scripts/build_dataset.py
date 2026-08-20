"""Build the labelled dataset from the raw PatentsView zips.

Rules decided at the 2026-08-20 gate, from measured counts:
- label = the patent's single Y02 subclass; patents carrying more than
  one distinct Y02 subclass are dropped (14.6%) and the share reported
- window = grant date 2010-01-01..2024-12-31 (Y02 sparse before 2010;
  the Zenodo mirror of PatentsView's final release ends 2024-12-31)

Writes data/dataset.tsv (patent_id, grant_date, label, abstract) and
data/manifest.tsv (patent_id, label) — the manifest gets committed, the
dataset is rebuildable from it.
"""
import csv
import io
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / 'data'
RAW = DATA / 'raw'
WINDOW = ('2010-01-01', '2024-12-31')


def stream_tsv(zip_path: Path):
    with zipfile.ZipFile(zip_path) as archive:
        inner = archive.namelist()[0]
        with archive.open(inner) as handle:
            text = io.TextIOWrapper(handle, encoding='utf-8', newline='')
            reader = csv.reader(text, delimiter='\t')
            header = next(reader)
            yield {name: i for i, name in enumerate(header)}
            yield from reader


def single_label_ids() -> dict:
    """patent_id -> Y02 subclass, single-subclass patents only."""
    rows = stream_tsv(RAW / 'g_cpc_current.tsv.zip')
    col = next(rows)
    id_i, sub_i = col['patent_id'], col['cpc_subclass']
    subclasses = defaultdict(set)
    for row in rows:
        if row[sub_i].startswith('Y02'):
            subclasses[row[id_i]].add(row[sub_i])
    total = len(subclasses)
    labels = {pid: subs.pop() for pid, subs in subclasses.items()
              if len(subs) == 1}
    dropped = total - len(labels)
    print(f'Y02 patents           {total:,}')
    print(f'multi-subclass drop   {dropped:,} ({dropped / total:.1%})')
    return labels


def main() -> None:
    csv.field_size_limit(10_000_000)
    labels = single_label_ids()

    rows = stream_tsv(RAW / 'g_patent.tsv.zip')
    col = next(rows)
    id_i, date_i = col['patent_id'], col['patent_date']
    dates = {}
    outside = 0
    for row in rows:
        pid = row[id_i]
        if pid not in labels:
            continue
        if WINDOW[0] <= row[date_i] <= WINDOW[1]:
            dates[pid] = row[date_i]
        else:
            outside += 1
    print(f'outside window drop   {outside:,}')
    print(f'in window             {len(dates):,}')

    rows = stream_tsv(RAW / 'g_patent_abstract.tsv.zip')
    col = next(rows)
    id_i = col['patent_id']
    text_i = col.get('patent_abstract') or col.get('abstract')
    written = Counter()
    with open(DATA / 'dataset.tsv', 'w', newline='') as handle:
        writer = csv.writer(handle, delimiter='\t')
        writer.writerow(['patent_id', 'grant_date', 'label', 'abstract'])
        for row in rows:
            pid = row[id_i]
            if pid not in dates:
                continue
            abstract = ' '.join(row[text_i].split())
            writer.writerow([pid, dates[pid], labels[pid], abstract])
            written[labels[pid]] += 1

    with open(DATA / 'manifest.tsv', 'w', newline='') as handle:
        writer = csv.writer(handle, delimiter='\t')
        writer.writerow(['patent_id', 'label'])
        for pid in sorted(dates):
            writer.writerow([pid, labels[pid]])

    print(f'dataset rows          {sum(written.values()):,}')
    print('\nlabel  count')
    for label in sorted(written):
        print(f'{label}   {written[label]:>8,}')


if __name__ == '__main__':
    main()
