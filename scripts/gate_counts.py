"""Gate numbers 1 and 2: Y02 subclass counts and the multi-label share.

Streams g_cpc_current.tsv.zip and g_patent.tsv.zip without extracting.
Prints per-subclass counts, per-year counts, and how many Y02 patents
carry more than one distinct Y02 subclass (decides the labeling rule).
"""
import csv
import io
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / 'data' / 'raw'


def stream_tsv(zip_path: Path):
    with zipfile.ZipFile(zip_path) as archive:
        inner = archive.namelist()[0]
        with archive.open(inner) as handle:
            text = io.TextIOWrapper(handle, encoding='utf-8', newline='')
            reader = csv.reader(text, delimiter='\t')
            header = next(reader)
            yield header
            yield from reader


def main() -> None:
    csv.field_size_limit(10_000_000)

    rows = stream_tsv(RAW / 'g_cpc_current.tsv.zip')
    header = next(rows)
    col = {name: i for i, name in enumerate(header)}
    print('g_cpc_current columns:', header, file=sys.stderr)
    id_i = col.get('patent_id')
    sub_i = col.get('cpc_subclass')
    seq_i = col.get('cpc_sequence')
    if None in (id_i, sub_i, seq_i):
        sys.exit('unexpected g_cpc_current header, adjust column names')

    subclasses = defaultdict(set)      # patent_id -> {Y02 subclasses}
    first_listed = {}                  # patent_id -> (seq, subclass)
    total_rows = 0
    for row in rows:
        total_rows += 1
        sub = row[sub_i]
        if not sub.startswith('Y02'):
            continue
        pid = row[id_i]
        subclasses[pid].add(sub)
        seq = int(row[seq_i])
        best = first_listed.get(pid)
        if best is None or seq < best[0]:
            first_listed[pid] = (seq, sub)

    print(f'CPC rows scanned      {total_rows:,}')
    print(f'patents with any Y02  {len(subclasses):,}')
    multi = sum(1 for subs in subclasses.values() if len(subs) > 1)
    share = multi / len(subclasses)
    print(f'multi-subclass share  {multi:,} ({share:.1%})')

    by_first = Counter(sub for _, sub in first_listed.values())
    by_any = Counter(
        sub for subs in subclasses.values() for sub in subs)
    print('\nsubclass  first-listed  any-listed')
    for sub in sorted(by_any):
        print(f'{sub}      {by_first.get(sub, 0):>9,}  {by_any[sub]:>9,}')

    rows = stream_tsv(RAW / 'g_patent.tsv.zip')
    header = next(rows)
    col = {name: i for i, name in enumerate(header)}
    print('\ng_patent columns:', header, file=sys.stderr)
    id_i, date_i = col.get('patent_id'), col.get('patent_date')
    if None in (id_i, date_i):
        sys.exit('unexpected g_patent header, adjust column names')

    by_year = Counter()
    for row in rows:
        if row[id_i] in subclasses:
            by_year[row[date_i][:4]] += 1
    print('\nyear  Y02 patents granted')
    for year in sorted(by_year):
        print(f'{year}  {by_year[year]:>9,}')


if __name__ == '__main__':
    main()
