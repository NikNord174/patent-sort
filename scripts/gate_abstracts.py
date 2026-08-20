"""Gate number 4: abstract availability and length for Y02 patents.

Streams g_patent_abstract.tsv.zip, keeps only Y02 patents, prints
coverage and word-length percentiles.
"""
import csv
import sys
from pathlib import Path

from gate_nl import stream_tsv, y02_first_listed

RAW = Path(__file__).resolve().parent.parent / 'data' / 'raw'


def main() -> None:
    csv.field_size_limit(10_000_000)
    labels = y02_first_listed()
    print(f'Y02 patents           {len(labels):,}')

    rows = stream_tsv(RAW / 'g_patent_abstract.tsv.zip')
    col = next(rows)
    print('abstract columns:', sorted(col), file=sys.stderr)
    id_i = col['patent_id']
    text_i = (col.get('patent_abstract') or col.get('abstract'))

    lengths = []
    for row in rows:
        if row[id_i] in labels:
            lengths.append(len(row[text_i].split()))

    lengths.sort()
    n = len(lengths)
    print(f'with abstract         {n:,} ({n / len(labels):.1%})')
    print('\nabstract words, percentiles')
    for p in (1, 5, 25, 50, 75, 95, 99):
        print(f'p{p:<3} {lengths[min(n - 1, n * p // 100)]:>6,}')


if __name__ == '__main__':
    main()
