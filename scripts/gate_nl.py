"""Gate number 3: the Dutch slice. NL-assignee counts within Y02.

Recomputes the Y02 patent set from g_cpc_current (self-contained), maps
assignees to countries via g_location_disambiguated, prints NL counts per
Y02 subclass and the top Dutch organizations.
"""
import csv
import io
import sys
import zipfile
from collections import Counter
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / 'data' / 'raw'


def stream_tsv(zip_path: Path):
    with zipfile.ZipFile(zip_path) as archive:
        inner = archive.namelist()[0]
        with archive.open(inner) as handle:
            text = io.TextIOWrapper(handle, encoding='utf-8', newline='')
            reader = csv.reader(text, delimiter='\t')
            header = next(reader)
            yield {name: i for i, name in enumerate(header)}
            yield from reader


def y02_first_listed() -> dict:
    rows = stream_tsv(RAW / 'g_cpc_current.tsv.zip')
    col = next(rows)
    id_i, sub_i = col['patent_id'], col['cpc_subclass']
    seq_i = col['cpc_sequence']
    best = {}
    for row in rows:
        sub = row[sub_i]
        if not sub.startswith('Y02'):
            continue
        pid, seq = row[id_i], int(row[seq_i])
        if pid not in best or seq < best[pid][0]:
            best[pid] = (seq, sub)
    return {pid: sub for pid, (_, sub) in best.items()}


def main() -> None:
    csv.field_size_limit(10_000_000)

    rows = stream_tsv(RAW / 'g_location_disambiguated.tsv.zip')
    col = next(rows)
    print('location columns:', sorted(col), file=sys.stderr)
    country_i = col.get('disambig_country') or col.get('country')
    loc_i = col.get('location_id')
    country = {row[loc_i]: row[country_i] for row in rows}

    labels = y02_first_listed()
    print(f'Y02 patents           {len(labels):,}')

    rows = stream_tsv(RAW / 'g_assignee_disambiguated.tsv.zip')
    col = next(rows)
    print('assignee columns:', sorted(col), file=sys.stderr)
    id_i = col['patent_id']
    org_i = (col.get('disambig_assignee_organization')
             or col.get('assignee_organization'))
    loc_i = col.get('location_id')

    nl_by_sub = Counter()
    nl_orgs = Counter()
    seen = set()
    for row in rows:
        pid = row[id_i]
        if pid not in labels or pid in seen:
            continue
        if country.get(row[loc_i]) != 'NL':
            continue
        seen.add(pid)
        nl_by_sub[labels[pid]] += 1
        nl_orgs[row[org_i] or '(individual)'] += 1

    print(f'NL-assignee Y02       {len(seen):,}')
    print('\nsubclass  NL patents')
    for sub in sorted(nl_by_sub):
        print(f'{sub}      {nl_by_sub[sub]:>7,}')
    print('\ntop NL organizations')
    for org, count in nl_orgs.most_common(15):
        print(f'{count:>6,}  {org}')


if __name__ == '__main__':
    main()
