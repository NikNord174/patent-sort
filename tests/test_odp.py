import zipfile

from src.datatools.odp import (
    best_weeklies, maturity_cut, mcf_records, weekly_abstracts)

MCF_HEADER = (
    '<?xml version="1.0" ?>'
    '<uspat:CPCMasterClassificationFile '
    'xmlns:uspat="patent:uspto:doc:us:gov" '
    'xmlns:com="http://www.wipo.int/standards/XMLSchema/ST96/Common" '
    'xmlns:pat="http://www.wipo.int/standards/XMLSchema/ST96/Patent">')


def mcf_record(number: str, date: str, codes: list) -> str:
    classifications = "".join(
        "<pat:CPCClassification>"
        f"<pat:CPCSection>{code[0]}</pat:CPCSection>"
        f"<pat:Class>{code[1:3]}</pat:Class>"
        f"<pat:Subclass>{code[3]}</pat:Subclass>"
        "<pat:MainGroup>10</pat:MainGroup>"
        "</pat:CPCClassification>" for code in codes)
    return (
        "<uspat:CPCMasterClassificationRecord>"
        "<pat:PatentGrantIdentification>"
        f"<pat:PatentNumber>{number}</pat:PatentNumber>"
        f"<pat:GrantDate>{date}</pat:GrantDate>"
        "</pat:PatentGrantIdentification>"
        f"<pat:CPCClassificationBag><pat:MainCPC>{classifications}"
        "</pat:MainCPC></pat:CPCClassificationBag>"
        "</uspat:CPCMasterClassificationRecord>")


def test_mcf_records_extract_y02_and_skip_low_chunks(tmp_path) -> None:
    high = MCF_HEADER + "".join([
        mcf_record("11800001", "2025-03-04", ["Y02E"]),
        mcf_record("11800002", "2025-03-04", ["Y02E", "Y02T", "H01L"]),
        mcf_record("11800003", "2025-03-11", ["H01L"]),
    ]) + "</uspat:CPCMasterClassificationFile>"
    low = (MCF_HEADER + mcf_record("42", "1900-01-01", ["Y02E"])
           + "</uspat:CPCMasterClassificationFile>")
    path = tmp_path / "US_Grant_CPC_MCF_XML_test.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("US_Grant_CPC_MCF_11800000.xml", high)
        archive.writestr("US_Grant_CPC_MCF_00000001.xml", low)

    records = {number: (date, codes) for number, date, codes
               in mcf_records(path, start_number=11_750_000)}
    assert "42" not in records            # low chunk never opened
    assert records["11800001"] == ("2025-03-04", {"Y02E"})
    assert records["11800002"][1] == {"Y02E", "Y02T"}
    assert records["11800003"][1] == set()


def test_weekly_abstracts_filter_parse_and_collapse(tmp_path) -> None:
    wanted = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<us-patent-grant date-publ="20250107">'
        "<us-bibliographic-data-grant><publication-reference>"
        "<document-id><doc-number>11800001</doc-number></document-id>"
        "</publication-reference></us-bibliographic-data-grant>"
        "<abstract id=\"a\"><p>A  solar\ncell.</p></abstract>"
        "</us-patent-grant>\n")
    other = wanted.replace("11800001", "D1234567")
    path = tmp_path / "ipgb20250107_wk01.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("ipgb20250107.xml", wanted + other)

    rows = list(weekly_abstracts(path, {"11800001"}))
    assert rows == [("11800001", "A solar cell.")]


def test_best_weeklies_prefer_the_highest_revision(tmp_path) -> None:
    for name in ("ipgb20250107_wk01.zip", "ipgb20250107_wk01_r1.zip",
                 "ipgb20250114_wk02.zip", "unrelated.zip"):
        (tmp_path / name).touch()
    names = [path.name for path in best_weeklies(tmp_path)]
    assert names == ["ipgb20250107_wk01_r1.zip",
                     "ipgb20250114_wk02.zip"]


def test_maturity_cut_stops_before_the_collapse() -> None:
    monthly = {f"2025-{month:02d}": 2000 for month in range(1, 13)}
    monthly.update({"2026-01": 1900, "2026-02": 800,
                    "2026-03": 1500})
    # 2026-02 falls under half the 2025 median; later months are
    # ignored even when they bounce
    assert maturity_cut(monthly) == "2026-01"
