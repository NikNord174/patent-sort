"""Fetch the five PatentsView tables from the Zenodo mirror.

Resumes partial downloads, skips files already complete, so the 2.7 GB
pull survives an interrupted connection and reruns cost nothing.
"""
import sys

import requests

from src.datatools.config import RAW_DIR, load_config

CHUNK = 1 << 20
TIMEOUT = 60


def remote_size(session: requests.Session, url: str) -> int:
    response = session.head(url, timeout=TIMEOUT, allow_redirects=True)
    response.raise_for_status()
    return int(response.headers["Content-Length"])


def fetch(session: requests.Session, url: str, name: str) -> None:
    target = RAW_DIR / name
    expected = remote_size(session, url)
    done = target.stat().st_size if target.exists() else 0
    if done == expected:
        print(f"{name}  complete")
        return
    if done > expected:
        raise ValueError(f"{name} is larger than the remote file; "
                         "delete it and rerun")
    headers = {"Range": f"bytes={done}-"} if done else {}
    with session.get(url, headers=headers, stream=True,
                     timeout=TIMEOUT) as response:
        response.raise_for_status()
        mode = "ab" if done else "wb"
        with target.open(mode) as handle:
            for chunk in response.iter_content(CHUNK):
                handle.write(chunk)
    print(f"{name}  {target.stat().st_size / 1e9:.2f} GB")


def main() -> None:
    source = load_config()["source"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    base = f"{source['base_url']}/{source['zenodo_record']}/files"
    with requests.Session() as session:
        for name in source["files"]:
            fetch(session, f"{base}/{name}/content", name)


if __name__ == "__main__":
    sys.exit(main())
