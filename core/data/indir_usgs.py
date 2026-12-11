# -*- coding: utf-8 -*-
"""Download USGS NWIS daily mean discharge (cfs) as RDB files."""

from __future__ import annotations

from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent

STATIONS = [
    ("06191500", "Yellowstone River at Corwin Springs, MT"),
    ("13317000", "Salmon River at White Bird, ID"),
    ("06934500", "Missouri River at Hermann, MO"),
    ("02177000", "Chattooga River near Clayton, GA"),
]

URL = (
    "https://waterservices.usgs.gov/nwis/dv/"
    "?format=rdb&sites={site}&startDT=1900-01-01&parameterCd=00060&statCd=00003"
)


def download(site: str, name: str) -> Path:
    dest = HERE / f"usgs_{site}_daily.rdb"
    req = Request(
        URL.format(site=site),
        headers={"User-Agent": "VoldKalman-streamflow-study/1.0 (research)"},
    )
    print(f"indirme {site}  {name}")
    with urlopen(req, timeout=180) as r:
        data = r.read()
    dest.write_bytes(data)
    n_rows = sum(1 for line in data.decode("utf-8", errors="replace").splitlines() if line.startswith("USGS"))
    print(f"  -> {dest.name}  {len(data)/1024:.0f} KB  {n_rows} gun")
    return dest


if __name__ == "__main__":
    for site, name in STATIONS:
        download(site, name)
    print("bitti")
