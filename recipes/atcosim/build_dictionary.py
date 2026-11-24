#!/usr/bin/env python3
"""Public aviation dictionary for ATCOSIM (no corpus text is used):
  OpenFlights airline names and radio callsigns, OurAirports airport names and municipalities (large, medium and
  small airports) and navigation-aid names, and the ICAO spelling alphabet.
Entries are normalised, split at "/ , ( ) -", and kept if they have 1-4 words, at least 3 letters and are not a
number. The paper used snapshots downloaded in November 2026 (85,526 entries); later snapshots may differ slightly.
"""
import argparse
import csv
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rsi_asr.dictionary import Dictionary  # noqa: E402
from rsi_asr.text.normalize import basic_norm  # noqa: E402

SOURCES = {
    "airlines.dat": "https://raw.githubusercontent.com/jpatokal/openflights/master/data/airlines.dat",
    "airports.csv": "https://davidmegginson.github.io/ourairports-data/airports.csv",
    "navaids.csv": "https://davidmegginson.github.io/ourairports-data/navaids.csv",
}
ICAO = ("alfa alpha bravo charlie delta echo foxtrot golf hotel india juliett juliet kilo lima mike november oscar "
        "papa quebec romeo sierra tango uniform victor whiskey whisky xray yankee zulu").split()


def entries(items):
    out = set()
    for x in items:
        for part in re.split(r"[/,()\-]| - ", x or ""):
            e = basic_norm(part)
            if 1 <= len(e.split()) <= 4 and len(e.replace(" ", "")) >= 3 and not e.isdigit():
                out.add(e)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw_dir", default="data/atcosim/dictionary_sources", help="downloaded source files")
    ap.add_argument("--out", default="data/atcosim/dictionary.txt")
    a = ap.parse_args()
    raw = Path(a.raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    for fn, url in SOURCES.items():
        if not (raw / fn).is_file():
            urllib.request.urlretrieve(url, raw / fn)
    airlines = list(csv.reader(open(raw / "airlines.dat", encoding="utf-8", errors="ignore")))
    airports = [r for r in csv.DictReader(open(raw / "airports.csv", encoding="utf-8"))
                if r["type"] in ("large_airport", "medium_airport", "small_airport")]
    src = {
        "airline_names": entries(r[1] for r in airlines if len(r) > 5 and r[1] != "\\N"),
        "airline_callsigns": entries(r[5] for r in airlines if len(r) > 5 and r[5] not in ("\\N", "")),
        "airports": entries([r["name"] for r in airports] + [r["municipality"] for r in airports]),
        "navaids": entries(r["name"] for r in csv.DictReader(open(raw / "navaids.csv", encoding="utf-8"))),
        "icao_alphabet": entries(ICAO),
    }
    d = Dictionary(sorted(set().union(*src.values())))
    d.save(a.out)
    print({k: len(v) for k, v in src.items()}, "total", len(d))


if __name__ == "__main__":
    main()
