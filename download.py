"""Download the public NHANES 2011-2014 files and the linked mortality files this project uses."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

RAW = Path(__file__).parent / "data" / "raw"
CYCLES = {"G": 2011, "H": 2013}
TABLES = ["DEMO", "BMX", "BPX", "PAXDAY", "PAXHR", "SMQ", "DIQ", "MCQ", "BPQ", "PFQ", "HUQ", "GHB", "TCHOL", "HDL"]
XPT = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{table}_{letter}.xpt"
MORT = ("https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/"
        "NHANES_{y0}_{y1}_MORT_2019_PUBLIC.dat")


def urls():
    for letter, year in CYCLES.items():
        for table in TABLES:
            yield f"{table}_{letter}.xpt", XPT.format(year=year, table=table, letter=letter)
        yield f"MORT_{letter}.dat", MORT.format(y0=year, y1=year + 1)


def fetch(item):
    name, url = item
    dest = RAW / name
    if dest.exists():
        return f"have {name}"
    with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=600) as r:
        body = r.read()
    if body[:15].lower().lstrip().startswith(b"<!doctype"):
        raise RuntimeError(f"{url} returned a web page, not data")
    dest.write_bytes(body)
    return f"got  {name} {len(body) / 1e6:.1f} MB"


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(fetch, urls()):
            print(line, flush=True)
