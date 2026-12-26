"""Raw NHANES files -> data/processed/{people,profiles}.csv"""
import json
from pathlib import Path

from movemort.cohort import build

ROOT = Path(__file__).parent
if __name__ == "__main__":
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    people, profiles, flow = build(ROOT / "data" / "raw")
    people.to_csv(out / "people.csv")
    profiles.to_csv(out / "profiles.csv")
    (ROOT / "results" / "flow.json").write_text(json.dumps(flow, indent=2))
    print(json.dumps(flow, indent=2))
