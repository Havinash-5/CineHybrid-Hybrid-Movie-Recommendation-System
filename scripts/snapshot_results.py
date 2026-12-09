"""Copy JSON/CSV/Markdown/PNG results, overwriting matches in the destination.

Exclude exact interaction CSVs and the model binary. CLI demo captures are not
created here; regenerate them separately after refreshing a published baseline.
"""
import argparse
from pathlib import Path
import shutil

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", type=Path, default=Path("artifacts/default"))
parser.add_argument("--destination", type=Path, default=Path("reports/baseline"))
args = parser.parse_args()
args.destination.mkdir(parents=True, exist_ok=True)
for path in sorted(args.run.iterdir()):
    if path.suffix in {".json", ".md", ".png", ".csv"} and not path.name.endswith("_interactions.csv"):
        shutil.copy2(path, args.destination / path.name)
print(f"Copied measured results to {args.destination}")
