"""Run the notebooks for Parts A to H in order.

    python run_all.py            # reuse finished rows in results/cv_results.csv
    python run_all.py --fresh    # recompute all cross-validation runs as well
    python run_all.py C E        # only some parts

The test set is never re-scored here: Part H reads results/final_metrics.json.
"""
import subprocess
import sys
import time
from pathlib import Path

from src.evaluate import CV_FILE, VOLUNTEER_FILE

args = sys.argv[1:]
if "--fresh" in args:
    args.remove("--fresh")
    for f in (CV_FILE, VOLUNTEER_FILE):
        f.unlink(missing_ok=True)
for nb in sorted(Path("notebooks").glob("*.ipynb")):
    if args and nb.name[0] not in args:
        continue
    start = time.time()
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                    "--inplace", "--log-level=ERROR",
                    "--ExecutePreprocessor.timeout=3600", str(nb)], check=True)
    print(f"{nb.name}: {time.time() - start:.0f} s", flush=True)
