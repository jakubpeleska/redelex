"""Delete on RCI the weight files of a delete list written by weights_checks.py.

    python weights_prune.py <delete.csv> <checks.json> [--yes]

A file is removed only if every check in checks.json holds, the file still has the size on the
list, and the list gives the same sha256 for RCI and for potato. Without --yes nothing is removed.
Every removed file is appended to <delete.csv>.deleted.csv. Results, predictions and logs are never touched:
only files named model.pt under logs/rci/x19/out are accepted."""
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path("logs/rci/x19/out")


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--yes"]
    yes = "--yes" in sys.argv[1:]
    delete_csv, checks_json = Path(args[0]), Path(args[1])
    checks = json.loads(checks_json.read_text())["checks"]
    if not checks or not all(checks.values()):
        print("NOT ALL CHECKS HOLD, nothing deleted:", checks)
        return 1
    rows = list(csv.DictReader(delete_csv.open()))
    done_path = delete_csv.with_suffix(".deleted.csv")
    removed = skipped = gone = 0
    freed = 0
    with done_path.open("a", newline="") as fh:
        out = csv.writer(fh)
        for r in rows:
            path = ROOT / r["path"]
            if path.name != "model.pt" or ".." in r["path"]:
                raise SystemExit(f"not a weight file: {r['path']}")
            if not path.exists():
                gone += 1
                continue
            st = path.stat()
            if st.st_size != int(r["bytes"]) or not r["sha256_rci"] or r["sha256_rci"] != r["sha256_potato"]:
                skipped += 1
                print("skipped (size or sha256 does not match):", r["path"])
                continue
            if yes:
                path.unlink()
                out.writerow([r["path"], r["bytes"], r["sha256_rci"], time.strftime("%Y-%m-%d %H:%M:%S")])
            removed += 1
            freed += st.st_size if st.st_nlink == 1 else 0
    print(f"{'removed' if yes else 'would remove'}: {removed} files, about {freed / 1e9:.1f} GB | skipped: {skipped} | already gone: {gone}")
    return 0 if skipped == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
