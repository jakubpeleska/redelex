"""Seeds 0-2 of stages 1-2: sha256 of the files under out/ that are new or changed since the list
<list> was written. Run inside out/. Prints the paths to <list>.todo, then merges their sha256 into <list>.
    python hash_new.py <list> list      write <list>.todo (new or changed files)
    python hash_new.py <list> merge     hash the files named in <list>.todo and merge them into <list>"""
import hashlib, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

lst = Path(sys.argv[1]); todo = Path(str(lst) + ".todo")
have = {}
for line in lst.read_text().splitlines():
    s, n = line.split(None, 1); have[n.strip().removeprefix("./")] = s
if sys.argv[2] == "list":
    stamp = lst.stat().st_mtime
    files = [p for p in Path(".").glob("*__x19*/seed[012]/**/*") if p.is_file()] + list(Path(".").glob("*__x19*/rows.parquet"))
    new = sorted(str(p) for p in files if str(p) not in have or p.stat().st_mtime > stamp)
    todo.write_text("".join(n + "\n" for n in new))
    print(len(files), "files now;", len(new), "new or changed;", sum(n not in have for n in new), "not in the list before")
else:
    names = todo.read_text().split("\n")[:-1]
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 8))) as ex:
        shas = list(ex.map(sha, names, chunksize=4))
    changed = [n for n, s in zip(names, shas) if n in have and have[n] != s]
    have.update(zip(names, shas))
    lst.write_text("".join(f"{s}  ./{n}\n" for n, s in sorted(have.items())))
    print(len(names), "hashed;", len(changed), "changed content:", changed[:10], "| list now", len(have))
