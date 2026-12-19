"""Stage 3 check: the protocol hash of every seed-3/4 chain must equal the hash of the same chain
in stage 1 or 2 (seeds 0-2). CPU only; reads the update records, writes nothing."""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("logs/rci/x19/out")
HASH = re.compile(r'"protocol_hash":\s*"([^"]+)"')


def hashes(seed_dir: Path):
    out = set()
    for ep in seed_dir.glob("ep*/episode.json"):
        m = HASH.search(ep.read_text())
        out.add(m.group(1) if m else None)
    return seed_dir, out


seed_dirs = sorted(ROOT.glob("*/seed*"))
with ThreadPoolExecutor(16) as ex:
    H = dict(ex.map(hashes, seed_dirs))
bad = ok = 0
for chain in sorted({d.parent for d in seed_dirs}):
    old = set().union(*[H[d] for d in H if d.parent == chain and d.name in ("seed0", "seed1", "seed2")] or [set()])
    for s in ("seed3", "seed4"):
        new = H.get(chain / s)
        if not new:
            continue
        if len(old) == 1 and new == old:
            ok += 1
        else:
            bad += 1
            print("MISMATCH", chain.name, s, "stage 1/2:", sorted(map(str, old)), "stage 3:", sorted(map(str, new)))
print(f"stage-3 chains checked: {ok + bad} | equal to their counterpart: {ok} | different: {bad}")
