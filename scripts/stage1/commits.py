import glob, json, re
import pandas as pd
rows = []
for f in sorted(glob.glob("logs/rci/chains/x19-*.out")):
    txt = open(f, errors="replace").read()
    m = re.search(r"commit (\w+)", txt[:600])
    jid = re.search(r"-(\d+)\.out$", f).group(1)
    cur = None
    for line in txt.splitlines():
        mm = re.match(r"=== (\S+) (\S+) (\S+) seed (\d+) \((\S+)\)", line)
        if mm:
            cur = dict(job=jid, commit=m.group(1) if m else None, chain="__".join([mm[1], mm[2], mm[3], mm[5]]), seed=int(mm[4]), ran=None, status="no summary")
            rows.append(cur)
        elif cur is not None and line.startswith('{"chain_key"'):
            j = json.loads(line)
            cur["ran"], cur["status"] = len(j.get("ran_now", [])), j.get("status")
        elif cur is not None and "FAILED" in line:
            cur["status"] = "failed"
J = pd.DataFrame(rows)
J = J[J.chain.str.endswith(("__x19", "__x19-di365", "__x19-di1826"))]
print("job-chain entries:", len(J), "| jobs:", J.job.nunique(), "| status:", J.status.value_counts().to_dict())
print(J[J.status.isin(["no summary", "failed"])].to_string())
act = J[(J.ran.fillna(1) > 0)]
per = act.groupby(["chain", "seed"]).agg(commits=("commit", lambda x: "+".join(sorted(set(x)))), jobs=("job", "nunique"))
print("chains:", len(per)); print(per.commits.value_counts().to_string()); print("jobs per chain:", per.jobs.describe().round(1).to_dict())
per.reset_index().to_csv("results/stage1/chain_commits.csv", index=False)
act.to_csv("results/stage1/chain_jobs.csv", index=False)
