"""Compare benchmark record files on their deterministic fields, or fingerprint one.

    python -m sim.compare_runs A.jsonl B.jsonl [--legacy-a] [--legacy-b]
    python -m sim.compare_runs --fingerprint A.jsonl [--legacy]

Every field of a mission record is a deterministic function of the seeds except the
wall-clock timings (`wall`, `dec_lat_med`, `rep_lat_med`, `rep_lat_p95`), which are
ignored here.  The fingerprint is the SHA-256 of the remaining fields of all records
in (kind, env_seed, planner) order (the world name replaces the kind for real-scan records),
followed by (sigma, rho_min) for sweep records and by the drift level for drift-study records.
Two runs of the same code, library versions and platform print the same fingerprint.

Records produced before the planner identifiers were renamed (commit 167938f) use the
structure names `astar` and `rrt`; the `--legacy` flags map them to `grid` and `tree`.
(`astar` always ran Dijkstra's algorithm and `rrt` an RRT*-style tree; see planners.py.)
"""
from __future__ import annotations

import hashlib
import json
import sys

TIMING = frozenset({"wall", "dec_lat_med", "rep_lat_med", "rep_lat_p95"})
LEGACY = {"astar": "grid", "rrt": "tree"}


def load(path, legacy=False):
    records = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if legacy:
                r["structure"] = LEGACY.get(r["structure"], r["structure"])
                r["planner"] = f'{r["structure"]}_{r["inflation"]}'
            records.append(r)
    return records


def key(r):
    mission = (r.get("world", r["kind"]), r["env_seed"], r["planner"])   # real-scan records name their world
    if "sigma" in r:
        mission = (*mission, r["sigma"], r["rho_min"])
    if "drift" in r:
        mission = (*mission, r["drift"])
    return mission


def deterministic(r):
    return {k: v for k, v in r.items() if k not in TIMING}


def fingerprint(records):
    h = hashlib.sha256()
    for r in sorted(records, key=key):
        h.update(json.dumps(deterministic(r), sort_keys=True).encode())
        h.update(b"\n")
    return h.hexdigest()


def compare(a, b):
    """Returns (keys only in a, keys only in b, [(key, differing fields)])."""
    A = {key(r): deterministic(r) for r in a}
    B = {key(r): deterministic(r) for r in b}
    diffs = []
    for k in sorted(set(A) & set(B)):
        bad = sorted(f for f in set(A[k]) | set(B[k]) if A[k].get(f) != B[k].get(f))
        if bad:
            diffs.append((k, bad))
    return sorted(set(A) - set(B)), sorted(set(B) - set(A)), diffs


def main(argv):
    flags = {x for x in argv if x.startswith("--")}
    paths = [x for x in argv if not x.startswith("--")]
    if "--fingerprint" in flags and len(paths) == 1:
        print(fingerprint(load(paths[0], "--legacy" in flags)))
        return 0
    if len(paths) == 2:
        a = load(paths[0], "--legacy-a" in flags)
        b = load(paths[1], "--legacy-b" in flags)
        only_a, only_b, diffs = compare(a, b)
        print(f"records: {len(a)} vs {len(b)}; common {len(a) - len(only_a)}; "
              f"only in first {len(only_a)}; only in second {len(only_b)}; "
              f"with differing deterministic fields {len(diffs)}")
        for k, bad in diffs[:10]:
            print("  differs:", k, bad)
        print("fingerprints:", fingerprint(a)[:16], fingerprint(b)[:16])
        return 0 if not (only_a or only_b or diffs) else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
