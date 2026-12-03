"""Per-arm metrics and paired files for REPORT-r2.md (reads r2/runs; writes analysis/final.json and *.jsonl)."""
import collections, json, os, statistics, subprocess, sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
OUT = R / "analysis"
PAIRED = os.path.expanduser("~/.claude/skills/model-benchmark/scripts/paired_stats.py")


def items(p):
    d = {}
    if not p.exists():
        return d
    for l in p.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            o = d.get(r["id"])
            if not o or o.get("error") or not r.get("error"):
                d[r["id"]] = r
    return d


def calls(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def arm(name, files):
    rows, cs, walls = {}, [], []
    for key, f in files:
        p = R / "runs" / f
        for i, r in items(p).items():
            rows[f"{key}:{i}"] = r
        c = calls(p.with_suffix(".calls.jsonl"))
        fresh = [x for x in c if x.get("end_ts")]
        if fresh:
            # wall of this batch, excluding rows reused from an earlier identical run
            reused = {i for i, r in items(p).items() if r.get("reused_from")}
            live = [x for x in fresh if x["id"] not in reused]
            if live:
                walls.append((min(x["start_ts"] for x in live), max(x["end_ts"] for x in live), len(live)))
        cs += c
    n = len(rows); ok = sum(bool(r["correct"]) for r in rows.values())
    gen = sum(x.get("completion_tokens") or 0 for x in cs)
    lane = sum((x["end_ts"] - x["start_ts"]) for x in cs if x.get("end_ts"))
    fin = collections.Counter(x.get("finish_reason") for x in cs)
    stuck = sum(1 for x in cs if x.get("finish_reason") == "length" and x.get("reasoning_tokens") is not None
                and (x.get("completion_tokens") or 0) - (x.get("reasoning_tokens") or 0) <= 5)
    item_tok = [r.get("completion_tokens") or 0 for r in rows.values()]
    item_wall = [r["wall_s"] for r in rows.values()]
    # GPU-seconds: sum of item request-seconds / mean concurrency is not stable; use token-time at the arm's lane rate
    lane_rate = gen / lane if lane else None
    res = dict(n=n, correct=ok, acc=round(100 * ok / n, 1) if n else None, calls=len(cs),
               gen_tokens=gen, tokens_per_item=round(gen / n) if n else None,
               tokens_per_correct=round(gen / ok) if ok else None,
               median_item_tokens=statistics.median(item_tok) if item_tok else None,
               median_item_s=round(statistics.median(item_wall)) if item_wall else None,
               p90_item_s=round(sorted(item_wall)[int(.9 * len(item_wall)) - 1]) if item_wall else None,
               per_lane_tok_s=round(lane_rate, 1) if lane_rate else None,
               finish=dict(fin), length_share=round(fin.get("length", 0) / len(cs), 3) if cs else None,
               stuck_in_thinking=stuck)
    # wall/aggregate only from batches without reuse (a phase runs alone on the GPU)
    w = [b for b in walls]
    if w:
        span = sum(e - s for s, e, _ in w)
        live_gen = sum(x.get("completion_tokens") or 0 for x in cs
                       if not rows.get(f"{files[0][0]}:{x['id']}", {}).get("reused_from"))
        res.update(wall_min=round(span / 60, 1), aggregate_tok_s=round(live_gen / span, 1) if span else None)
        live_ok = sum(bool(r["correct"]) for k, r in rows.items() if not r.get("reused_from"))
        res.update(live_items=sum(1 for r in rows.values() if not r.get("reused_from")), live_correct=live_ok,
                   gpu_s_per_correct=round(span / live_ok, 1) if live_ok else None)
    with open(OUT / f"{name}.jsonl", "w") as f:
        for k, r in rows.items():
            f.write(json.dumps({"id": k, "cluster": k.split(":", 1)[1], "correct": int(bool(r["correct"]))}) + "\n")
    return res


ARMS = {
    "lcbh-A": [("s1", "H/w0/lcbh-long-s1.jsonl")],
    "lcbh-B": [("s1", "H/wL0.5/lcbh-long-s1.jsonl")],
    "lcbh-C": [("s1", "H/w0/lcbh-codeforge-s1.jsonl")],
    "lcbh-D": [("s1", "H/wL0.5/lcbh-codeforge-s1.jsonl")],
    "aime-A": [("s1", "R1/w0/aime26-long-s1.jsonl"), ("s2", "F/w0/aime26-long-s2.jsonl"), ("s3", "F/w0/aime26-long-s3.jsonl")],
    "aime-C": [("s1", "R2/w0/aime26-cortheon_default-s1.jsonl"), ("s2", "F/w0/aime26-cortheon_default-s2.jsonl"),
               ("s3", "F/w0/aime26-cortheon_default-s3.jsonl")],
    "aime-B1": [("s1", "F/wL0.5/aime26-long-s1.jsonl")],
    "aime-D1": [("s1", "F/wL0.5/aime26-cortheon_default-s1.jsonl")],
    "aime-A1": [("s1", "R1/w0/aime26-long-s1.jsonl")],
    "aime-C1": [("s1", "R2/w0/aime26-cortheon_default-s1.jsonl")],
    "hmmt-A": [("s1", "R1/w0/hmmt_feb26-long-s1.jsonl")],
    "hmmt-C": [("s1", "R2/w0/hmmt_feb26-cortheon_default-s1.jsonl")],
    "lcbmix-A": [("s1", "R3/w0/lcb-long-s1.jsonl")],
    "lcbmix-C": [("s1", "R4/w0/lcb-codeforge-s1.jsonl")],
}
res = {k: arm(k, v) for k, v in ARMS.items()}
PAIRS = [("lcbh-A", "lcbh-B"), ("lcbh-A", "lcbh-C"), ("lcbh-A", "lcbh-D"), ("lcbh-C", "lcbh-D"), ("lcbh-B", "lcbh-D"),
         ("aime-A", "aime-C"), ("aime-A1", "aime-B1"), ("aime-C1", "aime-D1"), ("hmmt-A", "hmmt-C"), ("lcbmix-A", "lcbmix-C")]
paired = {}
for a, b in PAIRS:
    out = subprocess.run([sys.executable, PAIRED, "compare", str(OUT / f"{a}.jsonl"), str(OUT / f"{b}.jsonl"),
                          "--score-key", "correct", "--cluster-key", "cluster", "--name-a", a, "--name-b", b],
                         capture_output=True, text=True).stdout
    paired[f"{a} vs {b}"] = out.strip()
json.dump(dict(arms=res, paired=paired), open(OUT / "final.json", "w"), indent=1)
for k, v in res.items():
    print(k, {x: v.get(x) for x in ("correct", "n", "acc", "tokens_per_item", "tokens_per_correct", "median_item_s",
                                     "per_lane_tok_s", "aggregate_tok_s", "wall_min", "gpu_s_per_correct",
                                     "length_share", "stuck_in_thinking", "live_items")})
for k, v in paired.items():
    print("###", k); print("\n".join(v.splitlines()[:6]))
