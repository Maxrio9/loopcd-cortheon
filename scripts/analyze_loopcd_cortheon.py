#!/usr/bin/env python3
"""Paired-statistics aggregator for LoopCD-Logits + Patch 0050 + Gated Cortheon."""

from __future__ import annotations

import json
import math
import os
import random
import statistics as st
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
OUT_MD = REPO_ROOT / "docs" / "REPORT.md"

D2_SUITES = [
    "lcb_hard",
    "aime26",
    "hmmt_feb26",
    "supergpqa",
    "ifbench",
    "macaq_extract",
    "macaq_tools",
    "open_ended",
]
D3_SUITES = ["lcb_hard", "aime26", "hmmt_feb26", "open_ended"]
D3_EXPECTED = {"lcb_hard": 60, "aime26": 30, "hmmt_feb26": 30, "open_ended": 10}
HARNESSES = ["pi_schema", "hermes_schema", "notools_repl"]


def load_validated_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load JSONL rows and verify zero error rows and zero duplicate item keys."""
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    is_agent = path.stem.endswith("__agent_harnesses")
    seen: set[str] = set()
    for row in rows:
        err = row.get("error")
        assert not err, f"Error row present in {path.name}: {err!r}"
        key = f"{row.get('harness')}:{row.get('task_id')}" if is_agent else str(row.get("id"))
        assert key not in seen, f"Duplicate item key {key!r} in {path.name}"
        seen.add(key)
    return rows


def load_phase_dir(directory: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Load all `{arm}__{suite}.jsonl` files inside a results subdirectory."""
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    if not directory.exists():
        return out
    for p in sorted(directory.glob("*.jsonl")):
        if "__" not in p.stem:
            continue
        arm, suite = p.stem.split("__", 1)
        out[(arm, suite)] = load_validated_jsonl(p)
    return out


def row_key(row: dict[str, Any], suite: str) -> str:
    if suite == "agent_harnesses":
        return f"{row['harness']}:{row['task_id']}"
    return f"{suite}:{row['id']}"


def row_calls(row: dict[str, Any]) -> float:
    if "tool_calls_total" in row:
        return float(row["tool_calls_total"] or 0)
    if "calls" in row:
        return float(row["calls"] or 0)
    return float(row.get("n_calls") or 0)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))


def bootstrap_diff_ci(diffs: list[float], n_boot: int = 4000) -> tuple[float, float]:
    if not diffs:
        return (0.0, 0.0)
    rng = random.Random(0)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return (means[int(0.025 * n_boot)], means[int(0.975 * n_boot)])


def geom_mean_ratio(pairs: list[tuple[float, float]]) -> float | None:
    logs = [math.log(num / den) for num, den in pairs if num > 0 and den > 0]
    return math.exp(sum(logs) / len(logs)) if logs else None


def pair_records(
    base_items: list[tuple[str, list[dict[str, Any]]]],
    arm_items: list[tuple[str, list[dict[str, Any]]]],
) -> dict[str, Any]:
    """Compute exact paired McNemar, bootstrap 95% CI, and jointly-solved ratios."""
    base_map = {row_key(r, s): r for s, rows in base_items for r in rows}
    arm_map = {row_key(r, s): r for s, rows in arm_items for r in rows}
    common = sorted(set(base_map) & set(arm_map))
    if not common:
        return {"n": 0}

    diffs: list[float] = []
    b = c = both_pass = base_pass = arm_pass = 0
    wall_pairs: list[tuple[float, float]] = []
    tok_pairs: list[tuple[float, float]] = []
    call_pairs: list[tuple[float, float]] = []

    for k in common:
        rb, ra = base_map[k], arm_map[k]
        pb, pa = bool(rb.get("passed")), bool(ra.get("passed"))
        base_pass += int(pb)
        arm_pass += int(pa)
        diffs.append(float(pa) - float(pb))
        if pa and not pb:
            b += 1
        elif pb and not pa:
            c += 1
        if pa and pb:
            both_pass += 1
            wb, wa = float(rb.get("wall_s") or 0.0), float(ra.get("wall_s") or 0.0)
            tb, ta = float(rb.get("completion_tokens") or 0.0), float(ra.get("completion_tokens") or 0.0)
            cb, ca = row_calls(rb), row_calls(ra)
            if wa > 0 and wb > 0:
                wall_pairs.append((wa, wb))
            if ta > 0 and tb > 0:
                tok_pairs.append((ta, tb))
            if ca > 0 and cb > 0:
                call_pairs.append((ca, cb))

    n = len(common)
    ci_lo, ci_hi = bootstrap_diff_ci(diffs)
    return {
        "n": n,
        "base_pass": base_pass,
        "arm_pass": arm_pass,
        "delta_pp": round(100.0 * (arm_pass - base_pass) / n, 1),
        "ci95_pp": [round(100.0 * ci_lo, 1), round(100.0 * ci_hi, 1)],
        "b_gain": b,
        "c_loss": c,
        "mcnemar_p": round(mcnemar_exact(b, c), 4),
        "both_pass": both_pass,
        "gm_wall_ratio": round(geom_mean_ratio(wall_pairs), 3) if wall_pairs else None,
        "gm_tok_ratio": round(geom_mean_ratio(tok_pairs), 3) if tok_pairs else None,
        "gm_call_ratio": round(geom_mean_ratio(call_pairs), 3) if call_pairs else None,
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0, "ok": 0, "pct": 0.0, "med_wall": 0.0, "med_tok": 0, "fail_calls": 0, "stray_srv": 0, "loop_trig": 0}
    walls = [float(r["wall_s"]) for r in rows if r.get("wall_s") is not None]
    toks = [int(r.get("completion_tokens") or 0) for r in rows]
    ok = sum(1 for r in rows if r.get("passed"))
    return {
        "n": n,
        "ok": ok,
        "pct": 100.0 * ok / n,
        "med_wall": st.median(walls) if walls else 0.0,
        "med_tok": st.median(toks) if toks else 0,
        "fail_calls": sum(int(r.get("failed_tool_calls") or 0) for r in rows),
        "stray_srv": sum(int(r.get("server_stray_rescued") or r.get("rescued_stray_calls") or 0) for r in rows),
        "loop_trig": sum(int(r.get("loop_triggers") or 0) for r in rows),
    }


def fmt_ratio(r: float | None) -> str:
    return f"{r:.3f}x" if r is not None else "—"


def render_pair_header() -> list[str]:
    return [
        "| Comparison | N | Base | Candidate | Delta (95% CI) | +/− | McNemar p | Wall ratio (both) | Tok ratio | Call ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]


def fmt_pair_row(label: str, st_dict: dict[str, Any]) -> str:
    if not st_dict.get("n"):
        return f"| {label} | 0 | — | — | — | — | — | — | — | — |"
    n = st_dict["n"]
    bp, ap = st_dict["base_pass"], st_dict["arm_pass"]
    ci = st_dict["ci95_pp"]
    return (
        f"| {label} | {n} | {bp}/{n} ({100*bp/n:.1f}%) | {ap}/{n} ({100*ap/n:.1f}%) | "
        f"{st_dict['delta_pp']:+.1f} pp [{ci[0]:+.1f}, {ci[1]:+.1f}] | "
        f"{st_dict['b_gain']}/{st_dict['c_loss']} | {st_dict['mcnemar_p']:.4f} | "
        f"{fmt_ratio(st_dict['gm_wall_ratio'])} ({st_dict['both_pass']}) | "
        f"{fmt_ratio(st_dict['gm_tok_ratio'])} | {fmt_ratio(st_dict['gm_call_ratio'])} |"
    )


def render_report() -> tuple[str, dict[str, Any]]:
    d1 = load_phase_dir(RESULTS_DIR / "desktop_d1_agents")
    d2 = load_phase_dir(RESULTS_DIR / "desktop_d2_cortheon_4way")
    d2_16k = load_phase_dir(RESULTS_DIR / "desktop_d2_open_ended_16k")
    d3 = load_phase_dir(RESULTS_DIR / "desktop_d3_cortheon_hc")
    d4 = load_phase_dir(RESULTS_DIR / "desktop_d4_v26_ab")
    s3_dir = RESULTS_DIR / "spark_stage3_gates_probes"

    lines: list[str] = ["# LoopCD-Logits + Patch 0050 + Gated Cortheon Benchmark Report\n"]
    summary: dict[str, Any] = {}

    # 1. Stage-3 Gates & Scaling Probes
    lines.append("## 1. Spark Stage-3 Patch 0050 Stray-Call Gates & Scaling Probes\n")
    for name in ("stray_gate_spark1.json", "stray_gate_spark2.json"):
        p = s3_dir / name
        if p.exists():
            sg = json.loads(p.read_text())
            abs_all = sg.get("ab_comparisons") or []
            ab_ident = sum(1 for x in abs_all if x.get("token_sha_identical"))
            ab_run = sum(1 for x in abs_all if x.get("on_runnable") and not x.get("off_runnable"))
            lines.append(
                f"- `{name}` (`{sg.get('model_dir')}`): probes=`{sg.get('probes_total')}`, "
                f"stray_hits=`{sg.get('stray_hits')}`, runnable_on=`{sg.get('runnable_on_count')}`, "
                f"ab_token_sha_identical=`{ab_ident}/{len(abs_all)}`, rescued_only_when_on=`{ab_run}/{len(abs_all)}`"
            )
    for name in ("probe_spark1.json", "probe_spark2.json"):
        p = s3_dir / name
        if p.exists():
            pr = json.loads(p.read_text())
            lines.append(f"\n**`{name}` throughput & DFlash2 acceptance (`C=1..16`):**\n")
            lines.append("| Arm | C=1 tok/s | C=4 tok/s | C=8 tok/s | C=16 tok/s | DFlash2 C=1 accept |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for arm_k, arm_v in pr.items():
                w = arm_v.get("waves", {})
                acc = w.get("1", {}).get("dflash2_accept_rate")
                acc_s = f"{acc:.4f}" if isinstance(acc, (int, float)) else "—"
                lines.append(
                    f"| `{arm_k}` | {w.get('1',{}).get('agg_tok_s','—')} | "
                    f"{w.get('4',{}).get('agg_tok_s','—')} | {w.get('8',{}).get('agg_tok_s','—')} | "
                    f"{w.get('16',{}).get('agg_tok_s','—')} | {acc_s} |"
                )
    lines.append("")

    # 2. Desktop D1 Agents
    lines.append("## 2. Desktop D1: EXL3 4.0bpw Agent Harnesses (`exl3_l05` vs `exl3_noloop`)\n")
    lines.append("| Arm | Slice | Pass | Med wall | Med tok | Fail calls | Stray srv | Loop trig |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for arm in ("exl3_noloop", "exl3_l05"):
        rows = d1.get((arm, "agent_harnesses"), [])
        s_all = summarize_rows(rows)
        lines.append(
            f"| `{arm}` | overall | {s_all['ok']}/{s_all['n']} ({s_all['pct']:.1f}%) | "
            f"{s_all['med_wall']:.2f}s | {s_all['med_tok']:.0f} | {s_all['fail_calls']} | {s_all['stray_srv']} | {s_all['loop_trig']} |"
        )
        for h in HARNESSES:
            sh = summarize_rows([r for r in rows if r["harness"] == h])
            lines.append(
                f"| `{arm}` | `{h}` | {sh['ok']}/{sh['n']} ({sh['pct']:.1f}%) | "
                f"{sh['med_wall']:.2f}s | {sh['med_tok']:.0f} | {sh['fail_calls']} | {sh['stray_srv']} | {sh['loop_trig']} |"
            )
    lines.append("")
    lines.extend(render_pair_header())
    d1_ov = pair_records(
        [("agent_harnesses", d1.get(("exl3_noloop", "agent_harnesses"), []))],
        [("agent_harnesses", d1.get(("exl3_l05", "agent_harnesses"), []))],
    )
    lines.append(fmt_pair_row("`exl3_l05` vs `exl3_noloop` (overall)", d1_ov))
    summary["D1:exl3_l05_vs_exl3_noloop"] = d1_ov
    for h in HARNESSES:
        lines.append(
            fmt_pair_row(
                f"`exl3_l05` vs `exl3_noloop` (`{h}`)",
                pair_records(
                    [("agent_harnesses", [r for r in d1.get(("exl3_noloop", "agent_harnesses"), []) if r["harness"] == h])],
                    [("agent_harnesses", [r for r in d1.get(("exl3_l05", "agent_harnesses"), []) if r["harness"] == h])],
                ),
            )
        )
    lines.append("")

    # 3. Desktop D2 + d2_oe16k
    lines.append("## 3. Desktop D2: 4-Way Cortheon + LoopCD Matrix & `open_ended` 16k Control\n")
    d2_arms = ["plain_base", "plain_loopcd", "cortheon_gated_base", "cortheon_gated_loopcd"]
    lines.append("| Arm | " + " | ".join(f"`{s}`" for s in D2_SUITES) + " | Aggregate (n=336) |")
    lines.append("|---|" + "|".join(["---:"] * (len(D2_SUITES) + 1)) + "|")
    for arm in d2_arms:
        cells = []
        tot_ok = tot_n = 0
        for s in D2_SUITES:
            rs = d2.get((arm, s), [])
            ok = sum(1 for r in rs if r.get("passed"))
            tot_ok += ok
            tot_n += len(rs)
            mw = st.median(r["wall_s"] for r in rs if r.get("wall_s") is not None) if rs else 0.0
            cells.append(f"{ok}/{len(rs)} ({mw:.1f}s)")
        lines.append(f"| `{arm}` | " + " | ".join(cells) + f" | {tot_ok}/{tot_n} ({100*tot_ok/tot_n:.1f}%) |")
    lines.append("")

    lines.extend(render_pair_header())
    for label, b_arm, c_arm in [
        ("`plain_loopcd` vs `plain_base` (all 8 suites)", "plain_base", "plain_loopcd"),
        ("`cortheon_gated_base` vs `plain_base` (all 8 suites)", "plain_base", "cortheon_gated_base"),
        ("`cortheon_gated_loopcd` vs `plain_base` (all 8 suites)", "plain_base", "cortheon_gated_loopcd"),
        ("`cortheon_gated_loopcd` vs `cortheon_gated_base` (all 8 suites)", "cortheon_gated_base", "cortheon_gated_loopcd"),
    ]:
        res = pair_records([(s, d2.get((b_arm, s), [])) for s in D2_SUITES], [(s, d2.get((c_arm, s), [])) for s in D2_SUITES])
        lines.append(fmt_pair_row(label, res))
        summary[f"D2:{c_arm}_vs_{b_arm}"] = res
    for s in ("lcb_hard", "aime26", "hmmt_feb26", "supergpqa", "ifbench", "open_ended"):
        lines.append(
            fmt_pair_row(
                f"  `cortheon_gated_loopcd` vs `plain_base` (`{s}`)",
                pair_records([(s, d2.get(("plain_base", s), []))], [(s, d2.get(("cortheon_gated_loopcd", s), []))]),
            )
        )
    lines.append("")

    lines.append("### 3b. `open_ended` 16384-Token Plain Control\n")
    oe_arms = [
        ("`plain_base` (8k)", d2.get(("plain_base", "open_ended"), [])),
        ("`plain_loopcd` (8k)", d2.get(("plain_loopcd", "open_ended"), [])),
        ("`plain_base_16k` (16k)", d2_16k.get(("plain_base_16k", "open_ended"), [])),
        ("`plain_loopcd_16k` (16k)", d2_16k.get(("plain_loopcd_16k", "open_ended"), [])),
        ("`cortheon_gated_base`", d2.get(("cortheon_gated_base", "open_ended"), [])),
        ("`cortheon_gated_loopcd`", d2.get(("cortheon_gated_loopcd", "open_ended"), [])),
    ]
    lines.append("| Arm | Pass | Med wall | Med comp tok | Mode breakdown |")
    lines.append("|---|---:|---:|---:|---|")
    for label, rows in oe_arms:
        sm = summarize_rows(rows)
        modes: dict[str, int] = {}
        for r in rows:
            m = str(r.get("mode") or "?")
            modes[m] = modes.get(m, 0) + 1
        lines.append(f"| {label} | {sm['ok']}/{sm['n']} ({sm['pct']:.1f}%) | {sm['med_wall']:.1f}s | {sm['med_tok']:.0f} | `{modes}` |")
    lines.append("")
    lines.extend(render_pair_header())
    lines.append(fmt_pair_row("`cortheon_gated_loopcd` vs `plain_base_16k` (`open_ended`)", pair_records([("open_ended", oe_arms[2][1])], [("open_ended", oe_arms[5][1])])))
    lines.append(fmt_pair_row("`cortheon_gated_loopcd` vs `plain_loopcd_16k` (`open_ended`)", pair_records([("open_ended", oe_arms[3][1])], [("open_ended", oe_arms[5][1])])))
    lines.append("")

    # 4. Desktop D3 Hill-Climb
    lines.append("## 4. Desktop D3: Cortheon Config Hill-Climb\n")
    d3_arms = sorted({arm for arm, _ in d3})
    if not d3_arms:
        lines.append("_No D3 results recorded yet._\n")
    else:
        lines.append("| Arm | Suite | Pass | Status | Med wall | Med tok |")
        lines.append("|---|---|---:|---|---:|---:|")
        for arm in d3_arms:
            for s in D3_SUITES:
                rs = d3.get((arm, s), [])
                if not rs:
                    continue
                exp = D3_EXPECTED[s]
                sm = summarize_rows(rs)
                status = "DONE" if sm["n"] >= exp else f"PARTIAL ({sm['n']}/{exp})"
                lines.append(f"| `{arm}` | `{s}` | {sm['ok']}/{sm['n']} ({sm['pct']:.1f}%) | {status} | {sm['med_wall']:.1f}s | {sm['med_tok']:.0f} |")
        lines.append("")
        lines.extend(render_pair_header())
        for arm in d3_arms:
            res = pair_records(
                [(s, d2.get(("cortheon_gated_loopcd", s), [])) for s in D3_SUITES],
                [(s, d3.get((arm, s), [])) for s in D3_SUITES],
            )
            lines.append(fmt_pair_row(f"`{arm}` vs `cortheon_gated_loopcd` (common D3 items)", res))
            summary[f"D3:{arm}"] = res
        lines.append("")

    # 5. Desktop D4 Cortheon v2.6.0 Head-to-Head (if present)
    lines.append("## 5. Desktop D4: Upstream `Cortheon v2.6.0` Head-to-Head\n")
    if not d4:
        lines.append("_Staged to run immediately after Phase D3 completes._\n")
    else:
        d4_arms = sorted({arm for arm, _ in d4})
        lines.append("| Arm | Suite | Pass | Status | Med wall | Med tok |")
        lines.append("|---|---|---:|---|---:|---:|")
        for arm in d4_arms:
            for s in D3_SUITES:
                rs = d4.get((arm, s), [])
                if not rs:
                    continue
                exp = D3_EXPECTED[s]
                sm = summarize_rows(rs)
                status = "DONE" if sm["n"] >= exp else f"PARTIAL ({sm['n']}/{exp})"
                lines.append(f"| `{arm}` | `{s}` | {sm['ok']}/{sm['n']} ({sm['pct']:.1f}%) | {status} | {sm['med_wall']:.1f}s | {sm['med_tok']:.0f} |")
        lines.append("")
        lines.extend(render_pair_header())
        for arm in d4_arms:
            res = pair_records(
                [(s, d2.get(("cortheon_gated_loopcd", s), [])) for s in D3_SUITES],
                [(s, d4.get((arm, s), [])) for s in D3_SUITES],
            )
            lines.append(fmt_pair_row(f"`{arm}` vs `cortheon_gated_loopcd` (v2.6.0 vs v2.4.0)", res))
            summary[f"D4:{arm}"] = res
        lines.append("")

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_MD.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, OUT_MD)
    return "\n".join(lines) + "\n", summary


if __name__ == "__main__":
    md, sm = render_report()
    print(f"WROTE {OUT_MD} ({len(md)} bytes)")
    for k, v in sm.items():
        if v.get("n"):
            print(
                f"  {k}: base={v['base_pass']}/{v['n']} cand={v['arm_pass']}/{v['n']} "
                f"delta={v['delta_pp']:+.1f}pp {v['ci95_pp']} p={v['mcnemar_p']:.4f} "
                f"wall={fmt_ratio(v['gm_wall_ratio'])} tok={fmt_ratio(v['gm_tok_ratio'])} calls={fmt_ratio(v['gm_call_ratio'])}"
            )
