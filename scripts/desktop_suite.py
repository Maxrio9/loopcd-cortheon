#!/usr/bin/env python3
"""Desktop RTX PRO 4500 suite runner: D1 agents, D2 4-way Cortheon, D3 Cortheon hill-climb."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics as st
import sys
import time
from pathlib import Path
from typing import Any

from agent_harness_bench import run_one_agent_task
from agent_tasks import build_agent_tasks
from cortheon_spark_hillclimb import build_suite_items, run_cortheon_arm_suites
from spark_runner import (
    ROOT,
    SparkServer,
    SparkServerConfig,
    append_jsonl,
    chat_request,
    detect_host_paths,
    gpu_lock,
    load_done_ids,
    load_jsonl,
    update_status,
)

CORTHEON_DIR = ROOT / "cortheon-hc" if (ROOT / "cortheon-hc").exists() else ROOT
BENCH_DIR = CORTHEON_DIR / "bench"
for _extra_path in (CORTHEON_DIR, BENCH_DIR):
    if str(_extra_path) not in sys.path:
        sys.path.insert(0, str(_extra_path))

from flash_forge.engine import ForgeConfig  # noqa: E402
from flash_forge.hardware import ScalingCurve  # noqa: E402
from open_ended_bench import grade_open_ended  # noqa: E402

SINGLE_GPU_V4_CURVE_MEASURED = ScalingCurve(
    c1_tok_s=160.83,
    c2_tok_s=219.85,
    c4_tok_s=311.02,
    c8_tok_s=393.84,
    c16_tok_s=567.98,
    source="rtx_pro_4500_v4_measured",
)

D1_ARMS: dict[str, float] = {
    "exl3_noloop": 0.0,
    "exl3_l05": 0.5,
}

D2_ARMS: dict[str, tuple[float, bool]] = {
    "plain_base": (0.0, False),
    "plain_loopcd": (0.5, False),
    "cortheon_gated_base": (0.0, True),
    "cortheon_gated_loopcd": (0.5, True),
}

D2_OE16K_ARMS: dict[str, float] = {
    "plain_base_16k": 0.0,
    "plain_loopcd_16k": 0.5,
}

D2_SUITES: list[tuple[str, int | None]] = [
    ("lcb_hard", 60),
    ("aime26", 30),
    ("hmmt_feb26", 30),
    ("supergpqa", 60),
    ("ifbench", 60),
    ("macaq_extract", 40),
    ("macaq_tools", None),
    ("open_ended", 10),
]

D3_CANDIDATES: dict[str, dict[str, Any]] = {
    "hc_tight_fast": dict(
        num_streams=3,
        code_hc2=True,
        reason_deep_escalate_budget=10000,
        direct_thinking_budget=6000,
    ),
    "hc_v4_c4_parallel": dict(
        num_streams=4,
        code_hc2=False,
        deep=False,
        reason_deep_escalate_budget=12000,
        direct_thinking_budget=6000,
    ),
    "hc_fast_first_gate": dict(
        num_streams=2,
        code_hc2=True,
        gate_min_confidence=0.90,
        gate_min_margin=0.50,
        reason_deep_escalate_budget=8000,
        direct_thinking_budget=6000,
    ),
}

D3_SUITES: list[tuple[str, int | None]] = [
    ("lcb_hard", 60),
    ("aime26", 30),
    ("hmmt_feb26", 30),
    ("open_ended", 10),
]


def _pick_d3_winner(out_dir: Path) -> tuple[str, dict[str, Any]]:
    scored: list[tuple[float, float, str, dict[str, Any]]] = []
    for cand_name, kwargs in D3_CANDIDATES.items():
        passed_total = 0
        total = 0
        suite_medians: list[float] = []
        for suite, _ in D3_SUITES:
            rows = load_jsonl(out_dir / f"{cand_name}__{suite}.jsonl")
            if not rows:
                continue
            passed_total += sum(1 for r in rows if r.get("passed"))
            total += len(rows)
            walls = [float(r["wall_s"]) for r in rows if r.get("wall_s") is not None]
            if walls:
                suite_medians.append(st.median(walls))
        if total > 0:
            acc = passed_total / total
            mean_med_w = st.mean(suite_medians) if suite_medians else 999.0
            scored.append((acc, -mean_med_w, cand_name, kwargs))
    if not scored:
        return "hc_tight_fast", dict(D3_CANDIDATES["hc_tight_fast"])
    scored.sort(reverse=True)
    _, _, best_name, best_kwargs = scored[0]
    return best_name, dict(best_kwargs)


def run_d1_agents(arm: str, port: int, smoke: bool) -> int:
    if arm not in D1_ARMS:
        raise ValueError(f"Unknown d1_agents arm {arm!r}; valid={list(D1_ARMS)}")
    loopcd = D1_ARMS[arm]
    paths = detect_host_paths()
    model_dir = paths["exl3_40"]
    drafter = paths["drafter"]
    if not model_dir.exists():
        raise FileNotFoundError(f"Missing model dir {model_dir}")

    out_dir = ROOT / "runs" / "d1_agents"
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = build_agent_tasks()[: (1 if smoke else 12)]
    harnesses = ["pi_schema", "hermes_schema", "notools_repl"]
    ag_path = out_dir / f"{arm}__agent_harnesses.jsonl"
    done_ag = load_done_ids(ag_path)

    with gpu_lock():
        update_status("desktop_d1_agents", {"status": "running", "arm": arm, "loopcd": loopcd, "smoke": smoke})
        with SparkServer(
            SparkServerConfig(
                model_dir=model_dir,
                port=port,
                context=32768,
                parallel=8,
                drafter=drafter,
                loopcd_logits=loopcd,
                log_name=f"d1-{arm}.server.log",
            )
        ) as srv:
            for h in harnesses:
                for task in tasks:
                    rid = f"{h}:{task.task_id}"
                    if rid in done_ag:
                        continue
                    rec = run_one_agent_task(
                        srv.base_url,
                        task,
                        h,
                        seed=42,
                        max_turns=(8 if smoke else 18),
                    )
                    rec["arm"] = arm
                    append_jsonl(ag_path, rec)
                    done_ag.add(rid)
                    print(
                        f"[{arm}] {rid}: passed={rec['passed']} turns={rec['turns']} "
                        f"calls={rec['tool_calls_total']} fail={rec['failed_tool_calls']} "
                        f"stray_srv={rec['server_stray_rescued']} toks={rec['completion_tokens']} wall={rec['wall_s']}s",
                        flush=True,
                    )
        update_status("desktop_d1_agents", {"status": "arm_done", "arm": arm, "smoke": smoke})
    return 0


def run_d2_cortheon_4way(arm: str, port: int, smoke: bool) -> int:
    if arm not in D2_ARMS:
        raise ValueError(f"Unknown d2_cortheon_4way arm {arm!r}; valid={list(D2_ARMS)}")
    loopcd, use_cortheon = D2_ARMS[arm]
    paths = detect_host_paths()
    model_dir = paths["exl3_40"]
    drafter = paths["drafter"]
    if not model_dir.exists():
        raise FileNotFoundError(f"Missing model dir {model_dir}")

    out_dir = ROOT / "runs" / "d2_cortheon_4way"
    out_dir.mkdir(parents=True, exist_ok=True)

    with gpu_lock():
        update_status("desktop_d2_4way", {"status": "running", "arm": arm, "loopcd": loopcd, "cortheon": use_cortheon, "smoke": smoke})
        with SparkServer(
            SparkServerConfig(
                model_dir=model_dir,
                port=port,
                context=32768,
                parallel=8,
                drafter=drafter,
                loopcd_logits=loopcd,
                log_name=f"d2-{arm}.server.log",
            )
        ) as srv:
            cfg = (
                ForgeConfig(
                    base_url=srv.base_url,
                    model="inkling-2-mini",
                    hardware_profile="single_gpu",
                    scaling_curve=SINGLE_GPU_V4_CURVE_MEASURED,
                    strict_gates=True,
                    enable_memory=False,
                    request_timeout_s=900.0,
                )
                if use_cortheon
                else None
            )
            summary = asyncio.run(
                run_cortheon_arm_suites(
                    arm_name=arm,
                    base_url=srv.base_url,
                    use_cortheon=use_cortheon,
                    forge_cfg=cfg,
                    suites=D2_SUITES,
                    out_dir=out_dir,
                    smoke=smoke,
                )
            )
        update_status("desktop_d2_4way", {"status": "arm_done", "arm": arm, "summary": summary, "smoke": smoke})
    return 0


def run_d2_oe16k(arm: str, port: int, smoke: bool) -> int:
    """Run plain 16384-token open-ended baseline control without Cortheon."""
    if arm not in D2_OE16K_ARMS:
        raise ValueError(f"Unknown d2_oe16k arm {arm!r}; valid={list(D2_OE16K_ARMS)}")
    loopcd = D2_OE16K_ARMS[arm]
    paths = detect_host_paths()
    model_dir = paths["exl3_40"]
    drafter = paths["drafter"]
    if not model_dir.exists():
        raise FileNotFoundError(f"Missing model dir {model_dir}")

    out_dir = ROOT / "runs" / "d2_open_ended_16k"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{arm}__open_ended.jsonl"
    items = build_suite_items("open_ended", 10, smoke)
    done = load_done_ids(out_path)

    with gpu_lock():
        update_status("desktop_d2_oe16k", {"status": "running", "arm": arm, "loopcd": loopcd, "smoke": smoke})
        with SparkServer(
            SparkServerConfig(
                model_dir=model_dir,
                port=port,
                context=32768,
                parallel=8,
                drafter=drafter,
                loopcd_logits=loopcd,
                log_name=f"d2-oe16k-{arm}.server.log",
            )
        ) as srv:
            for idx, it in enumerate(items):
                cid = str(it["id"])
                if cid in done:
                    continue
                payload = {
                    "model": "inkling-2-mini",
                    "messages": [{"role": "user", "content": it["prompt"]}],
                    "max_tokens": 16384,
                    "temperature": 0.6,
                    "top_p": 0.95,
                    "top_k": 20,
                    "seed": 200 + idx,
                    "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
                }
                err = None
                t0 = time.perf_counter()
                try:
                    resp = chat_request(srv.base_url, payload, timeout_s=900.0, stream=False)
                    ok, score, checks = grade_open_ended(it["_task_obj"], resp["content"])
                    passed = bool(ok)
                    grade: dict[str, Any] = {"correct": passed, "score": score, "checks": checks}
                    mode = "plain_16k"
                    wall_s = resp["wall_s"]
                    prompt_tokens = resp["prompt_tokens"]
                    completion_tokens = resp["completion_tokens"]
                    reasoning_tokens = resp["reasoning_tokens"]
                    drafted = resp["drafted"]
                    accepted = resp["accepted"]
                    rescued = int((resp.get("tensorfold") or {}).get("rescued_stray_tool_calls") or 0)
                    decode_tok_s = resp["decode_tok_s"]
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
                    passed = False
                    grade = {"correct": False}
                    mode = "error"
                    wall_s = round(time.perf_counter() - t0, 3)
                    prompt_tokens = 0
                    completion_tokens = 0
                    reasoning_tokens = 0
                    drafted = 0
                    accepted = 0
                    rescued = 0
                    decode_tok_s = 0.0

                rec = {
                    "id": cid,
                    "suite": "open_ended",
                    "arm": arm,
                    "passed": passed,
                    "grade": grade,
                    "error": err,
                    "mode": mode,
                    "gate_reason": None,
                    "fallback_used": False,
                    "wall_s": wall_s,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "reasoning_tokens": reasoning_tokens,
                    "calls": 1,
                    "dflash2_drafted": drafted,
                    "dflash2_accepted": accepted,
                    "rescued_stray_calls": rescued,
                    "decode_tok_s": decode_tok_s,
                }
                append_jsonl(out_path, rec)
                done.add(cid)
                print(
                    f"[{arm}] open_ended {cid}: pass={passed} mode={mode} toks={completion_tokens} wall={wall_s}s",
                    flush=True,
                )

        recs = load_jsonl(out_path)
        summary = {
            "passed": sum(1 for r in recs if r.get("passed")),
            "total": len(recs),
            "med_wall_s": round(st.median(r["wall_s"] for r in recs if r.get("wall_s") is not None), 2) if recs else 0.0,
            "mean_comp_toks": round(st.mean(r.get("completion_tokens", 0) for r in recs), 1) if recs else 0.0,
        }
        update_status("desktop_d2_oe16k", {"status": "arm_done", "arm": arm, "summary": summary, "smoke": smoke})
    return 0


def run_d3_cortheon_hc(arm: str, port: int, smoke: bool) -> int:
    valid_arms = list(D3_CANDIDATES) + ["hc_loopcd_035"]
    if arm not in valid_arms:
        raise ValueError(f"Unknown d3_cortheon_hc arm {arm!r}; valid={valid_arms}")
    paths = detect_host_paths()
    model_dir = paths["exl3_40"]
    drafter = paths["drafter"]
    if not model_dir.exists():
        raise FileNotFoundError(f"Missing model dir {model_dir}")

    out_dir = ROOT / "runs" / "d3_cortheon_hc"
    out_dir.mkdir(parents=True, exist_ok=True)

    if arm == "hc_loopcd_035":
        winner_name, cfg_kwargs = _pick_d3_winner(out_dir)
        (out_dir / "winner_cfg.json").write_text(
            json.dumps({"winner_arm": winner_name, "kwargs": cfg_kwargs}, indent=2)
        )
        loopcd = 0.35
    else:
        cfg_kwargs = dict(D3_CANDIDATES[arm])
        loopcd = 0.5

    with gpu_lock():
        update_status("desktop_d3_hc", {"status": "running", "arm": arm, "loopcd": loopcd, "cfg": cfg_kwargs, "smoke": smoke})
        with SparkServer(
            SparkServerConfig(
                model_dir=model_dir,
                port=port,
                context=32768,
                parallel=8,
                drafter=drafter,
                loopcd_logits=loopcd,
                log_name=f"d3-{arm}.server.log",
            )
        ) as srv:
            cfg = ForgeConfig(
                base_url=srv.base_url,
                model="inkling-2-mini",
                hardware_profile="single_gpu",
                scaling_curve=SINGLE_GPU_V4_CURVE_MEASURED,
                strict_gates=True,
                enable_memory=False,
                request_timeout_s=900.0,
                **cfg_kwargs,
            )
            summary = asyncio.run(
                run_cortheon_arm_suites(
                    arm_name=arm,
                    base_url=srv.base_url,
                    use_cortheon=True,
                    forge_cfg=cfg,
                    suites=D3_SUITES,
                    out_dir=out_dir,
                    smoke=smoke,
                )
            )
        update_status("desktop_d3_hc", {"status": "arm_done", "arm": arm, "summary": summary, "smoke": smoke})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["d1_agents", "d2_cortheon_4way", "d2_oe16k", "d3_cortheon_hc"])
    ap.add_argument("--arm", required=True)
    ap.add_argument("--port", type=int, default=19410)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.phase == "d1_agents":
        return run_d1_agents(args.arm, args.port, args.smoke)
    if args.phase == "d2_cortheon_4way":
        return run_d2_cortheon_4way(args.arm, args.port, args.smoke)
    if args.phase == "d2_oe16k":
        return run_d2_oe16k(args.arm, args.port, args.smoke)
    return run_d3_cortheon_hc(args.arm, args.port, args.smoke)


if __name__ == "__main__":
    raise SystemExit(main())
