#!/usr/bin/env python3
"""Cortheon + LoopCD + Patch 0050 Spark validation, hill-climb & adapter stacking (Spark2)."""

from __future__ import annotations

import argparse
import asyncio
import base64
import importlib.util
import io
import json
import pickle
import statistics as st
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Optional

from agent_harness_bench import (
    append_jsonl,
    build_prompt_general,
    load_done_ids,
    load_jsonl,
    run_one_agent_task,
)
from agent_tasks import build_agent_tasks
from spark_runner import (
    ROOT,
    SparkServer,
    SparkServerConfig,
    chat_request,
    detect_host_paths,
    gpu_lock,
    update_status,
)

CORTHEON_DIR = ROOT / "cortheon-hc"
EVAL_DIR = ROOT / "eval_harness"
EVAL_DATA = EVAL_DIR / "data"
R2_DATA = ROOT / "r2_harness" / "eval" / "data"
for sp in (str(CORTHEON_DIR), str(CORTHEON_DIR / "bench"), str(EVAL_DIR)):
    if sp not in sys.path:
        sys.path.insert(0, sp)

from bench import run_livecodebench as lcb  # noqa: E402
from flash_forge.client import CallSpec, TensorFoldClient  # noqa: E402
from flash_forge.engine import FlashForge, ForgeConfig  # noqa: E402
from flash_forge.hardware import SINGLE_GPU_V4_CURVE, ScalingCurve  # noqa: E402
from flash_forge.sandbox import check_syntax, extract_python_code, run_python  # noqa: E402
from open_ended_bench import build_tasks as build_oe_tasks, grade_open_ended  # noqa: E402


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _DatasetUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError("Expected primitive LiveCodeBench test payload")


def _decode_cases(raw: Any) -> Any:
    if not raw:
        return []
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        data = zlib.decompress(base64.b64decode(raw))
        return json.loads(_DatasetUnpickler(io.BytesIO(data)).load())


def load_lcb_hard(limit: Optional[int] = None) -> list[dict[str, Any]]:
    lcb._decode_cases = _decode_cases
    items = lcb.load_lcb_dataset(R2_DATA / "lcbh.json")
    out = [dict(it, id=str(it["pid"])) for it in items]
    return out[:limit] if limit else out


def grade_lcb_item(code: str, item: dict[str, Any]) -> tuple[bool, str]:
    if not code:
        return False, "empty_code"
    if err := check_syntax(code):
        return False, f"syntax_error: {err}"
    for n, case in enumerate(item["cases"], 1):
        res = run_python(
            lcb._STDIN_SANDBOX_WRAPPER,
            timeout_s=4.0,
            extra_files={"solution.py": code, "_stdin.txt": str(case["input"])},
        )
        if not res.ok:
            return False, (res.stderr.strip().splitlines()[-1][:140] if res.stderr.strip() else f"runtime_err case {n}")
        if lcb._norm_out(res.stdout) != lcb._norm_out(str(case["output"])):
            return False, f"wrong_answer case {n}/{len(item['cases'])}"
    return True, f"passed {len(item['cases'])} cases"


def update_hardware_presets_from_probe(probe_path: Path) -> dict[str, ScalingCurve]:
    """Load Spark scaling curves from Stage-3 probe JSON and persist Spark presets in hardware.py."""
    data = json.loads(probe_path.read_text()) if probe_path.exists() else {}
    curves: dict[str, ScalingCurve] = {}
    for arm_key in ("exl3_40_l05", "exl3_40_noloop", "modelopt_base_l05", "modelopt_base_noloop"):
        if arm_key in data:
            waves = data[arm_key]["waves"]
            if "1" in waves and "4" in waves:
                c1 = float(waves["1"]["agg_tok_s"])
                c2 = float(waves["2"]["agg_tok_s"]) if "2" in waves else round((c1 + float(waves["4"]["agg_tok_s"])) / 2.0, 2)
                c4 = float(waves["4"]["agg_tok_s"])
                c8 = float(waves["8"]["agg_tok_s"]) if "8" in waves else None
                c16 = float(waves["16"]["agg_tok_s"]) if "16" in waves else None
                curves[arm_key] = ScalingCurve(
                    c1_tok_s=c1,
                    c2_tok_s=c2,
                    c4_tok_s=c4,
                    c8_tok_s=c8,
                    c16_tok_s=c16,
                    source=f"spark2_probe:{arm_key}",
                )

    exl3_c = curves.get("exl3_40_l05") or SINGLE_GPU_V4_CURVE
    mo_c = curves.get("modelopt_base_l05") or SINGLE_GPU_V4_CURVE

    hw_path = CORTHEON_DIR / "flash_forge" / "hardware.py"
    hw_src = hw_path.read_text()
    marker = "# SPARK_CALIBRATED_PRESETS"
    end_marker = "# END_SPARK_CALIBRATED_PRESETS"
    block = (
        f"{marker}\n"
        f"SINGLE_SPARK_EXL3_CURVE = ScalingCurve(\n"
        f"    c1_tok_s={exl3_c.c1_tok_s},\n"
        f"    c2_tok_s={exl3_c.c2_tok_s},\n"
        f"    c4_tok_s={exl3_c.c4_tok_s},\n"
        f"    c8_tok_s={exl3_c.c8_tok_s},\n"
        f"    c16_tok_s={exl3_c.c16_tok_s},\n"
        f"    source={exl3_c.source!r},\n"
        f")\n\n"
        f"SINGLE_SPARK_MODELOPT_CURVE = ScalingCurve(\n"
        f"    c1_tok_s={mo_c.c1_tok_s},\n"
        f"    c2_tok_s={mo_c.c2_tok_s},\n"
        f"    c4_tok_s={mo_c.c4_tok_s},\n"
        f"    c8_tok_s={mo_c.c8_tok_s},\n"
        f"    c16_tok_s={mo_c.c16_tok_s},\n"
        f"    source={mo_c.source!r},\n"
        f")\n"
        f"{end_marker}\n"
    )
    if marker in hw_src and end_marker in hw_src:
        pre = hw_src.split(marker, 1)[0]
        post = hw_src.split(end_marker, 1)[1].lstrip("\n")
        hw_path.write_text(pre.rstrip() + "\n\n" + block + "\n" + post)
    elif marker in hw_src:
        pre = hw_src.split(marker, 1)[0]
        idx = hw_src.find("MULTI_GPU_CURVE =")
        post = hw_src[idx:] if idx > 0 else ""
        hw_path.write_text(pre.rstrip() + "\n\n" + block + ("\n" + post if post else ""))
    else:
        idx = hw_src.find("MULTI_GPU_CURVE =")
        if idx > 0:
            hw_path.write_text(hw_src[:idx].rstrip() + "\n\n" + block + "\n" + hw_src[idx:])
        else:
            hw_path.write_text(hw_src.rstrip() + "\n\n" + block)
    return {"exl3": exl3_c, "modelopt": mo_c}


async def eval_item_plain(base_url: str, suite: str, item: dict[str, Any], seed: int) -> dict[str, Any]:
    if suite == "lcb_hard":
        msgs = [{"role": "user", "content": item["prompt"]}]
        max_toks = 16384
    elif suite == "open_ended":
        msgs = [{"role": "user", "content": item["prompt"]}]
        max_toks = 8192
    else:
        msgs = build_prompt_general(suite, item)
        max_toks = 16384 if suite in ("aime26", "hmmt_feb26") else 8192

    payload = {
        "model": "inkling-2-mini",
        "messages": msgs,
        "max_tokens": max_toks,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
    }
    resp = await asyncio.to_thread(chat_request, base_url, payload, timeout_s=900.0, stream=False)
    return {
        "text": resp["content"],
        "mode": "plain",
        "wall_s": resp["wall_s"],
        "prompt_tokens": resp["prompt_tokens"],
        "completion_tokens": resp["completion_tokens"],
        "reasoning_tokens": resp["reasoning_tokens"],
        "calls": 1,
        "dflash2_drafted": resp["drafted"],
        "dflash2_accepted": resp["accepted"],
        "rescued_stray_calls": int((resp.get("tensorfold") or {}).get("rescued_stray_tool_calls") or 0),
        "decode_tok_s": resp["decode_tok_s"],
    }


async def eval_item_cortheon(ff: FlashForge, suite: str, item: dict[str, Any]) -> dict[str, Any]:
    if suite == "lcb_hard":
        prompt = item["prompt"]
    elif suite == "open_ended":
        prompt = item["prompt"]
    else:
        msgs = build_prompt_general(suite, item)
        prompt = msgs[-1]["content"]
    res = await ff.solve(prompt, learn=False)
    ts = res.token_stats or {}
    return {
        "text": res.answer,
        "code": res.code,
        "mode": res.mode,
        "gate_reason": res.route_decision.gate_reason if res.route_decision else "",
        "fallback_used": bool(res.fallback_used),
        "verified": bool(res.verified),
        "wall_s": round(float(res.wall_s), 3),
        "prompt_tokens": int(ts.get("prompt_tokens") or 0),
        "completion_tokens": int(ts.get("completion_tokens") or 0),
        "reasoning_tokens": int(ts.get("reasoning_tokens") or 0),
        "calls": int(ts.get("calls") or ts.get("total_calls") or 1),
        "rescued_stray_calls": int(ts.get("rescued_stray_calls") or 0),
        "error": res.error,
    }


def grade_suite_item(
    suite: str,
    item: dict[str, Any],
    raw: dict[str, Any],
    eval_grade: Any,
    r2_grade: Any,
) -> tuple[bool, dict[str, Any]]:
    txt = raw.get("text") or ""
    if suite == "lcb_hard":
        code = raw.get("code") or extract_python_code(txt)
        ok, msg = grade_lcb_item(code, item)
        return ok, {"correct": ok, "detail": msg}
    if suite == "open_ended":
        ok, score, checks = grade_open_ended(item["_task_obj"], txt)
        return bool(ok), {"correct": bool(ok), "score": score, "checks": checks}
    if suite in ("aime26", "hmmt_feb26"):
        g = r2_grade.grade(suite, item, {"id": str(item["id"]), "text": str(txt)})
        return bool(g.get("correct")), g
    if suite == "macaq_tools":
        g = eval_grade.grade("macaq_tools", item, {"id": str(item["id"]), "text": txt, "tool_calls": raw.get("tool_calls") or []})
        return bool(g.get("correct")), g
    g = eval_grade.grade(suite, item, {"id": str(item["id"]), "text": txt})
    return bool(g.get("correct")), g


def build_suite_items(suite: str, limit: Optional[int], smoke: bool) -> list[dict[str, Any]]:
    if suite == "lcb_hard":
        rows = load_lcb_hard(limit)
    elif suite == "open_ended":
        rows = [{"id": t.pid, "prompt": t.prompt, "_task_obj": t} for t in build_oe_tasks()]
    elif suite in ("aime26", "hmmt_feb26"):
        rows = load_jsonl(R2_DATA / f"{suite}.jsonl")[: (limit or 30)]
    elif suite in ("supergpqa", "ifbench"):
        all_rows = load_jsonl(EVAL_DATA / f"{suite}.jsonl")
        n = limit or 60
        step = max(1, len(all_rows) // n)
        rows = all_rows[::step][:n]
    elif suite in ("macaq_extract", "macaq_tools"):
        rows = load_jsonl(EVAL_DATA / f"{suite}.jsonl")
        if limit:
            rows = rows[:limit]
    else:
        raise ValueError(suite)
    return rows[:1] if smoke else rows


async def run_cortheon_arm_suites(
    *,
    arm_name: str,
    base_url: str,
    use_cortheon: bool,
    forge_cfg: Optional[ForgeConfig],
    suites: list[tuple[str, Optional[int]]],
    out_dir: Path,
    smoke: bool,
    max_concurrency: int = 1,
) -> dict[str, Any]:
    eval_grade = _load_mod("spark_eval_grade", EVAL_DIR / "grade.py")
    r2_grade = _load_mod("spark_r2_grade", R2_GRADE_PATH)
    tools_schema = json.loads((EVAL_DATA / "tools_schema.json").read_text())

    summary: dict[str, Any] = {}
    ff: Optional[FlashForge] = FlashForge(forge_cfg) if (use_cortheon and forge_cfg is not None) else None
    try:
        for suite, lim in suites:
            items = build_suite_items(suite, lim, smoke)
            out_path = out_dir / f"{arm_name}__{suite}.jsonl"
            done = load_done_ids(out_path)
            todo = [(i, it) for i, it in enumerate(items) if str(it["id"]) not in done]

            # macaq_tools uses declared tool calls directly against backend
            if suite == "macaq_tools":
                for idx, it in todo:
                    cid = str(it["id"])
                    payload = {
                        "model": "inkling-2-mini",
                        "messages": it["messages"],
                        "tools": tools_schema,
                        "tool_choice": "auto",
                        "max_tokens": 8192,
                        "temperature": 0.6,
                        "top_p": 0.95,
                        "top_k": 20,
                        "seed": 100 + idx,
                        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
                    }
                    err = None
                    try:
                        resp = chat_request(base_url, payload, timeout_s=240.0, stream=False)
                        passed, g = grade_suite_item(suite, it, {"text": resp["content"], "tool_calls": resp["tool_calls"]}, eval_grade, r2_grade)
                    except Exception as exc:
                        err = repr(exc)
                        resp = {}
                        g = {"correct": False, "malformed": ["http_error"]}
                        passed = False
                    append_jsonl(
                        out_path,
                        {
                            "id": cid,
                            "suite": suite,
                            "arm": arm_name,
                            "passed": passed,
                            "grade": g,
                            "error": err,
                            "mode": "tools_direct",
                            "wall_s": round(resp.get("wall_s", 0.0), 3),
                            "prompt_tokens": resp.get("prompt_tokens", 0),
                            "completion_tokens": resp.get("completion_tokens", 0),
                            "reasoning_tokens": resp.get("reasoning_tokens", 0),
                            "calls": 1,
                            "malformed_calls": g.get("malformed", []),
                        },
                    )
            else:
                sem = asyncio.Semaphore(1)

                async def run_one(idx: int, it: dict[str, Any]) -> None:
                    cid = str(it["id"])
                    async with sem:
                        err = None
                        t0 = time.perf_counter()
                        try:
                            if use_cortheon and ff is not None:
                                raw = await eval_item_cortheon(ff, suite, it)
                            else:
                                raw = await eval_item_plain(base_url, suite, it, seed=200 + idx)
                            passed, g = grade_suite_item(suite, it, raw, eval_grade, r2_grade)
                            if raw.get("error"):
                                err = str(raw["error"])
                                passed = False
                        except Exception as exc:
                            err = f"{type(exc).__name__}: {exc}"
                            raw = {"wall_s": round(time.perf_counter() - t0, 3), "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "calls": 0, "mode": "error"}
                            g = {"correct": False}
                            passed = False

                        rec = {
                            "id": cid,
                            "suite": suite,
                            "arm": arm_name,
                            "passed": passed,
                            "grade": g,
                            "error": err,
                            "mode": raw.get("mode"),
                            "gate_reason": raw.get("gate_reason"),
                            "fallback_used": raw.get("fallback_used", False),
                            "wall_s": raw.get("wall_s"),
                            "prompt_tokens": raw.get("prompt_tokens", 0),
                            "completion_tokens": raw.get("completion_tokens", 0),
                            "reasoning_tokens": raw.get("reasoning_tokens", 0),
                            "calls": raw.get("calls", 1),
                            "rescued_stray_calls": raw.get("rescued_stray_calls", 0),
                        }
                        append_jsonl(out_path, rec)
                        print(f"[{arm_name}] {suite} {cid}: pass={passed} mode={rec['mode']} toks={rec['completion_tokens']} wall={rec['wall_s']}s", flush=True)

                await asyncio.gather(*(run_one(idx, it) for idx, it in todo))

            recs = load_jsonl(out_path)
            summary[suite] = {
                "passed": sum(1 for r in recs if r["passed"]),
                "total": len(recs),
                "med_wall_s": round(st.median(r["wall_s"] for r in recs if r.get("wall_s") is not None), 2) if recs else 0.0,
                "mean_comp_toks": round(st.mean(r["completion_tokens"] for r in recs), 1) if recs else 0.0,
            }
    finally:
        if ff is not None:
            await ff.close()
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18893)
    ap.add_argument("--phase", choices=["all", "2b", "2c", "2d"], default="all")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    paths = detect_host_paths()
    drafter = paths["drafter"]
    probe_path = ROOT / "runs" / "stage3" / "probe_spark2.json"
    curves = update_hardware_presets_from_probe(probe_path)
    exl3_curve = curves["exl3"]
    mo_curve = curves["modelopt"]

    out_2b = ROOT / "runs" / "phase2b"
    out_2c = ROOT / "runs" / "phase2c"
    out_2d = ROOT / "runs" / "phase2d"
    for d in (out_2b, out_2c, out_2d):
        d.mkdir(parents=True, exist_ok=True)

    suites_2b = [
        ("lcb_hard", 60),
        ("aime26", 30),
        ("hmmt_feb26", 30),
        ("supergpqa", 60),
        ("ifbench", 60),
        ("macaq_extract", 40),
        ("macaq_tools", None),
        ("open_ended", 10),
    ]
    suites_2c = [
        ("lcb_hard", 60),
        ("hmmt_feb26", 30),
        ("aime26", 30),
        ("open_ended", 10),
    ]
    suites_2d = [
        ("lcb_hard", 40),
        ("hmmt_feb26", 30),
        ("aime26", 30),
        ("ifbench", 60),
        ("macaq_tools", None),
    ]

    with gpu_lock():
        # Phase 2B: Core 4-Way Validation on EXL3 4.0bpw
        if args.phase in ("all", "2b"):
            arms_2b = [
                ("plain_base", 0.0, False),
                ("plain_loopcd", 0.5, False),
                ("cortheon_gated_base", 0.0, True),
                ("cortheon_gated_loopcd", 0.5, True),
            ]
            if args.smoke:
                arms_2b = [arms_2b[1], arms_2b[3]]
            for arm_name, loopcd, use_c in arms_2b:
                update_status("spark2_phase2b", {"status": "running", "arm": arm_name, "smoke": args.smoke})
                with SparkServer(
                    SparkServerConfig(
                        model_dir=paths["exl3_40"],
                        port=args.port,
                        context=32768,
                        parallel=8,
                        drafter=drafter,
                        loopcd_logits=loopcd,
                        log_name=f"phase2b-{arm_name}.server.log",
                    )
                ) as srv:
                    cfg = (
                        ForgeConfig(
                            base_url=srv.base_url,
                            model="inkling-2-mini",
                            hardware_profile="single_gpu",
                            scaling_curve=exl3_curve,
                            strict_gates=True,
                            enable_memory=False,
                        )
                        if use_c
                        else None
                    )
                    sum_2b = asyncio.run(
                        run_cortheon_arm_suites(
                            arm_name=arm_name,
                            base_url=srv.base_url,
                            use_cortheon=use_c,
                            forge_cfg=cfg,
                            suites=suites_2b,
                            out_dir=out_2b,
                            smoke=args.smoke,
                        )
                    )
                    update_status("spark2_phase2b", {"status": "arm_done", "arm": arm_name, "summary": sum_2b})

        # Phase 2C: Spark-Specific Cortheon Hill-Climb on EXL3 4.0bpw
        winner_cfg_kwargs = dict(num_streams=3, code_hc2=True, reason_deep_escalate_budget=10000, direct_thinking_budget=6000)
        if args.phase in ("all", "2c"):
            hc_candidates = [
                ("hc_tight_fast", 0.5, dict(num_streams=3, code_hc2=True, reason_deep_escalate_budget=10000, direct_thinking_budget=6000)),
                ("hc_spark_c4_parallel", 0.5, dict(num_streams=4, code_hc2=False, deep=False, reason_deep_escalate_budget=12000, direct_thinking_budget=6000)),
            ]
            if args.smoke:
                hc_candidates = [hc_candidates[0]]

            scores_2c: list[tuple[float, float, dict[str, Any]]] = []
            for hc_name, loopcd, ck in hc_candidates:
                update_status("spark2_phase2c", {"status": "running", "arm": hc_name, "smoke": args.smoke})
                with SparkServer(
                    SparkServerConfig(
                        model_dir=paths["exl3_40"],
                        port=args.port,
                        context=32768,
                        parallel=8,
                        drafter=drafter,
                        loopcd_logits=loopcd,
                        log_name=f"phase2c-{hc_name}.server.log",
                    )
                ) as srv:
                    cfg = ForgeConfig(
                        base_url=srv.base_url,
                        model="inkling-2-mini",
                        hardware_profile="single_gpu",
                        scaling_curve=exl3_curve,
                        strict_gates=True,
                        enable_memory=False,
                        **ck,
                    )
                    sum_hc = asyncio.run(
                        run_cortheon_arm_suites(
                            arm_name=hc_name,
                            base_url=srv.base_url,
                            use_cortheon=True,
                            forge_cfg=cfg,
                            suites=suites_2c,
                            out_dir=out_2c,
                            smoke=args.smoke,
                        )
                    )
                    acc = sum(v["passed"] for v in sum_hc.values()) / max(1, sum(v["total"] for v in sum_hc.values()))
                    med_w = st.mean(v["med_wall_s"] for v in sum_hc.values()) if sum_hc else 999.0
                    scores_2c.append((acc, -med_w, ck))
                    update_status("spark2_phase2c", {"status": "arm_done", "arm": hc_name, "summary": sum_hc})

            scores_2c.sort(reverse=True)
            winner_cfg_kwargs = scores_2c[0][2]
            (out_2c / "winner_cfg.json").write_text(json.dumps(winner_cfg_kwargs, indent=2))

            if not args.smoke:
                update_status("spark2_phase2c", {"status": "running", "arm": "hc_loopcd_035"})
                with SparkServer(
                    SparkServerConfig(
                        model_dir=paths["exl3_40"],
                        port=args.port,
                        context=32768,
                        parallel=8,
                        drafter=drafter,
                        loopcd_logits=0.35,
                        log_name="phase2c-hc_loopcd_035.server.log",
                    )
                ) as srv:
                    cfg = ForgeConfig(
                        base_url=srv.base_url,
                        model="inkling-2-mini",
                        hardware_profile="single_gpu",
                        scaling_curve=exl3_curve,
                        strict_gates=True,
                        enable_memory=False,
                        **winner_cfg_kwargs,
                    )
                    sum_035 = asyncio.run(
                        run_cortheon_arm_suites(
                            arm_name="hc_loopcd_035",
                            base_url=srv.base_url,
                            use_cortheon=True,
                            forge_cfg=cfg,
                            suites=suites_2c,
                            out_dir=out_2c,
                            smoke=args.smoke,
                        )
                    )
                    update_status("spark2_phase2c", {"status": "done", "arm": "hc_loopcd_035", "summary": sum_035})

        # Phase 2D: Stacking ModelOpt + Adapters + LoopCD 0.5 + Patch 0050 + Winner Cortheon
        if args.phase in ("all", "2d"):
            winner_path = out_2c / "winner_cfg.json"
            if winner_path.exists():
                winner_cfg_kwargs = json.loads(winner_path.read_text())
            stack_arms = [
                ("mo_base_cortheon", paths["modelopt_base"]),
            ]
            if args.smoke:
                stack_arms = [stack_arms[1]]
            tasks = build_agent_tasks()[: (1 if args.smoke else 12)]
            for arm_name, mdir in stack_arms:
                if not mdir.exists():
                    raise FileNotFoundError(f"Missing model dir: {mdir}")
                update_status("spark2_phase2d", {"status": "running", "arm": arm_name, "smoke": args.smoke})
                with SparkServer(
                    SparkServerConfig(
                        model_dir=mdir,
                        port=args.port,
                        context=32768,
                        parallel=8,
                        drafter=drafter,
                        loopcd_logits=0.5,
                        log_name=f"phase2d-{arm_name}.server.log",
                    )
                ) as srv:
                    cfg = ForgeConfig(
                        base_url=srv.base_url,
                        model="inkling-2-mini",
                        hardware_profile="single_gpu",
                        scaling_curve=mo_curve,
                        strict_gates=True,
                        enable_memory=False,
                        **winner_cfg_kwargs,
                    )
                    sum_2d = asyncio.run(
                        run_cortheon_arm_suites(
                            arm_name=arm_name,
                            base_url=srv.base_url,
                            use_cortheon=True,
                            forge_cfg=cfg,
                            suites=suites_2d,
                            out_dir=out_2d,
                            smoke=args.smoke,
                        )
                    )
                    ag_path = out_2d / f"{arm_name}__agent_harnesses.jsonl"
                    done_ag = load_done_ids(ag_path)
                    for h in ("pi_schema", "hermes_schema"):
                        for t in tasks:
                            rid = f"{h}:{t.task_id}"
                            if rid in done_ag:
                                continue
                            rec = run_one_agent_task(srv.base_url, t, h, seed=42, max_turns=(8 if args.smoke else 18))
                            rec["arm"] = arm_name
                            append_jsonl(ag_path, rec)
                    update_status("spark2_phase2d", {"status": "arm_done", "arm": arm_name, "summary": sum_2d})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
