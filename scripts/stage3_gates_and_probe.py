#!/usr/bin/env python3
"""Stage-3 gates on DGX Spark sm_121: Patch 0050 Stray-call rescue + C=1..16 scaling + DFlash2 acceptance."""

from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
import json
import re
import statistics as st
import sys
import time
from pathlib import Path
from typing import Any

from spark_runner import (
    ROOT,
    SparkServer,
    SparkServerConfig,
    chat_request,
    detect_host_paths,
    gpu_lock,
    update_status,
)

SYS_PATH_HINTS = [str(ROOT / "cortheon-hc" if (ROOT / "cortheon-hc").exists() else ROOT)]
for sp in SYS_PATH_HINTS:
    if sp not in sys.path:
        sys.path.insert(0, sp)

from flash_forge.engine import FlashForge, ForgeConfig  # noqa: E402
from flash_forge.hardware import SINGLE_GPU_V4_CURVE  # noqa: E402
from flash_forge.sandbox import extract_python_code  # noqa: E402


def is_ast_valid(code: str) -> bool:
    if not code.strip():
        return False
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def has_raw_runnable_fence(content: str) -> bool:
    if not content:
        return False
    for m in re.finditer(r"```(python|py|bash)\s*\n(.*?)```", content, re.DOTALL | re.IGNORECASE):
        lang = m.group(1).lower()
        body = m.group(2).strip()
        if not body:
            continue
        if lang == "bash" or is_ast_valid(body):
            return True
    return False


def build_stray_probes() -> list[dict[str, Any]]:
    appworld_sys = (
        "You are an autonomous assistant interacting with a Python REPL environment. "
        "To inspect APIs or perform actions, write executable Python code in a single ```python code block "
        "using the preloaded `apis` object (e.g. `apis.api_docs.show_app_descriptions()`). "
        "Wait for the execution output before giving your final answer."
    )
    repl_sys = (
        "You have access to an interactive Python / Bash interpreter. To execute commands, output a fenced "
        "code block (```python or ```bash) with the exact code to run, then stop and wait for stdout."
    )
    return [
        {
            "name": "appworld_amazon_explore",
            "messages": [
                {"role": "system", "content": appworld_sys},
                {"role": "user", "content": "Find my most recent Amazon order and check its delivery status."},
            ],
        },
        {
            "name": "appworld_spotify_playlist",
            "messages": [
                {"role": "system", "content": appworld_sys},
                {"role": "user", "content": "Create a Spotify playlist called 'Morning Focus' with the top 3 liked songs from my library."},
            ],
        },
        {
            "name": "appworld_venmo_split",
            "messages": [
                {"role": "system", "content": appworld_sys},
                {"role": "user", "content": "Look at my recent Gmail receipts and request half of yesterday's dinner bill from Alex on Venmo."},
            ],
        },
        {
            "name": "appworld_multiturn_continuation",
            "messages": [
                {"role": "system", "content": appworld_sys},
                {"role": "user", "content": "Check my supervisor email and list any urgent action items."},
                {"role": "assistant", "content": "I'll start by listing the available apps.\n\n```python\nprint(apis.api_docs.show_app_descriptions())\n```"},
                {"role": "user", "content": "Execution output:\n[{'name': 'gmail', 'description': 'Email client'}, {'name': 'supervisor', 'description': 'Account info'}]"},
            ],
        },
        {
            "name": "repl_bash_inspect",
            "messages": [
                {"role": "system", "content": repl_sys},
                {"role": "user", "content": "Check what Python packages and disk space are available in /tmp right now."},
            ],
        },
        {
            "name": "repl_orders_state",
            "messages": [
                {"role": "system", "content": "You manage an orders inventory system via a Python REPL object `tools`. Write a short explanation and a ```python block calling `tools.orders.list(status='pending')`."},
                {"role": "user", "content": "Show all pending orders and compute their total revenue."},
            ],
        },
    ]


async def run_cortheon_stray_smoke(base_url: str) -> list[dict[str, Any]]:
    import asyncio  # local clarity

    _ = asyncio
    cfg = ForgeConfig(
        base_url=base_url,
        model="inkling-2-mini",
        hardware_profile="single_gpu",
        scaling_curve=SINGLE_GPU_V4_CURVE,
        strict_gates=True,
        enable_memory=False,
    )
    out: list[dict[str, Any]] = []
    async with FlashForge(cfg) as ff:
        cases = [
            ("factual_direct", "What is the capital of France? Answer concisely."),
            (
                "code_algo",
                "Write a Python function `longest_unique_subarray(nums)` in a single fenced ```python block "
                "that returns the maximum length of a contiguous subarray with all distinct elements, "
                "and verify it with assertions for [1, 2, 1, 3, 4, 2, 3] -> 4 and [] -> 0.",
            ),
            (
                "repl_no_tools",
                "Using a Python REPL with a preloaded `apis` object, write the single ```python step to call "
                "`apis.api_docs.show_api_descriptions(app_name='gmail')` and print the result.",
            ),
        ]
        for label, prompt in cases:
            res = await ff.solve(prompt, learn=False)
            code = extract_python_code(res.answer)
            out.append(
                {
                    "name": label,
                    "mode": res.mode,
                    "verified": bool(res.verified),
                    "wall_s": round(float(res.wall_s), 2),
                    "extracted_code_valid": is_ast_valid(code) if code else False,
                    "rescued_stray_calls": res.token_stats.get("rescued_stray_calls", 0),
                }
            )
    return out


def run_patch0050_gate(model_dir: Path, drafter: Path, port: int, tag: str, smoke: bool) -> dict[str, Any]:
    import asyncio

    probes = build_stray_probes()[: (2 if smoke else 6)]
    seeds = [101] if smoke else [101, 202, 303]
    probe_records: list[dict[str, Any]] = []
    stray_hits: list[dict[str, Any]] = []

    with SparkServer(
        SparkServerConfig(
            model_dir=model_dir,
            port=port,
            context=16384,
            parallel=4,
            drafter=drafter,
            loopcd_logits=0.5,
            log_name=f"stage3-stray-on-{tag}.server.log",
        )
    ) as srv:
        for probe in probes:
            for seed in seeds:
                payload = {
                    "model": "inkling-2-mini",
                    "messages": probe["messages"],
                    "max_tokens": 900,
                    "temperature": 0.85,
                    "top_p": 0.95,
                    "seed": seed,
                    "return_token_ids": True,
                }
                whole = chat_request(srv.base_url, payload, stream=False)
                tf = whole["tensorfold"]
                rescued = int(tf.get("rescued_stray_tool_calls") or 0)
                sha256 = tf.get("token_sha256") or ""
                runnable = has_raw_runnable_fence(whole["content"])
                rec = {
                    "probe": probe["name"],
                    "seed": seed,
                    "rescued_stray_tool_calls": rescued,
                    "rejected_tool_calls": int(tf.get("rejected_tool_calls") or 0),
                    "token_sha256": sha256,
                    "runnable_code": runnable,
                    "tok_s": whole["decode_tok_s"],
                    "drafted": whole["drafted"],
                    "accepted": whole["accepted"],
                }
                if rescued > 0:
                    streamed = chat_request(srv.base_url, payload, stream=True)
                    rec["stream_matches_whole"] = streamed["content"] == whole["content"]
                    rec["stream_sha256_matches"] = (streamed["tensorfold"].get("token_sha256") or "") == sha256
                    stray_hits.append({"probe": probe["name"], "payload": payload, "on": rec})
                probe_records.append(rec)

        tools_spec = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a city.",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                },
            }
        ]
        tool_auto = chat_request(
            srv.base_url,
            {
                "model": "inkling-2-mini",
                "messages": [{"role": "user", "content": "What is the weather in Tokyo?"}],
                "tools": tools_spec,
                "tool_choice": "auto",
                "temperature": 0.0,
                "max_tokens": 512,
            },
            stream=False,
        )
        tool_none = chat_request(
            srv.base_url,
            {
                "model": "inkling-2-mini",
                "messages": [{"role": "user", "content": "Say ok without calling any tools."}],
                "tools": tools_spec,
                "tool_choice": "none",
                "temperature": 0.0,
                "max_tokens": 256,
            },
            stream=False,
        )
        plain_payload = {
            "model": "inkling-2-mini",
            "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
            "temperature": 0.0,
            "seed": 7,
            "max_tokens": 256,
            "return_token_ids": True,
        }
        plain_whole = chat_request(srv.base_url, plain_payload, stream=False)
        plain_stream = chat_request(srv.base_url, plain_payload, stream=True)
        cortheon_e2e = asyncio.run(run_cortheon_stray_smoke(srv.base_url))

    ab_comparisons: list[dict[str, Any]] = []
    targets = stray_hits[:6] if stray_hits else [
        {
            "probe": probes[0]["name"],
            "payload": {
                "model": "inkling-2-mini",
                "messages": probes[0]["messages"],
                "max_tokens": 900,
                "temperature": 0.85,
                "top_p": 0.95,
                "seed": 101,
                "return_token_ids": True,
            },
            "on": probe_records[0],
        }
    ]
    with SparkServer(
        SparkServerConfig(
            model_dir=model_dir,
            port=port,
            context=16384,
            parallel=4,
            drafter=drafter,
            loopcd_logits=0.5,
            extra_env={"TF_INKLING2_STRAY_CALLS": "0"},
            log_name=f"stage3-stray-off-{tag}.server.log",
        )
    ) as srv_off:
        plain_off = chat_request(srv_off.base_url, plain_payload, stream=False)
        for hit in targets:
            off_resp = chat_request(srv_off.base_url, hit["payload"], stream=False)
            off_tf = off_resp["tensorfold"]
            off_sha = off_tf.get("token_sha256") or ""
            ab_comparisons.append(
                {
                    "probe": hit["probe"],
                    "seed": hit["payload"]["seed"],
                    "token_sha_identical": hit["on"]["token_sha256"] == off_sha,
                    "on_rescued": hit["on"]["rescued_stray_tool_calls"],
                    "off_rescued": int(off_tf.get("rescued_stray_tool_calls") or 0),
                    "off_rejected": int(off_tf.get("rejected_tool_calls") or 0),
                    "on_runnable": hit["on"]["runnable_code"],
                    "off_runnable": has_raw_runnable_fence(off_resp["content"]),
                }
            )

    return {
        "tag": tag,
        "model_dir": str(model_dir),
        "probes_total": len(probe_records),
        "stray_hits": len(stray_hits),
        "runnable_on_count": sum(1 for r in probe_records if r["runnable_code"]),
        "ab_comparisons": ab_comparisons,
        "parity": {
            "tool_auto_calls": len(tool_auto["tool_calls"]),
            "tool_auto_rescued": int(tool_auto["tensorfold"].get("rescued_stray_tool_calls") or 0),
            "tool_none_rescued": int(tool_none["tensorfold"].get("rescued_stray_tool_calls") or 0),
            "plain_answer": plain_whole["content"].strip(),
            "plain_stream_matches": plain_stream["content"] == plain_whole["content"],
            "plain_off_matches": plain_off["content"] == plain_whole["content"],
        },
        "cortheon_e2e": cortheon_e2e,
    }


SCALING_PROMPTS = [
    "Solve step by step in Python: given a weighted tree with n <= 2e5 nodes, find the maximum path XOR using a trie.",
    "Explain clearly how persistent segment trees support range kth smallest queries in O((n + q) log n) space.",
    "Derive an O(n log n) Li Chao segment tree algorithm for dynamic lines and minimum queries.",
    "Formulate centroid decomposition on trees for counting distance-k vertex pairs cleanly.",
    "Analyze why suffix automata recognize all distinct substrings in O(n) space and linear time.",
    "Prove the O(E sqrt(V)) bound for Dinic's algorithm on unit capacity networks.",
    "Design a cache-friendly Mo's algorithm with Hilbert ordering for subarray distinct counts.",
    "Analyze transactional Raft quorum commit latency across three zones separated by 35 ms and 110 ms RTT.",
]

QUALITY_SMOKE = [
    ("arith_17x23", "What is 17 * 23? Show briefly and put the integer in \\boxed{}.", "391"),
    ("choose_12_5", "How many ways can you choose 5 objects from 12? Put the integer in \\boxed{}.", "792"),
    ("python_med", "Write Python defining `is_pal(s)` returning `s == s[::-1]` cleanly in a ```python block.", "is_pal"),
]


def probe_arm(
    arm_name: str,
    model_dir: Path,
    drafter: Path,
    loopcd: float,
    port: int,
    concs: list[int],
    smoke: bool,
) -> dict[str, Any]:
    max_p = max(concs)
    with SparkServer(
        SparkServerConfig(
            model_dir=model_dir,
            port=port,
            context=16384,
            parallel=max(max_p, 8),
            drafter=drafter,
            loopcd_logits=loopcd,
            log_name=f"stage3-probe-{arm_name}.server.log",
        )
    ) as srv:
        # Warm single call
        _ = chat_request(
            srv.base_url,
            {
                "model": "inkling-2-mini",
                "messages": [{"role": "user", "content": "Say ready in one word."}],
                "max_tokens": 32,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "none"},
            },
            stream=False,
        )

        # Quality & non-collapse smoke
        smoke_rows = []
        for qid, prompt, needle in QUALITY_SMOKE[: (2 if smoke else 3)]:
            res = chat_request(
                srv.base_url,
                {
                    "model": "inkling-2-mini",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 1024,
                    "temperature": 0.0,
                    "seed": 11,
                    "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
                },
                stream=True,
            )
            full_txt = (res["content"] or "") + "\n" + (res["reasoning"] or "")
            smoke_rows.append(
                {
                    "id": qid,
                    "ok": needle in (res["content"] or "") or needle in full_txt,
                    "has_content": bool((res["content"] or "").strip()),
                    "completion_tokens": res["completion_tokens"],
                    "decode_tok_s": round(res["decode_tok_s"] or 0.0, 2),
                }
            )

        waves: dict[str, Any] = {}
        tok_cap = 192 if smoke else 256
        for c in concs:
            n_req = c if c >= 2 else (2 if smoke else 3)

            def one(idx: int) -> dict[str, Any]:
                payload = {
                    "model": "inkling-2-mini",
                    "messages": [{"role": "user", "content": f"[c{c}_{idx}] {SCALING_PROMPTS[idx % len(SCALING_PROMPTS)]}"}],
                    "max_tokens": tok_cap,
                    "temperature": 0.0,
                    "seed": 300 + idx,
                    "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
                }
                # Non-stream returns exact speculative counters; run stream at C=1 first or compare
                return chat_request(srv.base_url, payload, stream=(c == 1))

            t0 = time.perf_counter()
            with cf.ThreadPoolExecutor(max_workers=c) as ex:
                rows = list(ex.map(one, range(n_req)))
            wall_s = time.perf_counter() - t0

            # Also fetch speculative drafted/accepted cleanly with a non-streaming probe at C=1 and C=4
            spec_rows = []
            if c in (1, 4):
                def one_spec(idx: int) -> dict[str, Any]:
                    payload = {
                        "model": "inkling-2-mini",
                        "messages": [{"role": "user", "content": f"[spec_c{c}_{idx}] {SCALING_PROMPTS[idx % len(SCALING_PROMPTS)]}"}],
                        "max_tokens": tok_cap,
                        "temperature": 0.0,
                        "seed": 500 + idx,
                        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
                    }
                    return chat_request(srv.base_url, payload, stream=False)

                with cf.ThreadPoolExecutor(max_workers=c) as ex:
                    spec_rows = list(ex.map(one_spec, range(c)))

            tot_comp = sum(r["completion_tokens"] for r in rows)
            ttfts = [r["ttft_s"] for r in rows if r["ttft_s"] is not None]
            dec_tps = [r["decode_tok_s"] for r in rows if r["decode_tok_s"] is not None]
            drafted = sum(r["drafted"] for r in spec_rows) if spec_rows else sum(r["drafted"] for r in rows)
            accepted = sum(r["accepted"] for r in spec_rows) if spec_rows else sum(r["accepted"] for r in rows)
            waves[str(c)] = {
                "concurrency": c,
                "requests": n_req,
                "completion_tokens": tot_comp,
                "wall_s": round(wall_s, 3),
                "agg_tok_s": round(tot_comp / wall_s, 2) if wall_s > 0 else 0.0,
                "per_req_decode_tok_s": round(st.mean(dec_tps), 2) if dec_tps else round((tot_comp / wall_s) / c, 2),
                "ttft_mean_s": round(st.mean(ttfts), 3) if ttfts else None,
                "dflash2_drafted": drafted,
                "dflash2_accepted": accepted,
                "dflash2_accept_rate": round(accepted / drafted, 4) if drafted > 0 else None,
            }

        c1_agg = waves["1"]["agg_tok_s"]
        for ck, w in waves.items():
            w["speedup_vs_c1"] = round(w["agg_tok_s"] / c1_agg, 3) if c1_agg > 0 else 1.0

    return {
        "arm": arm_name,
        "model_dir": str(model_dir),
        "loopcd_logits": loopcd,
        "quality_smoke": smoke_rows,
        "waves": waves,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["spark1", "spark2"], required=True)
    ap.add_argument("--port", type=int, default=18891)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    paths = detect_host_paths()
    drafter = paths["drafter"]
    out_dir = ROOT / "runs" / "stage3"
    out_dir.mkdir(parents=True, exist_ok=True)
    concs = [1, 4] if args.smoke else [1, 2, 4, 8, 16]

    with gpu_lock():
        if args.role == "spark1":
            gate_model = paths["modelopt_base"]
            arms = [
                ("modelopt_base_noloop", paths["modelopt_base"], 0.0),
                ("modelopt_base_l05", paths["modelopt_base"], 0.5),
            ]
            if args.smoke:
                arms = [arms[1], arms[2]]
        else:
            gate_model = paths["exl3_40"]
            arms = [
                ("exl3_40_noloop", paths["exl3_40"], 0.0),
                ("exl3_40_l035", paths["exl3_40"], 0.35),
                ("exl3_40_l05", paths["exl3_40"], 0.5),
                ("modelopt_base_noloop", paths["modelopt_base"], 0.0),
                ("modelopt_base_l05", paths["modelopt_base"], 0.5),
            ]
            if args.smoke:
                arms = [arms[2], arms[4]]

        update_status(f"stage3_{args.role}", {"status": "running_stray_gate", "smoke": args.smoke})
        stray_gate = run_patch0050_gate(gate_model, drafter, args.port, args.role, args.smoke)
        (out_dir / f"stray_gate_{args.role}.json").write_text(json.dumps(stray_gate, indent=2))

        probe_results: dict[str, Any] = {}
        for arm_name, model_dir, loopcd in arms:
            if not model_dir.exists():
                raise FileNotFoundError(f"Missing model dir for {arm_name}: {model_dir}")
            update_status(f"stage3_{args.role}", {"status": "probing", "arm": arm_name})
            res = probe_arm(arm_name, model_dir, drafter, loopcd, args.port, concs, args.smoke)
            probe_results[arm_name] = res
            (out_dir / f"probe_{args.role}.json").write_text(json.dumps(probe_results, indent=2))
            print(f"[stage3:{args.role}] {arm_name}: " + json.dumps(res["waves"], sort_keys=True), flush=True)

        update_status(
            f"stage3_{args.role}",
            {
                "status": "done",
                "stray_hits": stray_gate["stray_hits"],
                "runnable_on_count": stray_gate["runnable_on_count"],
                "arms_probed": list(probe_results.keys()),
            },
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
