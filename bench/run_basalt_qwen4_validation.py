"""Turnkey paired live GPU & CPU dry-run validation harness for Qwen4-35B-A3B on Basalt NVFP4 (no LoRA).

Compares two paired arms at matched `--inference-seed` without harness LoRA and with LoopCD OFF:
  - `base_basalt`: single-call Basalt NVFP4 (`/v1/chat/completions`, Qwen4 sampling T=0.6/top_p=0.95/top_k=20,
    `reasoning_effort="xhigh"`, `max_tokens=45120` code / `57344` math/reasoning).
  - `cortheon`: Cortheon `FlashForge` (or `--cortheon-proxy-url`), logging route decisions, gate reasons,
    bypasses/escalations, token/reasoning/cache counts, and Basalt Prometheus DFlash2/prefix-cache metrics.

Zero-GPU CPU check:
    python -m bench.run_basalt_qwen4_validation --dry-run-plan --verify-oracles
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import statistics
import time
from typing import Any, Optional, Sequence
from urllib.parse import urlparse

import httpx

from flash_forge.aime import extract_prose_candidate, grade_aime
from flash_forge.client import split_inline_think, strip_loopcd_fields
from flash_forge.engine import FlashForge, ForgeConfig
from flash_forge.hardware import ScalingCurve, probe_live_scaling
from flash_forge.sandbox import check_syntax, extract_python_code, run_python

try:
    from bench.stats import format_p_value, mcnemar_exact_p, paired_contingency, wilson_ci
except ImportError:  # pragma: no cover
    from .stats import format_p_value, mcnemar_exact_p, paired_contingency, wilson_ci


DEFAULT_PACKS_DIR = Path(os.environ.get("BETTER_EVALS_PACKS_DIR", "bench/datasets/packs"))
PROM_METRICS_KEYS: tuple[str, ...] = (
    "basalt_draft_tokens_total",
    "basalt_draft_tokens_accepted_total",
    "basalt_prefix_cache_hit_tokens_total",
    "basalt_prefix_cache_query_tokens_total",
    "basalt_engine_decode_tokens_total",
    "basalt_engine_decode_busy_seconds_total",
    "basalt_engine_prefill_tokens_total",
    "basalt_engine_prefill_busy_seconds_total",
)
_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)


@dataclass
class ValidationItem:
    id: str
    suite: str
    area: str
    difficulty: int
    system_prompt: str
    turns: list[str]
    grader: dict[str, Any]
    oracle_answer: str = ""
    source_pack: str = ""


def _root_url_from_v1(base_url: str) -> str:
    url = base_url.rstrip("/")
    return url[:-3] if url.endswith("/v1") else url


def _is_loopback(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    return host in {"127.0.0.1", "localhost", "::1"}


def parse_prometheus_text(text: str) -> dict[str, float]:
    """Sum Basalt metric families (handles optional label sets) from Prometheus exposition text."""
    totals: dict[str, float] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 2:
            continue
        metric_name = parts[0].split("{", 1)[0]
        if metric_name not in PROM_METRICS_KEYS:
            continue
        try:
            val = float(parts[1])
        except ValueError:
            continue
        totals[metric_name] = totals.get(metric_name, 0.0) + val
    return totals


def diff_prometheus_metrics(before: dict[str, float], after: dict[str, float]) -> dict[str, Optional[float]]:
    """Compute counter deltas and derived DFlash2 / prefix-cache / throughput rates."""
    if not before or not after:
        return {}
    deltas: dict[str, float] = {}
    for key in PROM_METRICS_KEYS:
        if key in before and key in after:
            deltas[key] = max(0.0, after[key] - before[key])
    draft = deltas.get("basalt_draft_tokens_total", 0.0)
    accepted = deltas.get("basalt_draft_tokens_accepted_total", 0.0)
    queries = deltas.get("basalt_prefix_cache_query_tokens_total", 0.0)
    hits = deltas.get("basalt_prefix_cache_hit_tokens_total", 0.0)
    dec_tok = deltas.get("basalt_engine_decode_tokens_total", 0.0)
    dec_s = deltas.get("basalt_engine_decode_busy_seconds_total", 0.0)
    pre_tok = deltas.get("basalt_engine_prefill_tokens_total", 0.0)
    pre_s = deltas.get("basalt_engine_prefill_busy_seconds_total", 0.0)
    return {
        **deltas,
        "draft_accept_rate": (accepted / draft) if draft > 0 else None,
        "prefix_cache_hit_rate": (hits / queries) if queries > 0 else None,
        "decode_tok_s": (dec_tok / dec_s) if dec_s > 0 else None,
        "prefill_tok_s": (pre_tok / pre_s) if pre_s > 0 else None,
    }


async def scrape_prometheus_metrics(client: httpx.AsyncClient, base_url: str) -> dict[str, float]:
    """Fetch Basalt Prometheus metrics if exposed (returns `{}` when absent)."""
    root = _root_url_from_v1(base_url)
    for path in ("/metrics?format=prometheus", "/metrics"):
        try:
            r = await client.get(f"{root}{path}")
            if r.status_code == 200 and "basalt_" in r.text:
                return parse_prometheus_text(r.text)
        except Exception:
            continue
    return {}


def _extract_json_block(text: str) -> str:
    """Python port of `better-evals/src/core/json_util.cpp` `extract_json_block`."""
    trimmed = text.strip()
    if not trimmed:
        return ""
    if trimmed[0] in "{[":
        try:
            parsed = json.loads(trimmed)
            if isinstance(parsed, (dict, list)):
                return trimmed
        except Exception:
            pass
    blocks = list(_FENCE_RE.finditer(text))
    for m in reversed(blocks):
        lang = m.group(1).strip().lower()
        body = m.group(2).strip()
        if lang in ("json", ""):
            try:
                parsed = json.loads(body)
                if isinstance(parsed, (dict, list)):
                    return body
            except Exception:
                pass
    best = ""
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch not in "{[":
            continue
        try:
            obj, end = decoder.raw_decode(text[idx:])
            if isinstance(obj, (dict, list)):
                best = text[idx : idx + end]
        except Exception:
            continue
    return best


def _extract_code_block_be(text: str, lang: str = "python") -> str:
    """Match `better-evals` `extract_code_block` preference for longest fenced `python` block."""
    matches = list(_FENCE_RE.finditer(text))
    if matches:
        target = lang.lower()
        matching = [m.group(2) for m in matches if m.group(1).strip().lower() in (target, "py")]
        if matching:
            return max(matching, key=len).strip()
        untyped = [m.group(2) for m in matches if not m.group(1).strip()]
        if untyped:
            return max(untyped, key=len).strip()
        return max((m.group(2) for m in matches), key=len).strip()
    return extract_python_code(text) or ""


def _json_strict_equal(a: Any, b: Any) -> bool:
    """Type-strict JSON equality (avoids Python `True == 1`)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_strict_equal(a[k], b[k]) for k in a)
    return a == b


def grade_better_evals_item(item: ValidationItem, response_text: str) -> tuple[bool, str]:
    """Grade one `better-evals` verified-pack item using exact `custom_pack_suite.cpp` semantics."""
    g = item.grader
    gtype = str(g.get("type") or "exact")

    if gtype == "exact":
        cs = bool(g.get("case_sensitive", False))
        got = response_text.strip()
        exp = str(g.get("expected", item.oracle_answer)).strip()
        if not cs:
            got = got.lower()
            exp = exp.lower()
        ok = got == exp
        return ok, ("Exact match" if ok else f"Expected {exp!r}, got {got[:80]!r}")

    if gtype == "regex":
        pat = str(g.get("pattern", ""))
        ok = bool(re.search(pat, response_text))
        return ok, ("Matched regex" if ok else f"Regex {pat!r} not found")

    if gtype == "numeric":
        exp = float(g.get("expected", 0.0))
        tol = float(g.get("tolerance", 1e-6))
        nums = _NUM_RE.findall(response_text)
        last_val: Optional[float] = None
        for token in nums:
            try:
                last_val = float(token)
            except ValueError:
                pass
        if last_val is None or math.isnan(last_val):
            return False, "FormatError: no numeric value found"
        ok = abs(last_val - exp) <= tol
        return ok, f"Numeric got={last_val} expected={exp} tol={tol}"

    if gtype == "json_fields":
        jb = _extract_json_block(response_text)
        if not jb:
            return False, "FormatError: no JSON object found"
        try:
            got = json.loads(jb)
        except Exception as exc:
            return False, f"FormatError: invalid JSON ({exc})"
        if not isinstance(got, dict):
            return False, "FormatError: JSON value is not an object"
        exp_fields = g.get("expected_fields") or {}
        allow_extra = bool(g.get("allow_extra_keys", False))
        matched = sum(1 for k, v in exp_fields.items() if k in got and _json_strict_equal(got[k], v))
        extra = 0 if allow_extra else sum(1 for k in got if k not in exp_fields)
        total = len(exp_fields)
        ok = total > 0 and matched == total and extra == 0
        detail = f"Matched {matched}/{total} JSON fields" + (f", {extra} extra keys" if extra else "")
        return ok, detail

    if gtype == "python_tests":
        code = _extract_code_block_be(response_text, "python")
        if not code:
            return False, "FormatError: no Python code block found"
        if syn := check_syntax(code):
            return False, f"SyntaxError: {syn}"
        fn_name = str(g.get("function_name", "solve"))
        tests_json = json.dumps(g.get("tests", []))
        harness = (
            "import json\n"
            "import solution\n"
            f"fn = getattr(solution, {fn_name!r})\n"
            "TESTS = json.loads(open('_tests.json', encoding='utf-8').read())\n"
            "passed = 0\n"
            "for c in TESTS:\n"
            "    if fn(*c['args']) == c['expected']:\n"
            "        passed += 1\n"
            "print(json.dumps({'passed': passed, 'total': len(TESTS)}))\n"
        )
        res = run_python(
            code=harness,
            timeout_s=10.0,
            extra_files={"solution.py": code, "_tests.json": tests_json},
        )
        if res.timed_out:
            return False, "Timeout: python_tests timed out"
        if not res.ok:
            err_tail = (res.stderr or res.stdout).strip().splitlines()[-1:] or ["runtime error"]
            return False, f"RuntimeError: {err_tail[0][:160]}"
        jb = _extract_json_block(res.stdout)
        try:
            out = json.loads(jb)
            p, tot = int(out["passed"]), max(1, int(out["total"]))
            return p == tot, f"Passed {p}/{tot} pack Python tests"
        except Exception:
            return False, f"RuntimeError: malformed test output {res.stdout[:120]!r}"

    return False, f"Unsupported grader type: {gtype}"


def load_better_evals_coding(
    packs_dir: Path,
    *,
    min_difficulty: int = 4,
    limit: Optional[int] = 30,
    pack_filter: Optional[Sequence[str]] = None,
) -> list[ValidationItem]:
    items: list[ValidationItem] = []
    allowed = {p.strip() for p in pack_filter} if pack_filter else None
    for path in sorted(packs_dir.glob("coding_*.jsonl")):
        if allowed and path.stem not in allowed:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row.get("difficulty", 0)) < min_difficulty:
                continue
            grader = row.get("grader") or {}
            if grader.get("type") != "python_tests":
                continue
            items.append(
                ValidationItem(
                    id=str(row["id"]),
                    suite="better_evals_coding",
                    area="coding",
                    difficulty=int(row.get("difficulty", 0)),
                    system_prompt=str(row.get("system_prompt") or ""),
                    turns=[str(t) for t in row.get("turns") or []],
                    grader=grader,
                    oracle_answer=str(row.get("oracle_answer") or ""),
                    source_pack=path.name,
                )
            )
    if limit is not None and limit > 0:
        return items[:limit]
    return items


def load_better_evals_reasoning(
    packs_dir: Path,
    *,
    min_difficulty: int = 3,
    limit: Optional[int] = 30,
    allowed_graders: Sequence[str] = ("numeric", "exact", "json_fields"),
    pack_filter: Optional[Sequence[str]] = None,
) -> list[ValidationItem]:
    items: list[ValidationItem] = []
    allowed_packs = {p.strip() for p in pack_filter} if pack_filter else None
    grader_set = {g.strip() for g in allowed_graders}
    for path in sorted(packs_dir.glob("reasoning_*.jsonl")):
        if allowed_packs and path.stem not in allowed_packs:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row.get("difficulty", 0)) < min_difficulty:
                continue
            grader = row.get("grader") or {}
            if str(grader.get("type", "")) not in grader_set:
                continue
            items.append(
                ValidationItem(
                    id=str(row["id"]),
                    suite="better_evals_reasoning",
                    area="reasoning",
                    difficulty=int(row.get("difficulty", 0)),
                    system_prompt=str(row.get("system_prompt") or ""),
                    turns=[str(t) for t in row.get("turns") or []],
                    grader=grader,
                    oracle_answer=str(row.get("oracle_answer") or ""),
                    source_pack=path.name,
                )
            )
    if limit is not None and limit > 0:
        return items[:limit]
    return items


def _resolve_optional_path(explicit: Optional[str], candidates: Sequence[Path]) -> Optional[Path]:
    if explicit:
        p = Path(explicit).expanduser()
        return p if p.exists() else None
    for cand in candidates:
        c = cand.expanduser()
        if c.exists():
            return c
    return None


def load_aime26_items(path: Path) -> list[ValidationItem]:
    items: list[ValidationItem] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        pid = str(row.get("id") or row.get("pid") or idx)
        prompt = str(row.get("prompt") or row.get("problem") or "")
        ans = str(row.get("answer") or row.get("expected") or "")
        items.append(
            ValidationItem(
                id=pid,
                suite="aime26",
                area="math",
                difficulty=5,
                system_prompt="",
                turns=[prompt],
                grader={"type": "aime", "answer": ans},
                oracle_answer=ans,
                source_pack=path.name,
            )
        )
    return items


def load_lcb_hard_items(path: Path, *, limit: Optional[int] = None) -> list[ValidationItem]:
    from bench.run_livecodebench import load_lcb_dataset

    raw_items = load_lcb_dataset(path)
    out: list[ValidationItem] = []
    for it in raw_items:
        prompt = str(it["prompt"])
        out.append(
            ValidationItem(
                id=str(it["pid"]),
                suite="lcb_hard",
                area="coding",
                difficulty=5,
                system_prompt="",
                turns=[prompt],
                grader={"type": "lcb", "cases": it["cases"], "starter_code": it.get("starter_code", "")},
                source_pack=path.name,
            )
        )
    return out[:limit] if (limit is not None and limit > 0) else out


def grade_item(item: ValidationItem, response_text: str) -> tuple[bool, str]:
    gtype = str(item.grader.get("type") or "")
    if gtype == "aime":
        return grade_aime(extract_prose_candidate(response_text), str(item.grader.get("answer", "")))
    if gtype == "lcb":
        from bench.run_livecodebench import grade_livecodebench

        code = extract_python_code(response_text)
        if not code:
            return False, "No Python code block extracted"
        return grade_livecodebench(code, item.grader.get("cases", []))
    return grade_better_evals_item(item, response_text)


def verify_oracles(items: Sequence[ValidationItem]) -> tuple[int, int, list[tuple[str, str]]]:
    """Run main-thread grader verification over `oracle_answer`s (CPU-only self-check)."""
    passed = 0
    failures: list[tuple[str, str]] = []
    for item in items:
        if not item.oracle_answer:
            continue
        ok, detail = grade_item(item, item.oracle_answer)
        if ok:
            passed += 1
        else:
            failures.append((item.id, detail))
    total = sum(1 for it in items if it.oracle_answer)
    return passed, total, failures


def _format_prompt_for_forge(item: ValidationItem) -> str:
    parts: list[str] = []
    if item.system_prompt.strip():
        parts.append(item.system_prompt.strip())
    parts.extend(t.strip() for t in item.turns if t.strip())
    return "\n\n".join(parts)


async def run_preflight(
    url: str,
    *,
    api_key: Optional[str] = None,
    basalt_answer_room: Optional[str] = None,
    basalt_prompt_cache_root: int = 128,
    inference_seed: int = 42,
    run_scaling_probe: bool = False,
    num_streams: int = 4,
    gate_confidence: float = 0.60,
    gate_margin: float = 0.35,
) -> dict[str, Any]:
    """Gate-0 CPU/live server check: `/models`, `/props`, `/metrics`, router logprobs, cache root & budget probe."""
    from flash_forge.client import CallSpec, TensorFoldClient
    from flash_forge.hardware import build_parallelism_policy
    from flash_forge.router import route_task

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    client = TensorFoldClient(
        base_url=url,
        api_key=api_key,
        timeout_s=120.0,
        max_parallel=4,
        loopcd_enabled=False,
        basalt_answer_room=basalt_answer_room,
    )
    await client.probe()
    caps = client.caps
    root = _root_url_from_v1(url)
    props_ok = False
    props_basalt: Any = None
    prom_keys: list[str] = []
    async with httpx.AsyncClient(headers=headers, timeout=15.0, trust_env=not _is_loopback(url)) as http:
        try:
            pr = await http.get(f"{root}/props")
            if pr.status_code == 200:
                props_ok = True
                props_basalt = pr.json().get("basalt")
        except Exception:
            pass
        prom_snap = await scrape_prometheus_metrics(http, url)
        prom_keys = sorted(prom_snap.keys())

    # Real router_task() probe verifying logprobs/choice/margin calibration end-to-end
    route_dec = await route_task(
        client,
        "Implement a Python 3 function add(a, b) that returns their sum with full edge-case handling.",
        gate_min_confidence=gate_confidence,
        gate_min_margin=gate_margin,
    )
    long_code_prompt = (
        "Solve the following competitive programming problem in Python 3.\n"
        "Read from standard input and write the exact answer to standard output.\n\n"
        + ("Given an array A of N integers and Q range queries over connected tree components modulo 998244353. " * 22)
        + "\nCompute the exact sum over all valid subsets modulo 998244353.\n\n"
        "Output ONLY one complete, self-contained Python 3 code block."
    )
    long_code_dec = await route_task(
        client,
        long_code_prompt,
        gate_min_confidence=gate_confidence,
        gate_min_margin=gate_margin,
    )
    # Short thinking budget probe matching Qwen4 Basalt --answer-room safety
    budget_res = await client.complete(
        CallSpec(
            messages=[{"role": "user", "content": "What is 19 * 23? Reply with the integer."}],
            tag="gate0_budget_probe",
            max_tokens=1024,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            min_p=0.0,
            seed=inference_seed,
            enable_thinking=True,
            thinking_budget=256,
            loop_guard=False,
        )
    )
    prefix_prompt = (
        "Gate-0 prefix cache reuse check:\n"
        + ("Invariant verification in a deterministic systems test harness ensures reproducible outputs. " * 15)
        + "\nReply with OK."
    )
    pc_spec1 = CallSpec(
        messages=[{"role": "user", "content": prefix_prompt}],
        tag="gate0_prefix_pass1",
        max_tokens=16,
        temperature=0.0,
        seed=inference_seed,
        enable_thinking=False,
        loop_guard=False,
    )
    pc1 = await client.complete(pc_spec1)
    pc_spec2 = CallSpec(
        messages=[
            {"role": "user", "content": prefix_prompt},
            {"role": "assistant", "content": pc1.content or "OK"},
            {"role": "user", "content": "Confirm OK."},
        ],
        tag="gate0_prefix_pass2",
        max_tokens=16,
        temperature=0.0,
        seed=inference_seed,
        enable_thinking=False,
        loop_guard=False,
    )
    pc2 = await client.complete(pc_spec2)
    shared_sys_body = (
        "You are a precision verification engine running inside a deterministic sandbox.\n"
        "Follow exact invariants across parallel streams.\n\nPROBLEM:\n"
        + ("Compute the exact count of valid integer tuples modulo 1000000007 obeying all boundary inequalities. " * 14)
    )
    ss1 = await client.complete(
        CallSpec(
            messages=[
                {"role": "system", "content": shared_sys_body},
                {"role": "user", "content": "Stream 1: write a short verification check and reply OK."},
            ],
            tag="gate0_shared_sys_pass1",
            max_tokens=16,
            temperature=0.0,
            seed=inference_seed,
            enable_thinking=False,
            loop_guard=False,
        )
    )
    ss2 = await client.complete(
        CallSpec(
            messages=[
                {"role": "system", "content": shared_sys_body},
                {"role": "user", "content": "Stream 2: verify independently via modular DP and reply OK."},
            ],
            tag="gate0_shared_sys_pass2",
            max_tokens=16,
            temperature=0.0,
            seed=inference_seed + 1,
            enable_thinking=False,
            loop_guard=False,
        )
    )
    warm_sys = "You are a precision verification engine running inside a deterministic sandbox."
    warm_prob = (
        "PROBLEM:\n"
        + ("Compute the exact count of valid integer tuples modulo 1000000007 obeying all boundary inequalities. " * 14)
    )
    wf1 = await client.complete(
        CallSpec(
            messages=[{"role": "system", "content": warm_sys}, {"role": "user", "content": warm_prob}],
            tag="gate0_warm_fanout_pass1",
            max_tokens=1,
            temperature=0.0,
            seed=inference_seed,
            enable_thinking=True,
            thinking_budget=0,
            reasoning_effort="high",
            loop_guard=False,
        )
    )
    wf2 = await client.complete(
        CallSpec(
            messages=[
                {"role": "system", "content": warm_sys},
                {"role": "user", "content": warm_prob},
                {"role": "assistant", "content": "Understood."},
                {"role": "user", "content": "PROTOCOL (stream_1): reply OK."},
            ],
            tag="gate0_warm_fanout_pass2",
            max_tokens=16,
            temperature=0.0,
            seed=inference_seed + 2,
            enable_thinking=True,
            thinking_budget=0,
            reasoning_effort="high",
            loop_guard=False,
        )
    )
    scaling_info: Optional[dict[str, Any]] = None
    if run_scaling_probe:
        sc = await probe_live_scaling(client, tokens_per_stream=128)
        if sc is not None:
            pol = build_parallelism_policy("single_gpu", num_streams=num_streams, scaling=sc)
            scaling_info = {
                "c1_tok_s": sc.c1_tok_s,
                "c2_tok_s": sc.c2_tok_s,
                "c4_tok_s": sc.c4_tok_s,
                "speedup_c2": sc.speedup_c2,
                "speedup_c4": sc.speedup_c4,
                "code_without_oracle_escalate": pol.code_without_oracle_escalate,
                "code_streams": pol.code_streams,
            }
    await client.close()
    return {
        "model_id": caps.model_id,
        "is_basalt": getattr(client, "_is_basalt", False),
        "basalt_answer_room_detected": getattr(client, "_basalt_answer_room", None),
        "basalt_prompt_cache_root": int(basalt_prompt_cache_root),
        "context_length": caps.context_length,
        "supported_efforts": caps.supported_efforts,
        "logprobs_cap": caps.logprobs,
        "props_ok": props_ok,
        "props_basalt": props_basalt,
        "prometheus_keys": prom_keys,
        "router_probe": {
            "ok": route_dec.gate_reason != "router_error_fallback_direct",
            "mode": route_dec.mode,
            "proposed_mode": route_dec.proposed_mode,
            "escalated": route_dec.escalated,
            "gate_reason": route_dec.gate_reason,
            "confidence": route_dec.confidence,
            "margin": route_dec.margin,
        },
        "long_code_router_probe": {
            "ok": long_code_dec.gate_reason != "router_error_fallback_direct",
            "mode": long_code_dec.mode,
            "proposed_mode": long_code_dec.proposed_mode,
            "escalated": long_code_dec.escalated,
            "gate_reason": long_code_dec.gate_reason,
            "confidence": long_code_dec.confidence,
            "margin": long_code_dec.margin,
        },
        "budget_probe": {
            "ok": budget_res.ok,
            "finish_reason": budget_res.finish_reason,
            "reasoning_tokens": budget_res.reasoning_tokens,
            "completion_tokens": budget_res.completion_tokens,
            "error": budget_res.raw_error,
        },
        "prefix_cache_probe": {
            "pass1_ok": pc1.ok,
            "pass2_ok": pc2.ok,
            "pass1_prompt_tokens": pc1.prompt_tokens,
            "pass2_prompt_tokens": pc2.prompt_tokens,
            "pass1_cached_tokens": pc1.cached_tokens,
            "pass2_cached_tokens": pc2.cached_tokens,
            "pass1_wall_s": round(pc1.latency_s, 3),
            "pass2_wall_s": round(pc2.latency_s, 3),
        },
        "shared_sys_prefix_probe": {
            "pass1_ok": ss1.ok,
            "pass2_ok": ss2.ok,
            "pass1_prompt_tokens": ss1.prompt_tokens,
            "pass2_prompt_tokens": ss2.prompt_tokens,
            "pass1_cached_tokens": ss1.cached_tokens,
            "pass2_cached_tokens": ss2.cached_tokens,
            "pass2_hit_ratio": round(ss2.cached_tokens / ss2.prompt_tokens, 4) if ss2.prompt_tokens > 0 else 0.0,
            "pass1_wall_s": round(ss1.latency_s, 3),
            "pass2_wall_s": round(ss2.latency_s, 3),
        },
        "warm_fanout_prefix_probe": {
            "pass1_ok": wf1.ok,
            "pass2_ok": wf2.ok,
            "pass1_prompt_tokens": wf1.prompt_tokens,
            "pass2_prompt_tokens": wf2.prompt_tokens,
            "pass1_cached_tokens": wf1.cached_tokens,
            "pass2_cached_tokens": wf2.cached_tokens,
            "pass2_hit_ratio": round(wf2.cached_tokens / wf2.prompt_tokens, 4) if wf2.prompt_tokens > 0 else 0.0,
            "pass1_wall_s": round(wf1.latency_s, 3),
            "pass2_wall_s": round(wf2.latency_s, 3),
        },
        "scaling": scaling_info,
    }


async def _run_base_basalt_item(
    http: httpx.AsyncClient,
    *,
    url: str,
    model_id: str,
    item: ValidationItem,
    inference_seed: int,
    pass_reasoning_history: bool,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    if item.system_prompt.strip():
        messages.append({"role": "system", "content": item.system_prompt.strip()})

    max_tokens = 45120 if item.area == "coding" else 57344
    t0 = time.perf_counter()
    prompt_tok = comp_tok = reason_tok = cached_tok = calls = 0
    final_content = ""
    err: Optional[str] = None
    finish_reason = ""

    for turn_idx, turn_text in enumerate(item.turns):
        messages.append({"role": "user", "content": turn_text})
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "seed": inference_seed + turn_idx,
            "reasoning_effort": "xhigh",
            "chat_template_kwargs": {
                "enable_thinking": True,
                **({"preserve_reasoning": True} if pass_reasoning_history and len(item.turns) > 1 else {}),
            },
        }
        strip_loopcd_fields(payload)
        try:
            resp = await http.post(f"{url.rstrip('/')}/chat/completions", json=payload)
            calls += 1
            if resp.status_code != 200:
                err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                break
            data = resp.json()
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            break

        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        finish_reason = str(choice.get("finish_reason") or "stop")
        raw_content = str(msg.get("content") or "")
        raw_reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        final_content, final_reasoning = split_inline_think(raw_content, raw_reasoning, finish_reason)

        usage = data.get("usage") or {}
        prompt_tok += int(usage.get("prompt_tokens") or 0)
        comp_tok += int(usage.get("completion_tokens") or 0)
        cached_tok += int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        reason_tok += int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)

        asst_msg: dict[str, Any] = {"role": "assistant", "content": final_content}
        if pass_reasoning_history and final_reasoning:
            asst_msg["reasoning_content"] = final_reasoning
        messages.append(asst_msg)

    wall_s = time.perf_counter() - t0
    if err:
        passed, detail = False, err
    else:
        passed, detail = await asyncio.to_thread(grade_item, item, final_content)
    return {
        "id": item.id,
        "suite": item.suite,
        "arm": "base_basalt",
        "difficulty": item.difficulty,
        "source_pack": item.source_pack,
        "passed": bool(passed),
        "detail": detail,
        "error": err,
        "finish_reason": finish_reason,
        "mode": "base_basalt",
        "proposed_mode": None,
        "escalated": False,
        "gate_reason": None,
        "confidence": None,
        "margin": None,
        "fallback_used": False,
        "wall_s": round(wall_s, 3),
        "stats": {
            "calls": calls,
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "reasoning_tokens": reason_tok,
            "cached_tokens": cached_tok,
            "total_tokens": prompt_tok + comp_tok,
        },
    }


async def _run_cortheon_item(
    *,
    forge: Optional[FlashForge],
    proxy_http: Optional[httpx.AsyncClient],
    proxy_url: Optional[str],
    item: ValidationItem,
    inference_seed: int,
) -> dict[str, Any]:
    prompt = _format_prompt_for_forge(item)
    t0 = time.perf_counter()
    if proxy_http is not None and proxy_url is not None:
        payload = {
            "model": "cortheon",
            "messages": [{"role": "user", "content": prompt}],
            "seed": inference_seed,
        }
        try:
            resp = await proxy_http.post(f"{proxy_url.rstrip('/')}/chat/completions", json=payload)
            wall_s = time.perf_counter() - t0
            if resp.status_code != 200:
                return {
                    "id": item.id,
                    "suite": item.suite,
                    "arm": "cortheon",
                    "difficulty": item.difficulty,
                    "source_pack": item.source_pack,
                    "passed": False,
                    "detail": f"HTTP {resp.status_code}",
                    "error": f"HTTP {resp.status_code}: {resp.text[:300]}",
                    "wall_s": round(wall_s, 3),
                    "stats": {"calls": 1, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "cached_tokens": 0, "total_tokens": 0},
                }
            data = resp.json()
            reply = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            meta = data.get("x_flash_forge") or {}
            usage = data.get("usage") or {}
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            rt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            cat = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            passed, detail = await asyncio.to_thread(grade_item, item, reply)
            mode = str(resp.headers.get("X-Cortheon-Route") or meta.get("mode") or "direct")
            gate_reason = str(resp.headers.get("X-Cortheon-Gate-Reason") or meta.get("route_gate_reason") or "")
            return {
                "id": item.id,
                "suite": item.suite,
                "arm": "cortheon",
                "difficulty": item.difficulty,
                "source_pack": item.source_pack,
                "passed": bool(passed),
                "detail": detail,
                "error": None,
                "mode": mode,
                "proposed_mode": meta.get("route_proposed_mode"),
                "escalated": bool(meta.get("route_escalated", mode in ("code", "reason", "think", "lean"))),
                "gate_reason": gate_reason,
                "confidence": meta.get("route_confidence"),
                "margin": meta.get("route_margin"),
                "fallback_used": bool(meta.get("fallback_used", False)),
                "wall_s": round(wall_s, 3),
                "stats": {
                    "calls": int(meta.get("calls", 1) or 1),
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "reasoning_tokens": rt,
                    "cached_tokens": cat,
                    "total_tokens": pt + ct,
                },
            }
        except Exception as exc:
            wall_s = time.perf_counter() - t0
            return {
                "id": item.id,
                "suite": item.suite,
                "arm": "cortheon",
                "difficulty": item.difficulty,
                "source_pack": item.source_pack,
                "passed": False,
                "detail": str(exc),
                "error": f"{type(exc).__name__}: {exc}",
                "wall_s": round(wall_s, 3),
                "stats": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "cached_tokens": 0, "total_tokens": 0},
            }

    assert forge is not None
    try:
        res = await forge.solve(prompt, learn=False, seed=inference_seed)
        err = res.error
        reply = res.answer or ""
        grade_text = (
            f"```python\n{res.code}\n```"
            if (item.grader.get("type") == "lcb" and getattr(res, "code", None))
            else reply
        )
        if err:
            passed, detail = False, str(err)
        else:
            passed, detail = await asyncio.to_thread(grade_item, item, grade_text)
        dec = res.route_decision
        st = dict(res.token_stats or {})
        pt = int(st.get("prompt_tokens", 0))
        ct = int(st.get("completion_tokens", 0))
        return {
            "id": item.id,
            "suite": item.suite,
            "arm": "cortheon",
            "difficulty": item.difficulty,
            "source_pack": item.source_pack,
            "passed": bool(passed),
            "detail": detail,
            "error": err,
            "mode": res.mode,
            "proposed_mode": getattr(dec, "proposed_mode", None),
            "escalated": bool(getattr(dec, "escalated", False)),
            "gate_reason": getattr(dec, "gate_reason", None),
            "confidence": getattr(dec, "confidence", None),
            "margin": getattr(dec, "margin", None),
            "fallback_used": bool(res.fallback_used),
            "wall_s": round(float(res.wall_s), 3),
            "stats": {
                "calls": int(st.get("calls", 0)),
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "reasoning_tokens": int(st.get("reasoning_tokens", 0)),
                "cached_tokens": int(st.get("cached_tokens", 0)),
                "total_tokens": pt + ct,
            },
        }
    except Exception as exc:
        wall_s = time.perf_counter() - t0
        return {
            "id": item.id,
            "suite": item.suite,
            "arm": "cortheon",
            "difficulty": item.difficulty,
            "source_pack": item.source_pack,
            "passed": False,
            "detail": f"{type(exc).__name__}: {exc}",
            "error": f"{type(exc).__name__}: {exc}",
            "mode": "error",
            "proposed_mode": None,
            "escalated": False,
            "gate_reason": "exception",
            "confidence": None,
            "margin": None,
            "fallback_used": False,
            "wall_s": round(wall_s, 3),
            "stats": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "cached_tokens": 0, "total_tokens": 0},
        }


def _load_existing_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows[str(row["id"])] = row
    return rows


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _distribution_stats(vals: list[float]) -> dict[str, Optional[float]]:
    if not vals:
        return {"count": 0, "min": None, "median": None, "max": None}
    return {
        "count": len(vals),
        "min": round(min(vals), 4),
        "median": round(statistics.median(vals), 4),
        "max": round(max(vals), 4),
    }


def summarize_paired_suite(
    suite: str,
    base_rows: list[dict[str, Any]],
    cortheon_rows: list[dict[str, Any]],
    prom_deltas: Optional[dict[str, Any]] = None,
    arm_meta: Optional[dict[str, dict[str, Any]]] = None,
) -> dict[str, Any]:
    b_map = {str(r["id"]): bool(r["passed"]) for r in base_rows}
    c_map = {str(r["id"]): bool(r["passed"]) for r in cortheon_rows}
    shared_ids = sorted(set(b_map) & set(c_map))
    b_shared = {pid: b_map[pid] for pid in shared_ids}
    c_shared = {pid: c_map[pid] for pid in shared_ids}
    ct = paired_contingency(b_shared, c_shared)
    n = ct["n"]
    bp = ct["baseline_passed"]
    cp = ct["treatment_passed"]
    p_val = mcnemar_exact_p(ct["n01"], ct["n10"]) if n > 0 else 1.0
    n01_ids = [pid for pid in shared_ids if (not b_shared[pid]) and c_shared[pid]]
    n10_ids = [pid for pid in shared_ids if b_shared[pid] and (not c_shared[pid])]

    def _agg(rows: list[dict[str, Any]], meta: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        cnt = len(rows)
        meta_dict = dict(meta or {})
        if cnt == 0:
            return {
                "n": 0,
                "passed": 0,
                "acc": 0.0,
                "avg_wall_s": 0.0,
                "total_tokens": 0,
                "reasoning_tokens": 0,
                "cached_tokens": 0,
                **meta_dict,
            }
        passed_cnt = sum(1 for r in rows if r.get("passed"))
        walls = [float(r.get("wall_s") or 0.0) for r in rows]
        confs = [float(r["confidence"]) for r in rows if isinstance(r.get("confidence"), (int, float))]
        margins = [float(r["margin"]) for r in rows if isinstance(r.get("margin"), (int, float))]
        tot_tok = sum(int((r.get("stats") or {}).get("total_tokens", 0)) for r in rows)
        reas_tok = sum(int((r.get("stats") or {}).get("reasoning_tokens", 0)) for r in rows)
        cached_tok = sum(int((r.get("stats") or {}).get("cached_tokens", 0)) for r in rows)
        prompt_tok = sum(int((r.get("stats") or {}).get("prompt_tokens", 0)) for r in rows)
        error_cnt = sum(1 for r in rows if r.get("error"))
        gate_counts: dict[str, int] = {}
        mode_counts: dict[str, int] = {}
        escalated_cnt = 0
        fallback_cnt = 0
        under_esc_ids: list[str] = []
        for r in rows:
            m = str(r.get("mode") or "")
            mode_counts[m] = mode_counts.get(m, 0) + 1
            gr = str(r.get("gate_reason") or "")
            if gr:
                gate_counts[gr] = gate_counts.get(gr, 0) + 1
            if r.get("escalated"):
                escalated_cnt += 1
            elif (not r.get("passed")) and r.get("proposed_mode") in ("reason", "code", "think"):
                under_esc_ids.append(str(r["id"]))
            if r.get("fallback_used"):
                fallback_cnt += 1
        return {
            "n": cnt,
            "passed": passed_cnt,
            "acc": passed_cnt / cnt,
            "wilson_ci_95": list(wilson_ci(passed_cnt, cnt)),
            "avg_wall_s": round(sum(walls) / cnt, 3),
            "sum_wall_s": round(sum(walls), 3),
            "prompt_tokens": prompt_tok,
            "cached_tokens": cached_tok,
            "cache_hit_ratio": round(cached_tok / prompt_tok, 4) if prompt_tok > 0 else None,
            "total_tokens": tot_tok,
            "avg_total_tokens": round(tot_tok / cnt, 1),
            "reasoning_tokens": reas_tok,
            "avg_reasoning_tokens": round(reas_tok / cnt, 1),
            "error_count": error_cnt,
            "escalated_count": escalated_cnt,
            "escalation_rate": round(escalated_cnt / cnt, 4),
            "under_escalated_fail_ids": under_esc_ids,
            "fallback_count": fallback_cnt,
            "confidence_stats": _distribution_stats(confs),
            "margin_stats": _distribution_stats(margins),
            "mode_counts": mode_counts,
            "gate_reason_counts": gate_counts,
            **meta_dict,
        }

    meta_by_arm = arm_meta or {}
    return {
        "suite": suite,
        "paired_n": n,
        "n11": ct["n11"],
        "n01": ct["n01"],
        "n10": ct["n10"],
        "n00": ct["n00"],
        "n01_ids": n01_ids,
        "n10_ids": n10_ids,
        "mcnemar_p": p_val,
        "mcnemar_p_str": format_p_value(p_val),
        "base_basalt": _agg(base_rows, meta_by_arm.get("base_basalt")),
        "cortheon": _agg(cortheon_rows, meta_by_arm.get("cortheon")),
        "paired_base_ci95": list(wilson_ci(bp, n)) if n else [0.0, 0.0],
        "paired_cortheon_ci95": list(wilson_ci(cp, n)) if n else [0.0, 0.0],
        "prometheus": prom_deltas or {},
    }


def format_report_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Qwen4-35B-A3B Basalt NVFP4 (No LoRA) Paired Validation Report",
        "",
        f"- Inference seed: `{summary.get('inference_seed')}`",
        f"- Model: `{summary.get('model_id')}`",
        f"- Concurrency (base / cortheon): `{summary.get('base_concurrency', 1)}` / `{summary.get('cortheon_concurrency', 1)}`",
        "",
        "| Suite | n | Base Basalt | Cortheon | McNemar p | n01 / n10 | Avg Wall (B / C) | Suite Wall (B / C) | Avg Tokens (B / C) | Esc / Bypass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary.get("suites", []):
        b = s["base_basalt"]
        c = s["cortheon"]
        bn, cn = max(1, b["n"]), max(1, c["n"])
        byst = max(0, cn - c.get("escalated_count", 0))
        bw_suite = float(b.get("suite_wall_s") or b.get("sum_wall_s") or 0.0)
        cw_suite = float(c.get("suite_wall_s") or c.get("sum_wall_s") or 0.0)
        lines.append(
            f"| {s['suite']} | {s['paired_n']} | "
            f"{b['passed']}/{b['n']} ({100*b['passed']/bn:.1f}%) | "
            f"{c['passed']}/{c['n']} ({100*c['passed']/cn:.1f}%) | "
            f"{s['mcnemar_p_str']} | +{s['n01']} / -{s['n10']} | "
            f"{b['avg_wall_s']:.1f}s / {c['avg_wall_s']:.1f}s | "
            f"{bw_suite:.1f}s / {cw_suite:.1f}s | "
            f"{b.get('avg_total_tokens', 0):.0f} / {c.get('avg_total_tokens', 0):.0f} | "
            f"{c.get('escalated_count', 0)} / {byst} |"
        )
    pooled = summary.get("pooled")
    if pooled:
        lines.append(
            f"| **POOLED** | **{pooled['paired_n']}** | "
            f"**{pooled['n11'] + pooled['n10']}/{pooled['paired_n']}** | "
            f"**{pooled['n11'] + pooled['n01']}/{pooled['paired_n']}** | "
            f"**{format_p_value(pooled['mcnemar_p'])}** | "
            f"**+{pooled['n01']} / -{pooled['n10']}** | - | - | - | - |"
        )
    return "\n".join(lines) + "\n"


def estimate_runtime_minutes(items_by_suite: dict[str, list[ValidationItem]]) -> float:
    per_item_both_arms_min = {
        "better_evals_coding": 0.9,
        "better_evals_reasoning": 0.85,
        "aime26": 1.0,
        "lcb_hard": 1.25,
    }
    total = 2.0  # Gate-0 preflight + scaling probe
    for sname, items in items_by_suite.items():
        total += len(items) * per_item_both_arms_min.get(sname, 1.0)
    return round(total, 1)


def _load_selected_suites(args: argparse.Namespace) -> dict[str, list[ValidationItem]]:
    packs_dir = Path(args.better_evals_packs_dir)
    selected = [s.strip() for s in args.suites.split(",") if s.strip()]
    out: dict[str, list[ValidationItem]] = {}
    if "better_evals_coding" in selected:
        cfilter = [x.strip() for x in args.coding_packs.split(",")] if args.coding_packs else None
        out["better_evals_coding"] = load_better_evals_coding(
            packs_dir,
            min_difficulty=args.min_difficulty_coding,
            limit=args.limit_coding,
            pack_filter=cfilter,
        )
    if "better_evals_reasoning" in selected:
        glist = [x.strip() for x in args.reasoning_graders.split(",") if x.strip()]
        out["better_evals_reasoning"] = load_better_evals_reasoning(
            packs_dir,
            min_difficulty=args.min_difficulty_reasoning,
            limit=args.limit_reasoning,
            allowed_graders=glist,
        )
    if "aime26" in selected:
        ap = _resolve_optional_path(
            args.aime26_path,
            [Path("bench/datasets/aime26.jsonl"), Path.home() / "r2_harness" / "eval" / "data" / "aime26.jsonl"],
        )
        if ap is not None:
            out["aime26"] = load_aime26_items(ap)
    if "lcb_hard" in selected:
        lp = _resolve_optional_path(
            args.lcb_path,
            [Path("bench/datasets/lcbh.json"), Path.home() / "r2_harness" / "eval" / "data" / "lcbh.json"],
        )
        if lp is not None:
            out["lcb_hard"] = load_lcb_hard_items(lp, limit=args.limit_lcb)
    return out


def _scaling_curve_from_preflight(scaling_info: Optional[dict[str, Any]]) -> Optional[ScalingCurve]:
    """Reconstruct a ScalingCurve from preflight scaling telemetry when valid."""
    if not isinstance(scaling_info, dict):
        return None
    try:
        c1 = float(scaling_info.get("c1_tok_s") or 0.0)
        c2 = float(scaling_info.get("c2_tok_s") or 0.0)
        c4 = float(scaling_info.get("c4_tok_s") or 0.0)
    except (TypeError, ValueError):
        return None
    if c1 <= 0.0 or c2 <= 0.0 or c4 <= 0.0:
        return None
    return ScalingCurve(c1_tok_s=c1, c2_tok_s=c2, c4_tok_s=c4, source="preflight_probe")


async def _build_cortheon_forge_pool(
    base_cfg: ForgeConfig,
    *,
    concurrency: int,
    preflight_scaling: Optional[dict[str, Any]] = None,
) -> tuple[list[FlashForge], asyncio.Queue[FlashForge], Optional[dict[str, Any]]]:
    """Build a pool of FlashForge workers sharing one probed ScalingCurve sequentially.

    Avoids concurrent `probe_live_scaling()` collisions when `cortheon_concurrency > 1`.
    """
    probed_curve = _scaling_curve_from_preflight(preflight_scaling) if base_cfg.scaling_curve is None else base_cfg.scaling_curve
    shared_curve = probed_curve
    pool_policy: Optional[dict[str, Any]] = None
    forges: list[FlashForge] = []
    forge_pool: asyncio.Queue[FlashForge] = asyncio.Queue()

    for _ in range(max(1, int(concurrency or 1))):
        worker_cfg = dataclasses.replace(
            base_cfg,
            scaling_curve=shared_curve,
            auto_probe_hardware=(bool(base_cfg.auto_probe_hardware) and shared_curve is None),
        )
        ff = FlashForge(worker_cfg)
        await ff.__aenter__()
        try:
            pol = await ff.resolve_hardware_policy()
        except Exception:
            await ff.__aexit__(None, None, None)
            for prev in forges:
                await prev.__aexit__(None, None, None)
            raise
        if shared_curve is None and pol.scaling is not None:
            shared_curve = pol.scaling
        if pool_policy is None:
            pool_policy = {
                "resolved_profile": pol.profile,
                "code_without_oracle_escalate": pol.code_without_oracle_escalate,
                "code_streams": pol.code_streams,
                "scaling_source": pol.scaling.source if pol.scaling is not None else None,
                "speedup_c2": round(pol.scaling.speedup_c2, 4) if pol.scaling is not None else None,
                "speedup_c4": round(pol.scaling.speedup_c4, 4) if pol.scaling is not None else None,
            }
        forges.append(ff)
        forge_pool.put_nowait(ff)
    return forges, forge_pool, pool_policy


async def _run_async(args: argparse.Namespace) -> int:
    suites = _load_selected_suites(args)
    if args.dry_run_plan:
        est_min = estimate_runtime_minutes(suites)
        plan: dict[str, Any] = {
            "dry_run_plan": True,
            "inference_seed": args.inference_seed,
            "basalt_answer_room": args.basalt_answer_room,
            "loopcd_enabled": False,
            "suites": {k: len(v) for k, v in suites.items()},
            "estimated_wall_minutes": est_min,
            "within_3h_budget": est_min <= 180.0,
        }
        if args.verify_oracles:
            all_items = [it for v in suites.values() for it in v]
            ok_cnt, tot_cnt, fails = verify_oracles(all_items)
            plan["oracle_verification"] = {"passed": ok_cnt, "total": tot_cnt, "failures": fails}
        print(json.dumps(plan, indent=2))
        if args.verify_oracles and plan["oracle_verification"]["failures"]:
            return 2
        return 0

    preflight = await run_preflight(
        args.url,
        api_key=args.api_key,
        basalt_answer_room=args.basalt_answer_room,
        basalt_prompt_cache_root=args.basalt_prompt_cache_root,
        inference_seed=args.inference_seed,
        run_scaling_probe=args.probe_hardware,
        num_streams=args.num_streams,
        gate_confidence=args.gate_confidence,
        gate_margin=args.gate_margin,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")
    if args.preflight_only:
        print(json.dumps(preflight, indent=2))
        return 0

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    model_id = str(args.model or preflight["model_id"])
    base_conc = max(1, int(getattr(args, "base_concurrency", 1) or 1))
    cortheon_conc = max(1, int(getattr(args, "cortheon_concurrency", 1) or 1))
    forges: list[FlashForge] = []
    forge_pool: Optional[asyncio.Queue[FlashForge]] = None
    if "cortheon" in arms and not args.cortheon_proxy_url:
        cfg = ForgeConfig(
            base_url=args.url,
            model=model_id,
            api_key=args.api_key,
            num_streams=args.num_streams,
            enable_memory=False,
            code_hc2=not args.no_code_hc2,
            hardware_profile=args.hardware,
            auto_probe_hardware=args.probe_hardware,
            gate_min_confidence=args.gate_confidence,
            gate_min_margin=args.gate_margin,
            request_timeout_s=args.timeout_s,
            loopcd_enabled=False,
            basalt_answer_room=args.basalt_answer_room,
            require_secondary_confirm=args.require_secondary_confirm,
        )
        forges, forge_pool, pool_policy = await _build_cortheon_forge_pool(
            cfg,
            concurrency=cortheon_conc,
            preflight_scaling=preflight.get("scaling"),
        )
        if pool_policy is not None:
            preflight["pool_policy"] = pool_policy
            (out_dir / "preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")
            print(
                f"[cortheon-pool] workers={len(forges)} profile={pool_policy['resolved_profile']} "
                f"code_without_oracle_escalate={pool_policy['code_without_oracle_escalate']} "
                f"code_streams={pool_policy['code_streams']} source={pool_policy['scaling_source']}",
                flush=True,
            )

    suite_summaries: list[dict[str, Any]] = []
    all_n11 = all_n01 = all_n10 = all_n00 = 0

    try:
        async with httpx.AsyncClient(
            headers=headers,
            limits=httpx.Limits(max_connections=max(32, base_conc * 4), max_keepalive_connections=16),
            timeout=httpx.Timeout(args.timeout_s, connect=10.0),
            trust_env=not _is_loopback(args.url),
        ) as http:
            proxy_http: Optional[httpx.AsyncClient] = None
            if args.cortheon_proxy_url:
                proxy_http = httpx.AsyncClient(
                    headers={"Content-Type": "application/json"},
                    timeout=httpx.Timeout(args.timeout_s, connect=10.0),
                    trust_env=not _is_loopback(args.cortheon_proxy_url),
                )
            try:
                for suite_name, items in suites.items():
                    if not items:
                        continue
                    prom_by_arm: dict[str, dict[str, Any]] = {}
                    meta_by_arm: dict[str, dict[str, Any]] = {}
                    rows_by_arm: dict[str, list[dict[str, Any]]] = {"base_basalt": [], "cortheon": []}
                    for arm in arms:
                        out_path = out_dir / f"{suite_name}__{arm}.jsonl"
                        existing = _load_existing_rows(out_path) if args.resume else {}
                        if not args.resume and out_path.exists():
                            out_path.unlink()
                        prom_before = await scrape_prometheus_metrics(http, args.url)
                        arm_t0 = time.perf_counter()
                        conc = base_conc if arm == "base_basalt" else cortheon_conc
                        sem = asyncio.Semaphore(conc)
                        rows_by_id: dict[str, dict[str, Any]] = {
                            it.id: existing[it.id] for it in items if it.id in existing
                        }
                        pending_items = [it for it in items if it.id not in existing]

                        async def _run_one(item: ValidationItem) -> None:
                            async with sem:
                                if arm == "base_basalt":
                                    row = await _run_base_basalt_item(
                                        http,
                                        url=args.url,
                                        model_id=model_id,
                                        item=item,
                                        inference_seed=args.inference_seed,
                                        pass_reasoning_history=args.pass_reasoning_history,
                                    )
                                elif forge_pool is not None:
                                    worker_ff = await forge_pool.get()
                                    try:
                                        row = await _run_cortheon_item(
                                            forge=worker_ff,
                                            proxy_http=None,
                                            proxy_url=None,
                                            item=item,
                                            inference_seed=args.inference_seed,
                                        )
                                    finally:
                                        forge_pool.put_nowait(worker_ff)
                                else:
                                    row = await _run_cortheon_item(
                                        forge=None,
                                        proxy_http=proxy_http,
                                        proxy_url=args.cortheon_proxy_url,
                                        item=item,
                                        inference_seed=args.inference_seed,
                                    )
                            _append_jsonl(out_path, row)
                            rows_by_id[item.id] = row

                        if pending_items:
                            if conc <= 1:
                                for item in pending_items:
                                    await _run_one(item)
                            else:
                                await asyncio.gather(*(_run_one(item) for item in pending_items))

                        arm_wall_s = round(time.perf_counter() - arm_t0, 3)
                        prom_after = await scrape_prometheus_metrics(http, args.url)
                        prom_by_arm[arm] = diff_prometheus_metrics(prom_before, prom_after)
                        meta_by_arm[arm] = {"suite_wall_s": arm_wall_s, "outer_concurrency": conc}
                        rows_by_arm[arm] = [rows_by_id[it.id] for it in items if it.id in rows_by_id]

                    ss = summarize_paired_suite(
                        suite_name,
                        rows_by_arm.get("base_basalt", []),
                        rows_by_arm.get("cortheon", []),
                        prom_deltas=prom_by_arm,
                        arm_meta=meta_by_arm,
                    )
                    suite_summaries.append(ss)
                    all_n11 += ss["n11"]
                    all_n01 += ss["n01"]
                    all_n10 += ss["n10"]
                    all_n00 += ss["n00"]
            finally:
                if proxy_http is not None:
                    await proxy_http.aclose()
    finally:
        for ff in forges:
            await ff.__aexit__(None, None, None)

    pooled_n = all_n11 + all_n01 + all_n10 + all_n00
    summary = {
        "model_id": model_id,
        "inference_seed": args.inference_seed,
        "basalt_answer_room": args.basalt_answer_room,
        "basalt_prompt_cache_root": int(args.basalt_prompt_cache_root),
        "base_concurrency": base_conc,
        "cortheon_concurrency": cortheon_conc,
        "loopcd_enabled": False,
        "preflight": preflight,
        "suites": suite_summaries,
        "pooled": {
            "paired_n": pooled_n,
            "n11": all_n11,
            "n01": all_n01,
            "n10": all_n10,
            "n00": all_n00,
            "mcnemar_p": mcnemar_exact_p(all_n01, all_n10) if pooled_n else 1.0,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "REPORT.md").write_text(format_report_markdown(summary), encoding="utf-8")
    print(format_report_markdown(summary))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Paired Basalt NVFP4 (no LoRA) vs Cortheon validation harness for Qwen4-35B-A3B")
    p.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--cortheon-proxy-url", default=None, help="Optional Cortheon proxy /v1 URL (else runs FlashForge in-process)")
    p.add_argument("--model", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--inference-seed", type=int, default=42)
    p.add_argument("--basalt-answer-room", default="8192")
    p.add_argument("--basalt-prompt-cache-root", type=int, default=128)
    p.add_argument("--better-evals-packs-dir", default=str(DEFAULT_PACKS_DIR))
    p.add_argument("--suites", default="better_evals_coding,better_evals_reasoning")
    p.add_argument("--min-difficulty-coding", type=int, default=4)
    p.add_argument("--limit-coding", type=int, default=30)
    p.add_argument("--coding-packs", default=None, help="Optional comma-separated coding pack stems")
    p.add_argument("--min-difficulty-reasoning", type=int, default=3)
    p.add_argument("--limit-reasoning", type=int, default=30)
    p.add_argument("--reasoning-graders", default="numeric,exact,json_fields")
    p.add_argument("--aime26-path", default=None)
    p.add_argument("--lcb-path", default=None)
    p.add_argument("--limit-lcb", type=int, default=None)
    p.add_argument("--arms", default="base_basalt,cortheon")
    p.add_argument("--hardware", choices=["auto", "single_gpu", "multi_gpu", "api"], default="auto")
    p.add_argument("--num-streams", type=int, default=4)
    p.add_argument("--no-code-hc2", action="store_true")
    p.add_argument("--gate-confidence", type=float, default=0.60)
    p.add_argument("--gate-margin", type=float, default=0.35)
    p.add_argument("--require-secondary-confirm", action="store_true")
    p.add_argument("--probe-hardware", action="store_true")
    p.add_argument("--base-concurrency", type=int, default=1, help="Outer parallel requests for base_basalt arm (default: 1)")
    p.add_argument("--cortheon-concurrency", type=int, default=1, help="Outer parallel isolated FlashForge workers (default: 1)")
    p.add_argument("--pass-reasoning-history", action="store_true")
    p.add_argument("--timeout-s", type=float, default=900.0)
    p.add_argument("--out-dir", default="runs/qwen4_basalt_nolo")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--dry-run-plan", action="store_true")
    p.add_argument("--verify-oracles", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
