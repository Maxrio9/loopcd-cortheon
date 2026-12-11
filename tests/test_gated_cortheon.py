"""Offline test suite for default-direct Cortheon, calibrated router gates, and hardware-aware parallelism."""

from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest

from flash_forge.cli import main as cli_main
from flash_forge.client import CallSpec, CompletionResult, ModelCapabilities, TensorFoldClient
from flash_forge.engine import FlashForge, ForgeConfig
from flash_forge.hardware import (
    SINGLE_GPU_CONSERVATIVE_CURVE,
    SINGLE_GPU_V4_CURVE,
    ScalingCurve,
    build_parallelism_policy,
    infer_hardware_profile,
    probe_live_scaling,
)
from flash_forge.proxy import create_app
from flash_forge.router import (
    _passes_domain_eligibility,
    classify_task,
    deterministic_pre_route,
    route_task,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _format_mcq(row: dict[str, Any]) -> str:
    opts = "\n".join(f"{chr(65 + i)}. {val}" for i, val in enumerate(row["options"]))
    return f"{row['question']}\n\n{opts}\n\nAnswer with the letter of the correct option in \\boxed{{}}."


def _format_extract(row: dict[str, Any]) -> str:
    return (
        "Extract the information from the document below into a single JSON object "
        "with exactly these keys and value shapes:\n"
        + json.dumps(row["schema"], indent=1)
        + "\n\nOutput ONLY the JSON object, no commentary.\n\nDocument:\n"
        + row["text"]
    )


def _mock_tf_client(
    *,
    logprobs_supported: bool = True,
    handler: Any = None,
) -> TensorFoldClient:
    """Create a TensorFoldClient backed by an in-memory httpx.MockTransport."""

    async def _default_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {
                            "id": "inkling-mini",
                            "object": "model",
                            "owned_by": "tensorfold",
                            "context_length": 32768,
                            "capabilities": {
                                "structures": True,
                                "thinking_budget": True,
                                "reasoning": True,
                                "reasoning_optional": False,
                                "thinking_switch": True,
                                "loop_guard": True,
                                "logprobs": logprobs_supported,
                            },
                            "reasoning": {"supported_efforts": ["high", "medium", "low", "minimal"]},
                        }
                    ],
                },
            )
        assert handler is not None
        payload = json.loads(request.content.decode("utf-8"))
        return await handler(payload)

    client = TensorFoldClient(base_url="http://127.0.0.1:8080/v1", model="inkling-mini")
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(_default_handler))
    return client


def _completion_response(
    content: str,
    *,
    logprob: float = -0.05,
    top_logprobs: list[dict[str, Any]] | None = None,
) -> httpx.Response:
    choice: dict[str, Any] = {
        "index": 0,
        "message": {"role": "assistant", "content": content},
        "finish_reason": "stop",
    }
    if top_logprobs is not None:
        choice["logprobs"] = {
            "content": [
                {
                    "token": content.strip() or "direct",
                    "logprob": logprob,
                    "top_logprobs": top_logprobs,
                }
            ]
        }
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "choices": [choice],
            "usage": {"prompt_tokens": 50, "completion_tokens": 2, "total_tokens": 52},
        },
    )


def test_stage0_deterministic_guards_on_real_datasets():
    eval_env = os.environ.get("LOOPCD_EVAL_DATA")
    r2_env = os.environ.get("LOOPCD_R2_DIR")
    hc_env = os.environ.get("LOOPCD_HC_DIR")
    bench_dir = Path(__file__).resolve().parent.parent / "bench"
    if not (eval_env and r2_env and hc_env):
        pytest.skip("Real benchmark datasets not configured (set LOOPCD_EVAL_DATA/LOOPCD_R2_DIR/LOOPCD_HC_DIR)")
    eval_dir, r2_dir, hc_dir = Path(eval_env), Path(r2_env), Path(hc_env)
    if not eval_dir.exists() or not r2_dir.exists() or not hc_dir.exists():
        pytest.skip("Real benchmark datasets not present on this host")

    import sys

    sys.path[:0] = [str(hc_dir), str(bench_dir), str(r2_dir / "harness" / "eval"), str(r2_dir / "harness")]
    import run_hc
    from open_ended_bench import build_tasks as build_oe_tasks

    sp = [_format_mcq(r) for r in _load_jsonl(eval_dir / "supergpqa.jsonl")]
    me = [_format_extract(r) for r in _load_jsonl(eval_dir / "macaq_extract.jsonl")]
    ifb = _load_jsonl(eval_dir / "ifbench.jsonl")
    hmmt = [r["problem"] for r in _load_jsonl(r2_dir / "harness/eval/data/hmmt_feb26.jsonl")]
    aime = [r["problem"] for r in _load_jsonl(r2_dir / "harness/eval/data/aime26.jsonl")]
    oe = [t.prompt for t in build_oe_tasks()]
    lcbh = [r["prompt"] for r in run_hc.dataset("lcbh")]

    assert sum((d := deterministic_pre_route(p)) is not None and d.mode == "direct" for p in sp) == len(sp)
    assert sum((d := deterministic_pre_route(p)) is not None and d.mode == "direct" for p in me) == len(me)

    # Known historical misroute traps in IFBench must deterministically lock to direct
    for trap_idx in (60, 120, 210):
        dec = deterministic_pre_route(ifb[trap_idx]["prompt"])
        assert dec is not None and dec.mode == "direct"
    assert sum((d := deterministic_pre_route(r["prompt"])) is not None and d.mode == "direct" for r in ifb[::30][:10]) == 10

    # Zero false suppression across reasoning, systems, and coding benchmarks
    assert sum(deterministic_pre_route(p) is not None for p in lcbh) == 0
    assert sum(deterministic_pre_route(p) is not None for p in hmmt) == 0
    assert sum(deterministic_pre_route(p) is not None for p in aime) == 0
    assert sum(deterministic_pre_route(p) is not None for p in oe) == 0

    # 100% domain eligibility recall
    assert all(_passes_domain_eligibility("reason", p) for p in hmmt)
    assert all(_passes_domain_eligibility("reason", p) for p in aime)
    assert all(_passes_domain_eligibility("think", p) for p in oe)
    assert all(_passes_domain_eligibility("code", p) for p in lcbh)


def test_stage0_greeting_tool_factual_and_external_oracle_guards():
    d_hello = deterministic_pre_route("Hello!")
    assert d_hello is not None and d_hello.mode == "fast" and d_hello.gate_reason == "greeting_guard"

    d_tool = deterministic_pre_route("[TOOL_CALL id=1 name=read_file]\n{\"path\": \"x.py\"}")
    assert d_tool is not None and d_tool.mode == "direct" and d_tool.gate_reason == "tool_transcript_guard"

    d_fact1 = deterministic_pre_route("What is the capital of France?")
    assert d_fact1 is not None and d_fact1.mode == "direct" and d_fact1.gate_reason == "short_factual_guard"

    d_fact2 = deterministic_pre_route("What HTTP status code means Not Found?")
    assert d_fact2 is not None and d_fact2.mode == "direct" and d_fact2.gate_reason == "short_factual_guard"

    # Math/code/design questions must NOT trip short_factual_guard
    assert deterministic_pre_route("Compute 19 * 23") is None
    assert deterministic_pre_route("Implement quicksort in Python") is None

    # External tests always lock directly to code
    d_ext = deterministic_pre_route("Write a solver", has_external_tests=True)
    assert d_ext is not None and d_ext.mode == "code" and d_ext.gate_reason == "external_test_oracle"


def test_client_logprobs_and_400_fallback():
    seen_payloads: list[dict[str, Any]] = []

    async def _handler(payload: dict[str, Any]) -> httpx.Response:
        seen_payloads.append(payload)
        if payload.get("logprobs") and not payload.get("guided_choice"):
            # Unmasked call recovers top_logprobs cleanly
            return _completion_response(
                "R",
                logprob=math.log(0.92),
                top_logprobs=[
                    {"token": "R", "logprob": math.log(0.92)},
                    {"token": "D", "logprob": math.log(0.05)},
                ],
            )
        if payload.get("guided_choice"):
            # Guided choice masks runner-up (only 1 entry) -> triggers unmasked probe
            return _completion_response(
                "reason",
                logprob=0.0,
                top_logprobs=[{"token": "reason", "logprob": 0.0}],
            )
        return _completion_response("ok")

    async def _run() -> None:
        async with _mock_tf_client(logprobs_supported=True, handler=_handler) as client:
            choice, conf, margin, res = await client.decide_choice_with_confidence(
                "Find the remainder when 7^100 is divided by 13.",
                ["direct", "reason", "think", "code", "fast"],
                single_token_map={"direct": "D", "reason": "R", "think": "T", "code": "C", "fast": "F"},
            )
            assert res.ok
            assert choice == "reason"
            assert conf is not None and abs(conf - (0.92 / 0.97)) < 1e-4
            assert margin is not None and abs(margin - ((0.92 - 0.05) / 0.97)) < 1e-4
            assert len(seen_payloads) == 2

        # Verify graceful 400 stripping when backend unexpectedly rejects logprobs
        async def _reject_lp_handler(payload: dict[str, Any]) -> httpx.Response:
            if "logprobs" in payload or "top_logprobs" in payload:
                return httpx.Response(400, text='{"error":"logprobs unsupported"}')
            return _completion_response("direct")

        async with _mock_tf_client(logprobs_supported=False, handler=_reject_lp_handler) as client:
            res = await client.complete(CallSpec(messages=[{"role": "user", "content": "hi"}], logprobs=True, top_logprobs=5))
            assert res.ok and res.content == "direct"

    asyncio.run(_run())


def test_router_confidence_margin_eligibility_and_error_gates():
    # 1. High-confidence + high-margin -> escalate
    async def _high_conf(payload: dict[str, Any]) -> httpx.Response:
        return _completion_response(
            "reason",
            logprob=math.log(0.94),
            top_logprobs=[
                {"token": "reason", "logprob": math.log(0.94)},
                {"token": "direct", "logprob": math.log(0.04)},
            ],
        )

    # 2. Low-confidence -> abstain to direct (<0.60 default confidence gate)
    async def _low_conf(payload: dict[str, Any]) -> httpx.Response:
        return _completion_response(
            "reason",
            logprob=math.log(0.52),
            top_logprobs=[
                {"token": "reason", "logprob": math.log(0.52)},
                {"token": "direct", "logprob": math.log(0.48)},
            ],
        )

    async def _low_margin(payload: dict[str, Any]) -> httpx.Response:
        return _completion_response(
            "reason",
            logprob=math.log(0.62),
            top_logprobs=[
                {"token": "reason", "logprob": math.log(0.62)},
                {"token": "direct", "logprob": math.log(0.38)},
            ],
        )

    # 4. Domain eligibility rejection: LLM proposes `think` on short casual prompt -> direct
    async def _bad_think(payload: dict[str, Any]) -> httpx.Response:
        return _completion_response(
            "think",
            logprob=math.log(0.96),
            top_logprobs=[
                {"token": "think", "logprob": math.log(0.96)},
                {"token": "direct", "logprob": math.log(0.04)},
            ],
        )

    # 5. Router HTTP error -> fallback to direct (NEVER think)
    async def _err_handler(payload: dict[str, Any]) -> httpx.Response:
        return httpx.Response(500, text="backend crashed")

    # 6. No logprobs backend (Inkling 2 style): secondary YES/NO confirmation controls escalation
    async def _no_lp_confirm(payload: dict[str, Any]) -> httpx.Response:
        tag_sys = payload["messages"][0]["content"]
        if "YES or NO" in tag_sys:
            prompt_txt = payload["messages"][1]["content"]
            return _completion_response("YES" if "quantify" in prompt_txt.lower() else "NO")
        return _completion_response("think")

    async def _run() -> None:
        async with _mock_tf_client(logprobs_supported=True, handler=_high_conf) as client:
            dec = await route_task(client, "Find all integers x such that x^2 + 5x + 6 = 0 mod 17.")
            assert dec.mode == "reason" and dec.escalated and dec.gate_reason == "high_conf_escalate"
            assert await classify_task(client, "Find all integers x such that x^2 + 5x + 6 = 0 mod 17.") == "reason"

        async with _mock_tf_client(logprobs_supported=True, handler=_low_conf) as client:
            dec = await route_task(client, "Find the probability that 3 dice sum to 10.")
            assert dec.mode == "direct" and not dec.escalated and dec.gate_reason == "low_conf_abstain"

            # Adequate confidence override (0.45) but low margin -> low_margin_abstain
            dec_margin = await route_task(client, "Find the probability that 3 dice sum to 10.", gate_min_confidence=0.45, gate_min_margin=0.35)
            assert dec_margin.mode == "direct" and dec_margin.gate_reason == "low_margin_abstain"

        async with _mock_tf_client(logprobs_supported=True, handler=_low_margin) as client:
            dec_m2 = await route_task(client, "Find the probability that 3 dice sum to 10.")
            assert dec_m2.mode == "direct" and dec_m2.gate_reason == "low_margin_abstain"

        async with _mock_tf_client(logprobs_supported=True, handler=_bad_think) as client:
            dec = await route_task(client, "Reflect briefly on rainy autumn afternoons in London.")
            assert dec.mode == "direct" and dec.gate_reason == "domain_eligibility_reject"
            # --no-strict-gates disables eligibility/confidence rejection
            dec_lax = await route_task(client, "Reflect briefly on rainy autumn afternoons in London.", strict_gates=False)
            assert dec_lax.mode == "think"

        async with _mock_tf_client(logprobs_supported=False, handler=_err_handler) as client:
            dec = await route_task(client, "Analyze Raft leader lease clock skew trade-offs and quorum intersections across 3 zones.")
            assert dec.mode == "direct" and dec.gate_reason == "router_error_fallback_direct"

        async with _mock_tf_client(logprobs_supported=False, handler=_no_lp_confirm) as client:
            # Opt-in require_secondary_confirm=True gates via YES/NO
            d_yes = await route_task(
                client,
                "Design a distributed Raft consensus replication service and quantify quorum overlap and p99 SLA bounds across 3 zones.",
                require_secondary_confirm=True,
            )
            assert d_yes.mode == "think" and d_yes.gate_reason == "high_conf_escalate"

            d_no = await route_task(
                client,
                "Discuss general microservice architecture principles and common latency bottlenecks in web backends.",
                require_secondary_confirm=True,
            )
            assert d_no.mode == "direct" and d_no.gate_reason == "secondary_confirm_reject"

            # Default require_secondary_confirm=False escalates eligible proposals in 1 LLM call
            d_one_call = await route_task(
                client,
                "Design a distributed Raft consensus replication service and address replication lag and p99 latency across 3 zones.",
            )
            assert d_one_call.mode == "think" and d_one_call.gate_reason == "high_conf_escalate"

        # Grammar rejection caching (_structures_rejected -> max_tokens=512 & no guided_choice on call 2)
        seen_decide: list[dict[str, Any]] = []

        async def _no_grammar_handler(payload: dict[str, Any]) -> httpx.Response:
            seen_decide.append(payload)
            if "guided_choice" in payload:
                return httpx.Response(400, text='{"error":"libtfgrammar missing"}')
            return _completion_response("reason")

        async with _mock_tf_client(logprobs_supported=False, handler=_no_grammar_handler) as client:
            c1, r1 = await client.decide_choice("Solve x^2=4", ["direct", "reason"])
            assert r1.ok and c1 == "reason"
            assert client._structures_rejected is True
            c2, r2 = await client.decide_choice("Solve x^2=9", ["direct", "reason"])
            assert r2.ok and c2 == "reason"
            assert "guided_choice" not in seen_decide[-1]
            assert seen_decide[-1]["max_tokens"] == 512

        # Context window 400 recovery ("request at most 32358 reply tokens")
        seen_ctx_payloads: list[dict[str, Any]] = []

        async def _ctx_limit_handler(payload: dict[str, Any]) -> httpx.Response:
            seen_ctx_payloads.append(payload)
            if payload.get("max_tokens", 0) > 32358:
                return httpx.Response(
                    400,
                    text="This server's maximum context length is 32768 tokens, request at most 32358 reply tokens.",
                )
            return _completion_response("def ok(): return 1")

        async with _mock_tf_client(logprobs_supported=False, handler=_ctx_limit_handler) as client:
            res_ctx = await client.complete(
                CallSpec(
                    messages=[{"role": "user", "content": "code"}],
                    max_tokens=32768,
                    thinking_budget=24000,
                    enable_thinking=True,
                )
            )
            assert res_ctx.ok and "def ok()" in res_ctx.content
            assert seen_ctx_payloads[-1]["max_tokens"] == 32326

    asyncio.run(_run())


def test_hardware_policy_and_scaling_probes():
    assert infer_hardware_profile("http://127.0.0.1:8080/v1") == "single_gpu"
    assert infer_hardware_profile("http://localhost:19386/v1") == "single_gpu"
    assert infer_hardware_profile("https://api.example.com/v1", is_tensorfold=False) == "api"
    assert infer_hardware_profile("http://127.0.0.1:8080/v1", requested="multi_gpu") == "multi_gpu"

    pol_old = build_parallelism_policy("single_gpu", num_streams=4, deep=False, scaling=SINGLE_GPU_CONSERVATIVE_CURVE)
    assert pol_old.code_without_oracle_escalate is False
    assert pol_old.code_with_oracle_escalate is True
    assert pol_old.think_streams == 3 and pol_old.reason_streams == 4

    pol_v4 = build_parallelism_policy("single_gpu", num_streams=4, deep=False, scaling=SINGLE_GPU_V4_CURVE)
    assert abs(SINGLE_GPU_V4_CURVE.speedup_c2 - (208.23 / 161.39)) < 1e-4
    assert pol_v4.code_without_oracle_escalate is True  # c4=1.76x >= 1.65 unlocks CodeForge on batch-friendly GPUs
    assert pol_v4.think_streams == 3

    non_scaling = ScalingCurve(c1_tok_s=100.0, c2_tok_s=120.0, c4_tok_s=155.0, source="non_scaling")
    pol_ns = build_parallelism_policy("single_gpu", num_streams=4, deep=False, scaling=non_scaling)
    assert pol_ns.code_without_oracle_escalate is False  # c2=1.20x < 1.50 and c4=1.55x < 1.65

    strong_curve = ScalingCurve(c1_tok_s=100.0, c2_tok_s=160.0, c4_tok_s=250.0, source="strong")
    pol_strong = build_parallelism_policy("single_gpu", num_streams=4, deep=False, scaling=strong_curve)
    assert pol_strong.code_without_oracle_escalate is True
    assert pol_strong.think_streams == 4

    pol_api = build_parallelism_policy("api", num_streams=4, deep=False)
    assert pol_api.code_without_oracle_escalate is True
    assert pol_api.think_streams == 4 and pol_api.code_streams == 4 and pol_api.reason_streams == 4

    probe_v4_env = os.environ.get("LOOPCD_PROBE_V4")
    if probe_v4_env and Path(probe_v4_env).exists():
        loaded = ScalingCurve.from_probe_json(Path(probe_v4_env), arm="v4-4.0bpw-L0.5")
        assert abs(loaded.c1_tok_s - 161.39) < 0.05
        assert abs(loaded.c4_tok_s - 283.83) < 0.05

    async def _probe_handler(payload: dict[str, Any]) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-probe",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 128, "total_tokens": 148},
            },
        )

    async def _run() -> None:
        async with _mock_tf_client(logprobs_supported=False, handler=_probe_handler) as client:
            measured = await probe_live_scaling(client, tokens_per_stream=128)
            assert measured is not None and measured.source == "measured" and measured.c1_tok_s > 0

    asyncio.run(_run())


def test_engine_direct_code_and_escalated_fallback(monkeypatch):
    seen_specs: list[CallSpec] = []

    class _FakeClient:
        _caps = ModelCapabilities(model_id="inkling-mini", structures=True, thinking_budget=True, reasoning_optional=False, logprobs=False)
        _is_tensorfold = True

        async def probe(self):
            return self._caps

        async def close(self):
            return None

        def reset_stats(self):
            return None

        def stats_dict(self):
            return {"calls": len(seen_specs), "prompt_tokens": 100, "completion_tokens": 50}

        async def decide_choice_with_confidence(self, prompt, choices, **kwargs):
            return "code", None, None, CompletionResult("code", "", "stop", 10, 1, 0, 0, 0.01)

        async def decide_choice(self, prompt, choices, **kwargs):
            return "YES", CompletionResult("YES", "", "stop", 10, 1, 0, 0, 0.01)

        async def complete(self, spec: CallSpec):
            seen_specs.append(spec)
            return CompletionResult("def solve(): return 42", "", "stop", 20, 10, 5, 0, 0.05)

    async def _run() -> None:
        ff = FlashForge(ForgeConfig(base_url="http://127.0.0.1:8080/v1", hardware_profile="single_gpu", enable_memory=False))
        ff.client = _FakeClient()  # type: ignore[assignment]

        # 1. Un-oracled coding on single_gpu -> routed to direct with direct_code budget (22000 / 28672)
        res_code_direct = await ff.solve("Implement a Python function using BFS to find shortest path in an unweighted graph.", learn=False)
        assert res_code_direct.mode == "direct"
        assert res_code_direct.route_decision is not None
        assert res_code_direct.route_decision.gate_reason == "hardware_policy_direct_code"
        assert seen_specs[-1].thinking_budget == 22000 and seen_specs[-1].max_tokens == 28672

        # 1b. Proactive context_length clamping (8192 window -> max_tokens + thinking_budget stay below 8192)
        ff.client._caps.context_length = 8192
        await ff.solve("Write a Python function using DFS to count connected components in an undirected graph.", learn=False)
        assert seen_specs[-1].max_tokens < 8192
        assert seen_specs[-1].thinking_budget is not None and seen_specs[-1].thinking_budget <= seen_specs[-1].max_tokens - 2048
        ff.client._caps.context_length = 32768

        # 2. Escalated forge raising RuntimeError -> clean fallback to direct with fallback_used=True
        async def _bombed_reason(*args, **kwargs):
            raise RuntimeError("sandbox boom")

        async def _reason_route(*args, **kwargs):
            from flash_forge.router import RouteDecision

            return RouteDecision(
                mode="reason",
                proposed_mode="reason",
                confidence=0.95,
                margin=0.9,
                deterministic=False,
                escalated=True,
                gate_reason="high_conf_escalate",
            )

        monkeypatch.setattr("flash_forge.engine.route_task", _reason_route)
        monkeypatch.setattr("flash_forge.engine.solve_reasoning", _bombed_reason)
        res_fb = await ff.solve("Compute 17^5 mod 19.", learn=False)
        assert res_fb.mode == "direct" and res_fb.fallback_used is True

    asyncio.run(_run())


def test_proxy_response_format_passthrough_and_cli_flags(monkeypatch):
    solve_calls: list[tuple[str, Any]] = []
    passthrough_calls: list[dict[str, Any]] = []

    app = create_app(upstream_url="http://127.0.0.1:8080/v1", hardware_profile="single_gpu", strict_gates=True, gate_min_confidence=0.82)

    async def _fake_solve(self, prompt: str, *, force_mode=None, **kwargs):
        from flash_forge.engine import ForgeResult
        from flash_forge.router import RouteDecision

        solve_calls.append((prompt, force_mode))
        return ForgeResult(
            mode=force_mode or "direct",
            answer="clean answer",
            wall_s=0.12,
            token_stats={"prompt_tokens": 12, "completion_tokens": 8},
            verified=False,
            route_decision=RouteDecision(
                mode=force_mode or "direct",
                proposed_mode=force_mode or "direct",
                confidence=1.0,
                margin=None,
                deterministic=True,
                escalated=False,
                gate_reason="mcq_guard",
            ),
            hardware_policy=build_parallelism_policy("single_gpu"),
        )

    async def _fake_probe(self):
        self._caps = ModelCapabilities(model_id="inkling-mini")
        self._is_tensorfold = True
        return self._caps

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, json=None):
            passthrough_calls.append(json)
            return httpx.Response(200, content=b'{"choices":[{"message":{"content":"{\\"ok\\":true}"}}]}', headers={"content-type": "application/json"})

    monkeypatch.setattr("flash_forge.engine.FlashForge.solve", _fake_solve)
    monkeypatch.setattr("flash_forge.client.TensorFoldClient.probe", _fake_probe)
    monkeypatch.setattr("flash_forge.proxy.httpx.AsyncClient", _FakeAsyncClient)

    client = TestClient(app)
    models = client.get("/v1/models").json()["data"]
    assert any(m["id"] == "cortheon:direct" for m in models)

    # 1. response_format passes straight through to upstream without FlashForge.solve
    r_rf = client.post(
        "/v1/chat/completions",
        json={
            "model": "cortheon",
            "messages": [{"role": "user", "content": "Extract x"}],
            "response_format": {"type": "json_object"},
        },
    )
    assert r_rf.status_code == 200
    assert len(passthrough_calls) == 1
    assert len(solve_calls) == 0

    # 2. cortheon:direct sets force_mode="direct" and includes x_flash_forge gate metadata
    r_dir = client.post(
        "/v1/chat/completions",
        json={"model": "cortheon:direct", "messages": [{"role": "user", "content": "Hello"}]},
    )
    assert r_dir.status_code == 200
    assert solve_calls[-1][1] == "direct"
    xmeta = r_dir.json()["x_flash_forge"]
    assert xmeta["route_gate_reason"] == "mcq_guard"
    assert xmeta["hardware_profile"] == "single_gpu"

    # 3. CLI flag forwarding
    captured_cfg: dict[str, Any] = {}

    class _StubForge:
        def __init__(self, cfg):
            captured_cfg["cfg"] = cfg

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def solve(self, prompt, force_mode=None, on_event=None):
            return SimpleNamespace(mode=force_mode or "direct", wall_s=0.0, token_stats={}, raw_trace=None, answer="ok", flywheel_recorded=False, lesson_learned=None)

    monkeypatch.setattr("flash_forge.cli.FlashForge", _StubForge)
    cli_main([
        "solve",
        "test",
        "--mode",
        "direct",
        "--hardware",
        "multi_gpu",
        "--probe-hardware",
        "--gate-confidence",
        "0.91",
        "--gate-margin",
        "0.50",
        "--no-strict-gates",
    ])
    cfg = captured_cfg["cfg"]
    assert cfg.hardware_profile == "multi_gpu"
    assert cfg.auto_probe_hardware is True
    assert abs(cfg.gate_min_confidence - 0.91) < 1e-6
    assert abs(cfg.gate_min_margin - 0.50) < 1e-6
    assert cfg.strict_gates is False


def test_proxy_transparent_uncoupling_and_anthropic_passthrough(monkeypatch):
    from flash_forge.engine import ForgeResult
    from flash_forge.router import RouteDecision

    solve_calls: list[dict[str, Any]] = []
    passthrough_requests: list[tuple[str, dict[str, Any]]] = []

    app = create_app(
        upstream_url="http://127.0.0.1:8080/v1",
        hardware_profile="single_gpu",
        strict_gates=True,
        gate_min_confidence=0.82,
        code_hc2=False,
        reason_deep_escalate_budget=10000,
    )

    async def _fake_probe(self):
        self._caps = ModelCapabilities(model_id="inkling-mini")
        self._is_tensorfold = True
        return self._caps

    async def _fake_route(self, prompt: str, *, external_test_code: str | None = None):
        pre = deterministic_pre_route(prompt, has_external_tests=bool(external_test_code))
        if pre is not None:
            return pre, build_parallelism_policy("single_gpu")
        return (
            RouteDecision(
                mode="reason",
                proposed_mode="reason",
                confidence=0.96,
                margin=0.88,
                deterministic=False,
                escalated=True,
                gate_reason="high_conf_escalate",
            ),
            build_parallelism_policy("single_gpu"),
        )

    async def _fake_solve(self, prompt: str, *, force_mode=None, precomputed_route=None, **kwargs):
        solve_calls.append(
            {
                "prompt": prompt,
                "force_mode": force_mode,
                "precomputed_route": precomputed_route,
                "code_hc2": self.config.code_hc2,
                "reason_deep_escalate_budget": self.config.reason_deep_escalate_budget,
            }
        )
        decision = precomputed_route or RouteDecision(
            mode=force_mode or "direct",
            proposed_mode=force_mode or "direct",
            confidence=1.0,
            margin=None,
            deterministic=True,
            escalated=force_mode in ("code", "reason", "think"),
            gate_reason="forced_mode",
        )
        return ForgeResult(
            mode=decision.mode,
            answer="42",
            wall_s=0.1,
            token_stats={"prompt_tokens": 10, "completion_tokens": 5},
            verified=True,
            route_decision=decision,
            hardware_policy=build_parallelism_policy("single_gpu"),
        )

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, json=None):
            passthrough_requests.append((url, dict(json or {})))
            if url.endswith("/messages/count_tokens"):
                return httpx.Response(200, json={"input_tokens": 7})
            if url.endswith("/messages"):
                return httpx.Response(
                    200,
                    json={"id": "msg_up", "type": "message", "role": "assistant", "content": [{"type": "text", "text": "upstream"}]},
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "upstream"}}]},
            )

    monkeypatch.setattr("flash_forge.client.TensorFoldClient.probe", _fake_probe)
    monkeypatch.setattr("flash_forge.engine.FlashForge.route", _fake_route)
    monkeypatch.setattr("flash_forge.engine.FlashForge.solve", _fake_solve)
    monkeypatch.setattr("flash_forge.proxy.httpx.AsyncClient", _FakeAsyncClient)

    client = TestClient(app)

    # 1. /v1/models lists both virtual Cortheon models and the discovered upstream model
    models = client.get("/v1/models").json()["data"]
    model_ids = {m["id"] for m in models}
    assert {"cortheon", "cortheon:direct", "inkling-mini"}.issubset(model_ids)

    # 2. Multimodal image_url uncouples directly to upstream (rewriting virtual model -> upstream)
    r_vis = client.post(
        "/v1/chat/completions",
        json={
            "model": "cortheon",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Describe"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}]}],
        },
    )
    assert r_vis.status_code == 200
    assert r_vis.headers["X-Cortheon-Route"] == "passthrough"
    assert r_vis.headers["X-Cortheon-Gate-Reason"] == "multimodal_vision"
    assert passthrough_requests[-1][0].endswith("/chat/completions")
    assert passthrough_requests[-1][1]["model"] == "inkling-mini"
    assert len(solve_calls) == 0

    # 3. Explicit raw upstream model uncouples directly
    r_raw = client.post(
        "/v1/chat/completions",
        json={"model": "inkling-mini", "messages": [{"role": "user", "content": "Compute 2+2"}]},
    )
    assert r_raw.status_code == 200
    assert r_raw.headers["X-Cortheon-Gate-Reason"] == "raw_upstream_model"
    assert passthrough_requests[-1][1]["model"] == "inkling-mini"
    assert len(solve_calls) == 0

    # 4. Auto-routed direct & fast prompts uncouple to upstream without calling FlashForge.solve
    r_fact = client.post(
        "/v1/chat/completions",
        json={"model": "cortheon", "messages": [{"role": "user", "content": "What is the capital of France?"}]},
    )
    assert r_fact.status_code == 200
    assert r_fact.headers["X-Cortheon-Route"] == "direct"
    assert r_fact.headers["X-Cortheon-Gate-Reason"] == "short_factual_guard"

    r_hi = client.post(
        "/v1/chat/completions",
        json={"model": "cortheon", "messages": [{"role": "user", "content": "Hello!"}]},
    )
    assert r_hi.status_code == 200
    assert r_hi.headers["X-Cortheon-Route"] == "fast"
    assert r_hi.headers["X-Cortheon-Gate-Reason"] == "greeting_guard"
    assert len(solve_calls) == 0

    # 5. Escalated prompt invokes FlashForge.solve reusing precomputed_route and CLI config overrides
    r_esc = client.post(
        "/v1/chat/completions",
        json={"model": "cortheon", "messages": [{"role": "user", "content": "Solve x^2 + 5x + 6 = 0 mod 17."}]},
    )
    assert r_esc.status_code == 200
    assert len(solve_calls) == 1
    assert solve_calls[-1]["precomputed_route"].mode == "reason"
    assert solve_calls[-1]["code_hc2"] is False
    assert solve_calls[-1]["reason_deep_escalate_budget"] == 10000

    # 6. Anthropic /v1/messages uncouples tools, images, direct prompts, and /v1/messages/count_tokens
    r_ant_tools = client.post(
        "/v1/messages",
        json={
            "model": "cortheon",
            "tools": [{"name": "bash", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": "list files"}],
        },
    )
    assert r_ant_tools.status_code == 200
    assert r_ant_tools.headers["X-Cortheon-Gate-Reason"] == "client_tools"
    assert passthrough_requests[-1][0].endswith("/messages")

    r_ant_vis = client.post(
        "/v1/messages",
        json={
            "model": "cortheon",
            "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": "AAA"}}]}],
        },
    )
    assert r_ant_vis.status_code == 200
    assert r_ant_vis.headers["X-Cortheon-Gate-Reason"] == "multimodal_vision"

    r_ant_dir = client.post(
        "/v1/messages",
        json={"model": "cortheon", "messages": [{"role": "user", "content": "What is the capital of France?"}]},
    )
    assert r_ant_dir.status_code == 200
    assert r_ant_dir.headers["X-Cortheon-Route"] == "direct"

    r_ant_ct = client.post(
        "/v1/messages/count_tokens",
        json={"model": "cortheon", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_ant_ct.status_code == 200
    assert passthrough_requests[-1][0].endswith("/messages/count_tokens")
