"""CPU-only Qwen4-35B-A3B dry run & compatibility tests against mocked Basalt NVFP4 and TensorFold servers.

A real threaded HTTP server on 127.0.0.1 imitates each engine's OpenAI-compatible surface as read
from source (Basalt `serve/service.py`, `serve/frontend.py`, `serve/handler.py`, `serve/prompt.py`;
TensorFold `capabilities` + `reasoning.supported_efforts`). Zero GPU, zero network beyond loopback.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional

import httpx
import pytest

from flash_forge.client import CallSpec, TensorFoldClient, split_inline_think
from flash_forge.engine import FlashForge, ForgeConfig, direct_sampling_for_model
from flash_forge.hardware import infer_hardware_profile, probe_live_scaling
from flash_forge.reason_forge import solve_reasoning
from flash_forge.router import deterministic_pre_route, route_task

MODEL = "Qwen4-35B-A3B"
CTX = 131072
QWEN4_STOPS = ("<|im_end|>", "<|endoftext|>")

BASALT_EFFORTS = {"none", "off", "minimal", "disabled", "false", "no_think", "low", "medium", "high", "xhigh", "max", "maximum"}
TF_EFFORTS = ["xhigh", "high", "low", "none"]


def _route_label(messages: list[dict[str, Any]]) -> Optional[str]:
    text = " ".join(str(m.get("content", "")) for m in messages)
    if "Reply YES ONLY" in text or "Confirm (YES/NO)" in text:
        return "YES"
    if "Output exactly one label" not in text and "Respond with exactly one choice label" not in text:
        return None
    if "Reply with ONLY one single character" in text:
        return "letter"
    low = text.split("REQUEST:", 1)[-1].lower()
    if "def " in low or "python" in low or "function" in low or "implement" in low:
        return "code"
    if "how many" in low or "remainder" in low or "compute" in low:
        return "reason"
    return "direct"


_LETTER = {"direct": "D", "reason": "R", "think": "T", "code": "C", "fast": "F"}


def default_responder(payload: dict[str, Any], engine: str) -> dict[str, Any]:
    """Qwen4-shaped answers: router labels, boxed math, fenced code, plain direct answers."""
    msgs = payload.get("messages") or []
    label = _route_label(msgs)
    user = str(msgs[-1].get("content", "")) if msgs else ""
    full_prompt = " ".join(str(m.get("content", "")) for m in msgs)
    reasoning = "Let me think step by step."
    if label == "YES":
        content, reasoning = "YES", ""
    elif label == "letter":
        text = full_prompt.split("REQUEST:", 1)[-1].lower()
        pick = "C" if ("python" in text or "function" in text or "implement" in text) else "R" if ("remainder" in text or "how many" in text) else "D"
        content, reasoning = pick, ""
    elif label is not None:
        content, reasoning = label, ""
    elif "remainder" in full_prompt or "\\boxed" in full_prompt or "How many" in full_prompt:
        if "pal_exact" in user or "pal_skeptic" in user or "pal_" in user:
            content = "```python\nanswer = 17 % 5\nprint(f'ANSWER: {answer}')\n```"
        else:
            content = "The remainder is 2.\n\n```python\nprint(17 % 5)\n```\n\n\\boxed{2}"
    elif "def add" in full_prompt or "Write a Python function" in full_prompt or "```python" in user or "add(a, b)" in full_prompt:
        content = "```python\ndef add(a, b):\n    return a + b\n```"
    elif "how_many_test" in full_prompt:
        content = "111"
    else:
        content = "Paris."
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    choice: dict[str, Any] = {"index": 0, "message": msg, "finish_reason": "stop"}
    if payload.get("logprobs") and label is not None:
        tok = _LETTER.get(label, content) if label != "letter" else content
        if label in ("code", "reason", "direct"):
            tok = label
        choice["logprobs"] = {
            "content": [
                {
                    "token": tok,
                    "logprob": -0.01,
                    "top_logprobs": [
                        {"token": tok, "logprob": -0.01},
                        {"token": "direct" if tok != "direct" else "reason", "logprob": -6.0},
                    ],
                }
            ]
        }
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "model": MODEL,
        "choices": [choice],
        "usage": {
            "prompt_tokens": 50,
            "completion_tokens": 20,
            "total_tokens": 70,
            "prompt_tokens_details": {"cached_tokens": 12},
            "completion_tokens_details": {"reasoning_tokens": 5},
        },
    }


class MockEngine:
    """Threaded loopback HTTP server imitating Basalt or TensorFold."""

    def __init__(
        self,
        engine: str,
        responder: Optional[Callable[[dict[str, Any], str], dict[str, Any]]] = None,
        *,
        serve_props: bool = False,
        answer_room: Any = "auto",
        fit_max_tokens: bool = False,
        serve_metrics: bool = False,
        overflow_limit: Optional[int] = None,
    ):
        assert engine in ("basalt", "tensorfold")
        self.engine = engine
        self.responder = responder or default_responder
        self.serve_props = serve_props
        self.answer_room = answer_room
        self.fit_max_tokens = fit_max_tokens
        self.serve_metrics = serve_metrics
        self.overflow_limit = overflow_limit
        self.requests: list[dict[str, Any]] = []
        self.rejections: list[str] = []
        self._post_count = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                return

            def _send(self, code: int, body: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _json(self, code: int, obj: Any) -> None:
                self._send(code, json.dumps(obj).encode(), "application/json")

            def do_GET(self) -> None:
                clean_path = self.path.split("?", 1)[0].rstrip("/")
                if clean_path in ("/v1/models", "/models"):
                    self._json(200, {"object": "list", "data": [outer.model_entry()]})
                elif clean_path == "/props" and outer.serve_props:
                    self._json(
                        200,
                        {
                            "default_generation_settings": {"n_ctx": CTX, "params": {}},
                            "basalt": {
                                "version": "test-1.0",
                                "capabilities": ["answer_now", "logprobs", "documents"],
                                "answer_room": outer.answer_room,
                                "fit_max_tokens": outer.fit_max_tokens,
                            },
                        },
                    )
                elif clean_path == "/metrics" and outer.serve_metrics:
                    n = outer._post_count
                    prom = "\n".join(
                        [
                            f"basalt_draft_tokens_total {n * 100}",
                            f"basalt_draft_tokens_accepted_total {n * 75}",
                            f"basalt_prefix_cache_query_tokens_total {n * 50}",
                            f"basalt_prefix_cache_hit_tokens_total {n * 20}",
                            f"basalt_engine_decode_tokens_total {n * 20}",
                            f"basalt_engine_decode_busy_seconds_total {max(0.1, n * 0.1)}",
                            f"basalt_engine_prefill_tokens_total {n * 50}",
                            f"basalt_engine_prefill_busy_seconds_total {max(0.05, n * 0.02)}",
                        ]
                    )
                    self._send(200, prom.encode(), "text/plain; version=0.0.4")
                else:
                    self._json(404, {"error": "not found"})

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(n) or b"{}")
                if not self.path.rstrip("/").endswith("/chat/completions"):
                    self._json(404, {"error": "not found"})
                    return
                outer.requests.append(payload)
                err = outer.validate(payload)
                if err:
                    outer.rejections.append(err)
                    self._json(400, {"error": {"message": err, "type": "invalid_request_error"}})
                    return
                outer._post_count += 1
                self._json(200, outer.responder(payload, outer.engine))

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def model_entry(self) -> dict[str, Any]:
        if self.engine == "basalt":
            return {
                "id": MODEL,
                "object": "model",
                "created": 0,
                "owned_by": "basalt",
                "status": {"value": "loaded"},
                "asleep": False,
                "meta": {"n_ctx": CTX},
                "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
            }
        return {
            "id": MODEL,
            "object": "model",
            "created": 0,
            "owned_by": "tensorfold",
            "capabilities": {
                "text_generation": True,
                "loop_guard": True,
                "thinking_budget": True,
                "reasoning": True,
                "reasoning_optional": True,
                "answer_limit": True,
                "structures": True,
                "logprobs": True,
                "prompt_cache": True,
                "decides": False,
            },
            "context_length": CTX,
            "max_model_len": CTX,
            "reasoning": {"default_enabled": True, "default_effort": "high", "supported_efforts": TF_EFFORTS},
            "input_types": ["text"],
        }

    def validate(self, p: dict[str, Any]) -> Optional[str]:
        eff = p.get("reasoning_effort")
        if self.engine == "basalt":
            if eff is not None and str(eff).lower() not in BASALT_EFFORTS:
                return f"unknown reasoning effort {eff!r}: use none, low, medium, high or max"
            for k in ("reasoning_budget_tokens", "thinking_budget_tokens"):
                if k in p and (isinstance(p[k], bool) or not isinstance(p[k], int)):
                    return f"{k}: expected a whole number"
            if "guided_choice" in p or "grammar_budget" in p:
                return "unexpected TensorFold-only field"
            mt = p.get("max_tokens")
            if self.overflow_limit is not None and mt is not None and int(mt) > self.overflow_limit:
                return f"Send a smaller max_tokens (at most {self.overflow_limit} here)"
        else:
            if eff is not None and eff not in TF_EFFORTS:
                return f"reasoning_effort {eff!r} is not one of {TF_EFFORTS}"
            if "thinking_budget" in p and not isinstance(p["thinking_budget"], int):
                return "thinking_budget must be an integer"
        mt = p.get("max_tokens")
        if mt is not None and int(mt) > CTX:
            return f"this model's context window allows at most {CTX - 64} reply tokens"
        return None

    def __enter__(self) -> "MockEngine":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()


ENGINES = ["basalt", "tensorfold"]


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def _no_loopcd(payloads: list[dict[str, Any]]) -> None:
    for p in payloads:
        bad = [k for k in p if k.lower().startswith("loopcd")]
        assert not bad, f"LoopCD field leaked on the wire: {bad}"


def _no_think_stop(payloads: list[dict[str, Any]]) -> None:
    for p in payloads:
        for s in p.get("stop") or []:
            assert "</think>" not in s, "`</think>` must never be a stop string for Qwen4"


# ------------------------------------------------------------------ probe + wire format
@pytest.mark.parametrize("engine", ENGINES)
def test_probe_detects_engine_and_qwen4_reasoning(engine: str) -> None:
    with MockEngine(engine) as srv:

        async def go() -> None:
            async with TensorFoldClient(base_url=srv.url) as c:
                caps = c.caps
                assert caps.model_id == MODEL
                assert caps.context_length == CTX
                assert caps.logprobs is True
                if engine == "basalt":
                    assert c._is_basalt and not c._is_tensorfold
                    assert c._hard_budget_tokens_backend()
                    assert "xhigh" in caps.supported_efforts
                    assert "max" in caps.supported_efforts and "none" in caps.supported_efforts
                    assert "minimal" not in caps.supported_efforts
                else:
                    assert c._is_tensorfold and not c._is_basalt
                    assert caps.thinking_budget and caps.supported_efforts == TF_EFFORTS

        _run(go())


@pytest.mark.parametrize("engine", ENGINES)
def test_thinking_payload_uses_engine_budget_field_and_valid_effort(engine: str) -> None:
    with MockEngine(engine) as srv:

        async def go() -> None:
            async with TensorFoldClient(base_url=srv.url) as c:
                spec = CallSpec(
                    messages=[{"role": "user", "content": "hello there, explain caching"}],
                    max_tokens=45120,
                    thinking_budget=32768,
                    enable_thinking=True,
                    stop=list(QWEN4_STOPS),
                )
                res = await c.complete(spec)
                assert res.ok, res.raw_error
                p = srv.requests[-1]
                assert not srv.rejections
                if engine == "basalt":
                    assert p["reasoning_budget_tokens"] == 32768
                    assert "thinking_budget" not in p and "cortheon" not in p
                    assert p["max_tokens"] == 45120
                    assert p["reasoning_effort"] == "xhigh"
                    assert "guided_choice" not in p and "loop_guard" not in p
                else:
                    assert p["thinking_budget"] == 32768
                    assert p["cortheon"] is False
                    assert p["reasoning_effort"] == "xhigh"
                    assert "reasoning_budget_tokens" not in p
                _no_loopcd(srv.requests)
                _no_think_stop(srv.requests)

        _run(go())


@pytest.mark.parametrize("engine", ENGINES)
def test_thinking_off_router_call_is_accepted(engine: str) -> None:
    with MockEngine(engine) as srv:

        async def go() -> None:
            async with TensorFoldClient(base_url=srv.url) as c:
                choice, res = await c.decide_choice("Is Paris in France?", ["YES", "NO"])
                assert res.ok and not srv.rejections and choice in ("YES", "NO", "")
                p = srv.requests[-1]
                assert p["reasoning_effort"] == "none"
                assert p["chat_template_kwargs"] == {"enable_thinking": False}
                if engine == "tensorfold":
                    assert p["guided_choice"] == ["YES", "NO"]
                else:
                    assert "guided_choice" not in p

        _run(go())


def test_basalt_never_sends_minimal_effort_for_short_budgets() -> None:
    """Basalt Service.minimal_off() turns 'minimal' into enable_thinking=False for Qwen4."""
    with MockEngine("basalt") as srv:

        async def go() -> None:
            async with TensorFoldClient(base_url=srv.url) as c:
                res = await c.complete(
                    CallSpec(
                        messages=[{"role": "user", "content": "quick check"}],
                        max_tokens=1024,
                        thinking_budget=256,
                        enable_thinking=True,
                    )
                )
                assert res.ok
                p = srv.requests[-1]
                assert p["reasoning_budget_tokens"] == 256
                assert p["reasoning_effort"] == "low"

        _run(go())


def test_basalt_answer_room_protects_max_tokens_and_props_autodetect() -> None:
    """Under --answer-room 8192 or 'auto', max_tokens is raised so Basalt does not squash thinking_budget."""
    with MockEngine("basalt", serve_props=True, answer_room=8192, fit_max_tokens=True) as srv:

        async def go() -> None:
            async with TensorFoldClient(base_url=srv.url) as c:
                assert c._basalt_answer_room == "8192"
                assert c._basalt_fit_max_tokens is True
                # Wave-1 PAL style call (budget=700, raw max_tokens=2700) would be clamped to 1 without protection
                await c.complete(
                    CallSpec(
                        messages=[{"role": "user", "content": "compute"}],
                        max_tokens=2700,
                        thinking_budget=700,
                        enable_thinking=True,
                    )
                )
                p1 = srv.requests[-1]
                assert p1["reasoning_budget_tokens"] == 700
                assert p1["max_tokens"] == 700 + 8192

                # Deep escalate call (26000 + 4000 = 30000) raised above 26000 + 8192 = 34192
                await c.complete(
                    CallSpec(
                        messages=[{"role": "user", "content": "prove"}],
                        max_tokens=30000,
                        thinking_budget=26000,
                        enable_thinking=True,
                    )
                )
                p2 = srv.requests[-1]
                assert p2["reasoning_budget_tokens"] == 26000
                assert p2["reasoning_effort"] == "xhigh"
                assert p2["max_tokens"] >= 26000 + 8192

        _run(go())

    # Without /props, explicit basalt_answer_room='auto' still protects auto reserve (e.g. 26000 -> >=34667)
    with MockEngine("basalt") as srv:

        async def go2() -> None:
            async with TensorFoldClient(base_url=srv.url, basalt_answer_room="auto") as c:
                await c.complete(
                    CallSpec(
                        messages=[{"role": "user", "content": "prove"}],
                        max_tokens=30000,
                        thinking_budget=26000,
                        enable_thinking=True,
                    )
                )
                assert srv.requests[-1]["max_tokens"] >= 34667

        _run(go2())


def test_probe_live_scaling_basalt_calibration() -> None:
    """probe_live_scaling uses thinking_budget=0 opt-out and Qwen4 sampling without inflating max_tokens."""
    with MockEngine("basalt", serve_props=True, answer_room=8192) as srv:

        async def go() -> None:
            async with TensorFoldClient(base_url=srv.url) as c:
                sc = await probe_live_scaling(c, tokens_per_stream=128)
                assert sc is not None and sc.source == "measured"
                probe_reqs = [p for p in srv.requests if p.get("reasoning_budget_tokens") == 0]
                assert len(probe_reqs) == 7  # 1 + 2 + 4
                for p in probe_reqs:
                    assert p["max_tokens"] == 128
                    assert p["temperature"] == 0.6 and p["top_p"] == 0.95 and p["top_k"] == 20
                    assert p["reasoning_effort"] == "high"

        _run(go())


def test_basalt_overflow_at_most_n_here_shrinks_both_budget_fields() -> None:
    with MockEngine("basalt", overflow_limit=4096) as srv:

        async def go() -> None:
            async with TensorFoldClient(base_url=srv.url) as c:
                res = await c.complete(
                    CallSpec(
                        messages=[{"role": "user", "content": "long task"}],
                        max_tokens=16384,
                        thinking_budget=12000,
                        enable_thinking=True,
                    )
                )
                assert res.ok
                assert len(srv.requests) == 2
                retried = srv.requests[-1]
                assert retried["max_tokens"] <= 4096
                assert retried["reasoning_budget_tokens"] < retried["max_tokens"]

        _run(go())


def test_router_case_insensitive_top_logprobs_and_margin_fallback() -> None:
    """Basalt unconstrained logprobs may return capitalized/space-prefixed tokens or trigger 400 fallback."""
    def caps_responder(payload: dict[str, Any], _e: str) -> dict[str, Any]:
        out = default_responder(payload, "basalt")
        if payload.get("logprobs"):
            out["choices"][0]["logprobs"] = {
                "content": [
                    {
                        "token": " Reason",
                        "logprob": -0.05,
                        "top_logprobs": [
                            {"token": " Reason", "logprob": -0.05},
                            {"token": " Direct", "logprob": -4.0},
                        ],
                    }
                ]
            }
        return out

    with MockEngine("basalt", caps_responder) as srv:

        async def go() -> None:
            async with TensorFoldClient(base_url=srv.url) as c:
                choice, conf, margin, res = await c.decide_choice_with_confidence(
                    prompt="REQUEST:\nCompute 17 mod 5.\n\nLabel:",
                    choices=["direct", "reason", "think", "code"],
                )
                assert res.ok and choice == "reason"
                assert conf is not None and conf > 0.95
                assert margin is not None and margin > 0.90
                lp_req = srv.requests[-1]
                assert lp_req["top_logprobs"] >= 10

        _run(go())

    # When margin is None (only one valid choice token in top_logprobs), require_secondary_confirm=True fires
    def one_tok_responder(payload: dict[str, Any], _e: str) -> dict[str, Any]:
        out = default_responder(payload, "basalt")
        if payload.get("logprobs"):
            out["choices"][0]["logprobs"] = {
                "content": [
                    {
                        "token": "reason",
                        "logprob": -0.05,
                        "top_logprobs": [{"token": "reason", "logprob": -0.05}],
                    }
                ]
            }
        return out

    with MockEngine("basalt", one_tok_responder) as srv:

        async def go2() -> None:
            async with TensorFoldClient(base_url=srv.url) as c:
                dec = await route_task(
                    c,
                    "Compute how many integers divide 36.",
                    require_secondary_confirm=True,
                )
                assert dec.mode == "reason" and dec.escalated
                assert len(srv.requests) == 2  # router + YES/NO confirm

        _run(go2())


def test_reasonforge_deep_escalate_uses_qwen4_sampler_and_xhigh(monkeypatch: pytest.MonkeyPatch) -> None:
    """ReasonForge deep_analytical_escalate must use Qwen4 sampling and allow xhigh (not hardcoded 1.0/'high')."""
    from flash_forge.memory import EpisodicMemory
    from flash_forge.skill_loader import SkillPack

    def prose_only_responder(payload: dict[str, Any], _e: str) -> dict[str, Any]:
        msgs = payload.get("messages") or []
        last_u = str(msgs[-1].get("content", "")) if msgs else ""
        tag_hint = payload.get("reasoning_budget_tokens", 0)
        if tag_hint and int(tag_hint) >= 16384:
            content = "Proof: 17 mod 5 = 2.\n\n\\boxed{2}\nANSWER: 2"
        elif "pal_" in last_u:
            content = "Let me explain without code block: the answer is 2."
        else:
            content = "Analytical sketch: \\boxed{2}\nANSWER: 2"
        return {
            "id": "c1",
            "object": "chat.completion",
            "model": MODEL,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10},
        }

    with MockEngine("basalt", prose_only_responder) as srv:

        async def go() -> None:
            async with TensorFoldClient(base_url=srv.url) as c:
                tr = await solve_reasoning(
                    c,
                    SkillPack(),
                    EpisodicMemory(enabled=False),
                    "Compute the remainder of 17 divided by 5.",
                    num_wave1_streams=2,
                    deep_escalate_budget=26000,
                    enable_wave2=True,
                    max_pal_repairs=0,
                    seed=99,
                )
                assert tr.final_answer == "2"
                deep_reqs = [p for p in srv.requests if p.get("reasoning_budget_tokens") == 26000]
                assert deep_reqs, "deep_analytical_escalate should have fired on 0-PAL"
                dp = deep_reqs[-1]
                assert dp["temperature"] == 0.6 and dp["top_p"] == 0.95 and dp["top_k"] == 20
                assert dp["reasoning_effort"] == "xhigh"
                assert dp["seed"] == 99

        _run(go())


# ------------------------------------------------------------------ <think> parsing
def test_split_inline_think_shapes() -> None:
    assert split_inline_think("<think>r1</think>\n\nans", "", "stop") == ("ans", "r1")
    assert split_inline_think("step a\nstep b</think>\\boxed{7}", "", "stop") == ("\\boxed{7}", "step a\nstep b")
    assert split_inline_think("<think>still going", "", "length") == ("", "still going")
    assert split_inline_think("ans", "r", "stop") == ("ans", "r")
    assert split_inline_think("just text", "", "stop") == ("just text", "")


@pytest.mark.parametrize("engine", ENGINES)
def test_inline_compact_think_is_split_end_to_end(engine: str) -> None:
    def responder(payload: dict[str, Any], _e: str) -> dict[str, Any]:
        return {
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "17 mod 5 is 2</think>\\boxed{2}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 12},
        }

    with MockEngine(engine, responder) as srv:

        async def go() -> None:
            async with TensorFoldClient(base_url=srv.url) as c:
                res = await c.complete(CallSpec(messages=[{"role": "user", "content": "17 mod 5?"}], max_tokens=512))
                assert res.content == "\\boxed{2}"
                assert res.reasoning == "17 mod 5 is 2"
                assert "</think>" not in res.content

        _run(go())


# ------------------------------------------------------------------ stray-call rescue
@pytest.mark.parametrize("engine", ENGINES)
def test_stray_tool_call_is_rescued_into_fenced_code(engine: str) -> None:
    stray = 'Here is the fix.\n<tool_call>{"name": "python", "arguments": {"code": "print(1 + 1)"}}</tool_call>'

    def responder(payload: dict[str, Any], _e: str) -> dict[str, Any]:
        return {
            "choices": [{"index": 0, "message": {"role": "assistant", "content": stray, "reasoning_content": "r"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 12},
        }

    with MockEngine(engine, responder) as srv:

        async def go() -> None:
            async with TensorFoldClient(base_url=srv.url) as c:
                res = await c.complete(CallSpec(messages=[{"role": "user", "content": "fix it"}], max_tokens=512))
                assert "<tool_call>" not in res.content
                assert "```python" in res.content and "print(1 + 1)" in res.content
                assert res.rescued_stray_calls == 1
                assert c.stats_dict().get("rescued_stray_calls") == 1

        _run(go())


# ------------------------------------------------------------------ hardware gating
def test_hardware_profile_for_local_and_lan_hosts() -> None:
    assert infer_hardware_profile("http://[fd00::1]:8080/v1", is_tensorfold=False, is_local_engine=True) == "single_gpu"
    assert infer_hardware_profile("http://gpu-workstation.local:8080/v1", is_tensorfold=True) == "single_gpu"
    assert infer_hardware_profile("http://127.0.0.1:8080/v1", is_tensorfold=False) == "single_gpu"
    assert infer_hardware_profile("https://api.example.com/v1", is_tensorfold=False) == "api"


@pytest.mark.parametrize("engine", ENGINES)
def test_unoracled_code_direct_bypass_uses_qwen4_long_budget_and_seed(engine: str) -> None:
    with MockEngine(engine) as srv:

        async def go() -> None:
            async with FlashForge(ForgeConfig(base_url=srv.url, enable_memory=False, enable_skill_forge=False)) as ff:
                policy = await ff.resolve_hardware_policy()
                assert policy.profile == "single_gpu"
                assert policy.code_without_oracle_escalate is False
                assert policy.direct_code_thinking_budget == 32768
                prompt = "Write a Python function add(a, b) that returns the sum. Implement it efficiently."
                res = await ff.solve(prompt, seed=77)
                assert res.mode == "direct"
                assert res.route_decision is not None
                assert res.route_decision.gate_reason == "hardware_policy_direct_code"
                direct = [p for p in srv.requests if p.get("max_tokens", 0) > 30000]
                assert direct, "direct_code pass should send the long Qwen4 budget"
                p = direct[-1]
                field = "reasoning_budget_tokens" if engine == "basalt" else "thinking_budget"
                assert p[field] == 32768
                assert p["temperature"] == 0.6 and p["top_k"] == 20 and p["top_p"] == 0.95
                assert p["seed"] == 77
                assert not srv.rejections
                _no_loopcd(srv.requests)

        _run(go())


def test_qwen_direct_sampling_profile() -> None:
    assert direct_sampling_for_model("Qwen4-35B-A3B") == (0.6, 0.95, 20)
    assert direct_sampling_for_model("qwen4-35b-a3b-nvfp4") == (0.6, 0.95, 20)
    assert direct_sampling_for_model("inkling-2-mini") == (1.0, 1.0, 0)


# ------------------------------------------------------------------ routing end-to-end
def test_deterministic_guards_including_better_evals_json_fields() -> None:
    mcq = "Which is prime?\nA. 4\nB. 6\nC. 7\nD. 8"
    assert deterministic_pre_route(mcq).gate_reason == "mcq_guard"
    assert deterministic_pre_route("hi").mode == "fast"
    assert deterministic_pre_route("Return only valid JSON with exactly these keys: a, b").mode == "direct"
    be_json = "Solve the finite model. Return one JSON object with exactly the requested fields.\nCompute routes."
    d_be = deterministic_pre_route(be_json)
    assert d_be is not None and d_be.mode == "direct" and d_be.gate_reason == "json_schema_extract_guard"
    # Python coding tasks and scalar numeric tasks should NOT be intercepted by json_extract_guard
    assert deterministic_pre_route("Write a Python 3 function returning JSON-compatible output.") is None
    assert deterministic_pre_route("Compute how many ways exist. Return one number.") is None
    ext = deterministic_pre_route("anything", has_external_tests=True)
    assert ext.mode == "code" and ext.escalated


@pytest.mark.parametrize("engine", ENGINES)
def test_reasonforge_end_to_end(engine: str) -> None:
    with MockEngine(engine) as srv:

        async def go() -> None:
            async with FlashForge(ForgeConfig(base_url=srv.url, enable_memory=False, enable_skill_forge=False)) as ff:
                decision, _ = await ff.route("Compute the remainder when 17 is divided by 5. How many is it?")
                assert decision.mode == "reason", decision
                assert decision.gate_reason == "high_conf_escalate"
                res = await ff.solve("Compute the remainder when 17 is divided by 5.", force_mode="reason")
                assert res.mode == "reason"
                assert "2" in res.answer
                assert not srv.rejections
                _no_loopcd(srv.requests)
                _no_think_stop(srv.requests)

        _run(go())


@pytest.mark.parametrize("engine", ENGINES)
def test_codeforge_end_to_end_with_external_tests(engine: str) -> None:
    tests = "from solution import add\n\ndef test_add():\n    assert add(2, 3) == 5\n    assert add(-1, 1) == 0\n"
    with MockEngine(engine) as srv:

        async def go() -> None:
            async with FlashForge(ForgeConfig(base_url=srv.url, enable_memory=False, enable_skill_forge=False)) as ff:
                res = await ff.solve("Write a Python function add(a, b) returning a + b.", external_test_code=tests, seed=55)
                assert res.mode == "code"
                assert res.route_decision is not None and res.route_decision.gate_reason == "external_test_oracle"
                assert "def add" in (res.code or res.answer)
                w1_reqs = [p for p in srv.requests if p.get("reasoning_budget_tokens") == 14000 or p.get("thinking_budget") == 14000]
                if w1_reqs:
                    assert w1_reqs[0]["temperature"] == 0.6 and w1_reqs[0]["top_k"] == 20
                assert not srv.rejections
                _no_loopcd(srv.requests)

        _run(go())


# ------------------------------------------------------------------ LoopCD + Proxy telemetry
@pytest.mark.parametrize("engine", ENGINES)
def test_loopcd_off_by_default_and_opt_in_only_for_tensorfold(engine: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CORTHEON_ENABLE_LOOPCD", raising=False)
    with MockEngine(engine) as srv:

        async def go() -> None:
            async with TensorFoldClient(base_url=srv.url) as c:
                assert c.loopcd_enabled is False
                await c.complete(CallSpec(messages=[{"role": "user", "content": "x"}], max_tokens=64))
            _no_loopcd(srv.requests)
            async with TensorFoldClient(base_url=srv.url, loopcd_enabled=True, loopcd_logits=0.5) as c:
                await c.complete(CallSpec(messages=[{"role": "user", "content": "x"}], max_tokens=64))
            last = srv.requests[-1]
            if engine == "tensorfold":
                assert last.get("loopcd_logits") == 0.5
            else:
                assert "loopcd_logits" not in last

        _run(go())


def test_loopcd_env_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CORTHEON_ENABLE_LOOPCD", "1")
    c = TensorFoldClient(base_url="http://127.0.0.1:9/v1")
    assert c.loopcd_enabled is True
    asyncio.run(c.close())


@pytest.mark.parametrize("engine", ENGINES)
def test_proxy_passthrough_and_escalated_telemetry(engine: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from flash_forge.proxy import create_app

    monkeypatch.delenv("CORTHEON_ENABLE_LOOPCD", raising=False)
    with MockEngine(engine, serve_props=True, answer_room=8192) as srv:
        app = create_app(upstream_url=srv.url, num_streams=2)
        with TestClient(app) as tc:
            body = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "loopcd_logits": 0.5, "max_tokens": 32}
            r = tc.post("/v1/chat/completions", json=body)
            assert r.status_code == 200, r.text
            assert r.headers.get("X-Cortheon-Gate-Reason") == "raw_upstream_model"

            r2 = tc.post("/v1/chat/completions", json={"model": "cortheon", "messages": [{"role": "user", "content": "hello"}], "loopcd_mode": "on"})
            assert r2.status_code == 200, r2.text
            assert r2.headers.get("X-Cortheon-Route") in ("fast", "direct")

            r3 = tc.post(
                "/v1/chat/completions",
                json={"model": "cortheon:reason", "messages": [{"role": "user", "content": "Compute the remainder when 17 is divided by 5."}], "seed": 123},
            )
            assert r3.status_code == 200, r3.text
            assert r3.headers.get("X-Cortheon-Route") == "reason"
            assert r3.headers.get("X-Cortheon-Gate-Reason") == "forced_mode"
            j3 = r3.json()
            assert j3["usage"]["prompt_tokens_details"]["cached_tokens"] >= 0
            assert j3["usage"]["completion_tokens_details"]["reasoning_tokens"] >= 0
            health = tc.get("/health").json()
            assert health["upstream_model"] == MODEL
        _no_loopcd(srv.requests)
        assert srv.requests[0]["model"] == MODEL


# ------------------------------------------------------------------ validation harness E2E
def test_grade_aime_prose_and_validation_harness_e2e(tmp_path: Path) -> None:
    from bench.run_basalt_qwen4_validation import ValidationItem, grade_item, main as bench_main

    aime_item = ValidationItem(
        id="aime_1",
        suite="aime26",
        area="math",
        difficulty=5,
        system_prompt="",
        turns=["Find x."],
        grader={"type": "aime", "answer": "277"},
    )
    ok_prose, det_prose = grade_item(aime_item, "## Proof\nTherefore $m+n = \\boxed{277}$.")
    assert ok_prose, det_prose
    ok_bad, _ = grade_item(aime_item, "## Proof\nTherefore $\\boxed{276}$.")
    assert not ok_bad

    packs_dir = tmp_path / "packs"
    packs_dir.mkdir()
    coding_row = {
        "id": "coding_test-01",
        "area": "coding",
        "difficulty": 4,
        "system_prompt": "Implement add(a, b) in Python.",
        "turns": ["Write a Python function add(a, b) returning a + b."],
        "oracle_answer": "```python\ndef add(a, b):\n    return a + b\n```",
        "grader": {"type": "python_tests", "function_name": "add", "tests": [{"args": [2, 3], "expected": 5}, {"args": [-1, 1], "expected": 0}]},
    }
    reason_row = {
        "id": "reasoning_test-01",
        "area": "reasoning",
        "difficulty": 4,
        "system_prompt": "Return only the integer answer.",
        "turns": ["how_many_test"],
        "oracle_answer": "111",
        "grader": {"type": "exact", "case_sensitive": True, "expected": "111"},
    }
    (packs_dir / "coding_unit.jsonl").write_text(json.dumps(coding_row) + "\n", encoding="utf-8")
    (packs_dir / "reasoning_unit.jsonl").write_text(json.dumps(reason_row) + "\n", encoding="utf-8")

    out_dir = tmp_path / "run_out"
    with MockEngine("basalt", serve_props=True, answer_room=8192, serve_metrics=True) as srv:
        rc = bench_main(
            [
                "--url", srv.url,
                "--better-evals-packs-dir", str(packs_dir),
                "--inference-seed", "42",
                "--basalt-answer-room", "8192",
                "--base-concurrency", "2",
                "--cortheon-concurrency", "2",
                "--out-dir", str(out_dir),
            ]
        )
        assert rc == 0
        assert not srv.rejections
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["inference_seed"] == 42
        assert summary["basalt_prompt_cache_root"] == 128
        assert summary["base_concurrency"] == 2
        assert summary["cortheon_concurrency"] == 2
        assert summary["preflight"]["router_probe"]["ok"]
        assert summary["preflight"]["router_probe"]["mode"] == "code"
        assert summary["preflight"]["long_code_router_probe"]["ok"]
        assert summary["preflight"]["long_code_router_probe"]["mode"] == "code"
        assert summary["preflight"]["prefix_cache_probe"]["pass1_ok"]
        assert summary["preflight"]["prefix_cache_probe"]["pass2_ok"]
        assert summary["preflight"]["prefix_cache_probe"]["pass2_cached_tokens"] == 12
        assert summary["preflight"]["shared_sys_prefix_probe"]["pass2_ok"]
        assert summary["preflight"]["shared_sys_prefix_probe"]["pass2_cached_tokens"] == 12
        assert summary["preflight"]["warm_fanout_prefix_probe"]["pass2_ok"]
        assert summary["preflight"]["warm_fanout_prefix_probe"]["pass2_cached_tokens"] == 12
        assert summary["pooled"]["paired_n"] == 2
        assert summary["pooled"]["n11"] == 2
        assert (out_dir / "REPORT.md").exists()
        coding_suite = next(s for s in summary["suites"] if s["suite"] == "better_evals_coding")
        assert coding_suite["base_basalt"]["outer_concurrency"] == 2
        assert coding_suite["cortheon"]["outer_concurrency"] == 2
        assert coding_suite["prometheus"]["base_basalt"]["draft_accept_rate"] == pytest.approx(0.75)
        assert coding_suite["prometheus"]["base_basalt"]["prefix_cache_hit_rate"] == pytest.approx(0.4)

        # Resume should not re-issue item POSTs when outputs already exist
        posts_before = len(srv.requests)
        rc2 = bench_main(
            [
                "--url", srv.url,
                "--better-evals-packs-dir", str(packs_dir),
                "--inference-seed", "42",
                "--out-dir", str(out_dir),
                "--resume",
            ]
        )
        assert rc2 == 0
        # 9 preflight probes (router, long_code_router, budget, prefix x2, shared_sys x2, warm_fanout x2) + prometheus GETs
        assert len(srv.requests) == posts_before + 9


# ------------------------------------------------------------------ sandbox
def test_strict_sandbox_fails_closed_without_bwrap(monkeypatch: pytest.MonkeyPatch) -> None:
    from flash_forge import sandbox

    monkeypatch.setattr(sandbox, "sandbox_backend", lambda **_: "subprocess-rlimit")
    monkeypatch.setenv("CORTHEON_STRICT_SANDBOX", "1")
    res = sandbox.run_python("print('should not run')", timeout_s=5)
    assert not res.ok and "strict sandbox required" in res.stderr
    monkeypatch.delenv("CORTHEON_STRICT_SANDBOX")
    res2 = sandbox.run_python("print(6 * 7)", timeout_s=10)
    assert res2.ok and "42" in res2.stdout


def test_sandbox_runs_sympy_and_z3() -> None:
    from flash_forge.sandbox import run_python

    code = (
        "import sympy as sp\nx = sp.symbols('x')\nprint(sp.solve(x**2 - 4, x))\n"
        "import z3\ns = z3.Solver(); a = z3.Int('a'); s.add(a * 3 == 21); s.check(); print(s.model()[a])\n"
    )
    res = run_python(code, timeout_s=60)
    assert res.ok, res.stderr
    assert re.search(r"\[-2, 2\]", res.stdout) and "7" in res.stdout


def test_load_lcb_hard_items_and_grade(tmp_path: Path) -> None:
    from bench.run_basalt_qwen4_validation import grade_item, load_lcb_hard_items

    lcb_file = tmp_path / "lcbh.json"
    lcb_file.write_text(
        json.dumps(
            [
                {
                    "question_id": "arc196_d",
                    "question_title": "Roadway",
                    "platform": "atcoder",
                    "question_content": "Print twice the integer read from stdin.",
                    "starter_code": "",
                    "public_test_cases": json.dumps([{"input": "3\n", "output": "6\n"}]),
                    "private_test_cases": json.dumps([{"input": "21\n", "output": "42\n"}]),
                }
            ]
        ),
        encoding="utf-8",
    )
    items = load_lcb_hard_items(lcb_file, limit=1)
    assert len(items) == 1
    assert items[0].id == "arc196_d"
    assert items[0].suite == "lcb_hard"
    assert "Print twice the integer" in items[0].turns[0]
    ok, detail = grade_item(items[0], "```python\nprint(int(input()) * 2)\n```")
    assert ok, detail
    bad_ok, _ = grade_item(items[0], "```python\nprint(int(input()) + 1)\n```")
    assert not bad_ok


# ------------------------------------------------------------------ Zero-LoRA Basalt scaling, prefix cache & router fixes
def test_gb10_c4_unlocks_codeforge_while_nonscaling_bypasses() -> None:
    from flash_forge.hardware import ScalingCurve, build_parallelism_policy

    gb10_curve = ScalingCurve(c1_tok_s=109.27, c2_tok_s=139.70, c4_tok_s=190.17, source="probe:gb10")
    assert gb10_curve.speedup_c2 < 1.50
    assert gb10_curve.speedup_c4 >= 1.65
    pol_gb10 = build_parallelism_policy("single_gpu", num_streams=4, deep=False, scaling=gb10_curve)
    assert pol_gb10.code_without_oracle_escalate is True
    assert pol_gb10.code_streams == 2

    non_scaling = ScalingCurve(c1_tok_s=100.0, c2_tok_s=120.0, c4_tok_s=155.0, source="probe:non_scaling")
    pol_ns = build_parallelism_policy("single_gpu", num_streams=4, deep=False, scaling=non_scaling)
    assert pol_ns.code_without_oracle_escalate is False


def test_extract_choice_from_text_case_and_length_resilience() -> None:
    choices = ["direct", "reason", "think", "code", "fast"]
    assert TensorFoldClient._extract_choice_from_text("Code", "stop", choices) == "code"
    assert TensorFoldClient._extract_choice_from_text("Category: REASON.", "stop", choices) == "reason"
    assert TensorFoldClient._extract_choice_from_text("code\nHere is Python code...", "length", choices) == "code"
    assert TensorFoldClient._extract_choice_from_text("Reason: modular arithmetic", "length", choices) == "reason"
    assert TensorFoldClient._extract_choice_from_text("```python\ndef solve():\n    pass", "length", choices) == ""
    assert TensorFoldClient._extract_choice_from_text("To solve this competitive programming task...", "length", choices) == ""


def test_decide_choice_with_confidence_retries_hijacked_router_call() -> None:
    import math

    def hijacked_then_letter(payload: dict[str, Any], engine: str) -> dict[str, Any]:
        msgs = payload.get("messages") or []
        sys_txt = str(msgs[0].get("content", "")) if msgs else ""
        if "Reply with ONLY one single character" in sys_txt:
            return {
                "id": "chatcmpl-retry",
                "object": "chat.completion",
                "model": MODEL,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "C"},
                        "finish_reason": "stop",
                        "logprobs": {
                            "content": [
                                {
                                    "token": "C",
                                    "logprob": math.log(0.88),
                                    "top_logprobs": [
                                        {"token": "C", "logprob": math.log(0.88)},
                                        {"token": "D", "logprob": math.log(0.10)},
                                    ],
                                }
                            ]
                        },
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 1, "total_tokens": 51},
            }
        # Simulate unfenced code hijack hitting max_tokens=64 on primary non-grammar router call
        return {
            "id": "chatcmpl-hijack",
            "object": "chat.completion",
            "model": MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "```python\nimport sys\nprint(0)\n```"},
                    "finish_reason": "length",
                    "logprobs": {"content": [{"token": "```", "logprob": -0.1, "top_logprobs": []}]},
                }
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 64, "total_tokens": 114},
        }

    with MockEngine("basalt", responder=hijacked_then_letter) as srv:

        async def go() -> None:
            from flash_forge.hardware import ScalingCurve

            gb10 = ScalingCurve(c1_tok_s=109.0, c2_tok_s=139.0, c4_tok_s=190.0, source="gb10")
            async with FlashForge(
                ForgeConfig(base_url=srv.url, scaling_curve=gb10, enable_memory=False, enable_skill_forge=False)
            ) as ff:
                long_prompt = (
                    "Solve this competitive programming task.\n"
                    + "Output ONLY one complete, self-contained Python 3 code block."
                )
                dec, _ = await ff.route(long_prompt)
                assert dec.mode == "code"
                assert dec.escalated is True
                assert dec.gate_reason == "high_conf_escalate"
                assert dec.confidence is not None and dec.confidence > 0.85
                assert dec.margin is not None and dec.margin > 0.70
                assert any("<user_request>" in str(r["messages"][-1]["content"]) for r in srv.requests)
                assert any("Reply with ONLY one single character" in str(r["messages"][0]["content"]) for r in srv.requests)

        _run(go())


def test_gate_confidence_060_unlocks_mid_conf_math_while_preserving_json_guard() -> None:
    import math

    assert ForgeConfig().gate_min_confidence == pytest.approx(0.60)

    def mid_conf_responder(payload: dict[str, Any], engine: str) -> dict[str, Any]:
        msgs = payload.get("messages") or []
        txt = " ".join(str(m.get("content", "")) for m in msgs)
        if "Output exactly one label" in txt:
            return {
                "id": "chatcmpl-mid",
                "object": "chat.completion",
                "model": MODEL,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "reason"},
                        "finish_reason": "stop",
                        "logprobs": {
                            "content": [
                                {
                                    "token": "reason",
                                    "logprob": math.log(0.75),
                                    "top_logprobs": [
                                        {"token": "reason", "logprob": math.log(0.75)},
                                        {"token": "direct", "logprob": math.log(0.20)},
                                    ],
                                }
                            ]
                        },
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 1, "total_tokens": 51},
            }
        return default_responder(payload, engine)

    with MockEngine("basalt", responder=mid_conf_responder) as srv:

        async def go() -> None:
            async with TensorFoldClient(base_url=srv.url) as client:
                dec = await route_task(client, "Compute how many integers x in [1, 1000] satisfy x^2 == 1 (mod 15).")
                assert dec.mode == "reason"
                assert dec.escalated is True
                assert dec.gate_reason == "high_conf_escalate"

                json_dec = await route_task(
                    client,
                    "Compute variance and return one JSON object with exactly the requested fields.",
                )
                assert json_dec.mode == "direct"
                assert json_dec.escalated is False
                assert json_dec.gate_reason == "json_schema_extract_guard"

        _run(go())


def test_basalt_prompt_cache_shared_system_turn_and_warm_prefix() -> None:
    from flash_forge.code_forge import solve_code
    from flash_forge.memory import EpisodicMemory
    from flash_forge.skill_loader import SkillPack

    with MockEngine("basalt", serve_props=True, answer_room=8192) as srv:

        async def go() -> None:
            async with TensorFoldClient(base_url=srv.url) as client:
                await client.probe()
                assert client.caps.prompt_cache is True

                srv.requests.clear()
                await solve_reasoning(
                    client,
                    SkillPack(),
                    EpisodicMemory(enabled=False),
                    "Compute the remainder when 17 is divided by 5.",
                    num_wave1_streams=2,
                    enable_wave2=False,
                    max_pal_repairs=0,
                    pal_think_budget=700,
                )
                assert srv.requests[0]["max_tokens"] == 1
                assert srv.requests[0]["reasoning_budget_tokens"] == 0
                warm_eff = srv.requests[0]["reasoning_effort"]
                assert warm_eff == srv.requests[1]["reasoning_effort"]
                assert srv.requests[0]["messages"][0]["role"] == "system"
                assert "PROBLEM:\nCompute the remainder" in srv.requests[0]["messages"][1]["content"]
                w1_reqs = srv.requests[1:3]
                assert all(len(r["messages"]) == 4 and r["messages"][2]["role"] == "assistant" for r in w1_reqs)
                assert all(r["messages"][:2] == srv.requests[0]["messages"] for r in w1_reqs)
                assert "PROTOCOL (" in w1_reqs[0]["messages"][3]["content"]

                srv.requests.clear()
                await solve_code(
                    client,
                    SkillPack(),
                    EpisodicMemory(enabled=False),
                    "Write a Python function add(a, b) returning a + b.",
                    external_test_code="from solution import add\ndef test_a(): assert add(1, 2) == 3\n",
                    num_wave1_streams=2,
                    enable_redteam=False,
                    enable_wave3=False,
                    max_code_repairs=0,
                    impl_think_budget=700,
                    native_sampler=True,
                )
                assert srv.requests[0]["max_tokens"] == 1
                assert srv.requests[0]["reasoning_budget_tokens"] == 0
                assert srv.requests[0]["reasoning_effort"] == "high"
                assert srv.requests[0]["reasoning_effort"] == srv.requests[1]["reasoning_effort"]
                assert srv.requests[0]["messages"][0]["role"] == "system"
                assert "PROBLEM:\nWrite a Python function add" in srv.requests[0]["messages"][1]["content"]
                cf_w1 = srv.requests[1:3]
                assert all(len(r["messages"]) == 4 and r["messages"][2]["role"] == "assistant" for r in cf_w1)
                assert all(r["messages"][:2] == srv.requests[0]["messages"] for r in cf_w1)
                assert "ROLE (" in cf_w1[0]["messages"][3]["content"]

        _run(go())


def test_build_cortheon_forge_pool_shares_preflight_curve_without_probe_collision(monkeypatch: pytest.MonkeyPatch) -> None:
    from bench.run_basalt_qwen4_validation import _build_cortheon_forge_pool
    from flash_forge.hardware import ScalingCurve

    probe_calls = 0

    async def fake_probe(client: TensorFoldClient, **kwargs: Any) -> ScalingCurve:
        nonlocal probe_calls
        probe_calls += 1
        return ScalingCurve(c1_tok_s=107.7, c2_tok_s=139.4, c4_tok_s=189.6, source="sequential_probe")

    monkeypatch.setattr("flash_forge.engine.probe_live_scaling", fake_probe)

    with MockEngine("basalt", serve_props=True, answer_room=8192) as srv:

        async def go() -> None:
            nonlocal probe_calls
            base_cfg = ForgeConfig(
                base_url=srv.url,
                num_streams=4,
                enable_memory=False,
                auto_probe_hardware=True,
                hardware_profile="auto",
                basalt_answer_room="8192",
            )
            # Case 1: Preflight already probed -> 0 extra probes inside pool init
            forges, _, policy = await _build_cortheon_forge_pool(
                base_cfg,
                concurrency=3,
                preflight_scaling={"c1_tok_s": 107.74, "c2_tok_s": 139.43, "c4_tok_s": 189.59},
            )
            try:
                assert probe_calls == 0
                assert policy is not None
                assert policy["code_without_oracle_escalate"] is True
                assert policy["code_streams"] == 2
                assert policy["scaling_source"] == "preflight_probe"
                assert all(ff._hardware_policy is not None for ff in forges)
                assert all(ff._hardware_policy.code_without_oracle_escalate is True for ff in forges)
                assert all(ff.config.auto_probe_hardware is False for ff in forges)
            finally:
                for ff in forges:
                    await ff.__aexit__(None, None, None)

            # Case 2: No preflight scaling passed -> probes sequentially at most ONCE across all workers
            probe_calls = 0
            forges2, _, policy2 = await _build_cortheon_forge_pool(
                base_cfg,
                concurrency=3,
                preflight_scaling=None,
            )
            try:
                assert probe_calls == 1
                assert policy2 is not None
                assert policy2["code_without_oracle_escalate"] is True
                assert policy2["code_streams"] == 2
                assert all(ff._hardware_policy is not None and ff._hardware_policy.code_without_oracle_escalate for ff in forges2)
            finally:
                for ff in forges2:
                    await ff.__aexit__(None, None, None)

        _run(go())


# ------------------------------------------------------------------ High-throughput single-GPU unlock & synthetic repair guards
def test_hardware_pro6000_abs_c4_throughput_unlocks_code_without_oracle() -> None:
    from flash_forge.hardware import ScalingCurve, build_parallelism_policy

    pro6000_low_ratio = ScalingCurve(c1_tok_s=310.0, c2_tok_s=390.0, c4_tok_s=450.0, source="pro6000_mock")
    pol_unlock = build_parallelism_policy("single_gpu", scaling=pro6000_low_ratio, num_streams=4)
    assert pol_unlock.code_without_oracle_escalate is True
    assert pol_unlock.code_streams == 2

    slow_low_ratio = ScalingCurve(c1_tok_s=200.0, c2_tok_s=260.0, c4_tok_s=310.0, source="slow_mock")
    pol_locked = build_parallelism_policy("single_gpu", scaling=slow_low_ratio, num_streams=4)
    assert pol_locked.code_without_oracle_escalate is False


class _ScriptedCodeMockClient:
    """Minimal scripted client matching TensorFoldClient.batch/complete/pairwise_vote for CodeForge tests."""

    def __init__(self, responses: dict[str, str]) -> None:
        self._responses = responses
        self.tags: list[str] = []
        self.pairwise_calls = 0

    async def probe(self) -> Any:
        return None

    async def complete(self, spec: CallSpec) -> Any:
        from flash_forge.client import CompletionResult

        self.tags.append(spec.tag)
        txt = self._responses.get(spec.tag, "")
        if not txt:
            for k, v in self._responses.items():
                if spec.tag.startswith(k):
                    txt = v
                    break
        return CompletionResult(
            content=txt,
            reasoning="",
            finish_reason="stop",
            prompt_tokens=10,
            completion_tokens=10,
            reasoning_tokens=0,
            cached_tokens=0,
            latency_s=0.01,
            tag=spec.tag,
        )

    async def batch(self, specs: list[CallSpec]) -> list[Any]:
        return [await self.complete(s) for s in specs]

    async def pairwise_vote(self, rubric_ab: str, rubric_ba: str, tag_prefix: str = "judge") -> str:
        self.pairwise_calls += 1
        return "A"


def test_codeforge_unanimous_synthetic_type_mismatch_quarantines_and_skips_wave2(tmp_path: Path) -> None:
    from flash_forge.code_forge import solve_code
    from flash_forge.memory import EpisodicMemory
    from flash_forge.skill_loader import SkillPack

    client = _ScriptedCodeMockClient(
        {
            "w1_radically_simple": "```python\ndef add(a, b):\n    return a + b\n```",
            "w1_first_principles": "```python\ndef add(a, b):\n    return int(a) + int(b)\n```",
            "w1_edge_skeptic": "```python\ndef add(a, b):\n    return a + b\n```",
            # Synthetic oracle mis-calls add() with 3 args -> unanimous TypeError across Wave 1
            "w1_spec_oracle": "```python\ndef test_broken_sig():\n    assert add(1, 2, 3) == 6\n```",
        }
    )
    mem = EpisodicMemory(db_path=tmp_path / "mem_te.db")
    try:
        trace = asyncio.run(
            solve_code(
                client,  # type: ignore[arg-type]
                SkillPack(),
                mem,
                "Implement `def add(a: int, b: int) -> int:` returning their sum.",
                num_wave1_streams=4,
            )
        )
    finally:
        mem.close()

    assert trace.repair_early_stopped is True
    assert trace.repair_early_stop_reason == "unanimous_synthetic_type_mismatch"
    assert trace.wave2_triggered is False
    assert "test_broken_sig" in trace.dropped_bad_oracle_tests
    assert not any(t.startswith("w2_") for t in client.tags)


def test_codeforge_bounded_repair_early_stops_on_repeated_error(tmp_path: Path) -> None:
    from flash_forge.code_forge import solve_code
    from flash_forge.memory import EpisodicMemory
    from flash_forge.skill_loader import SkillPack

    oracle = "```python\ndef test_norm():\n    assert compute(3) == 9\n```"
    bad_sol = "```python\ndef compute(x):\n    return x * 2\n```"
    client = _ScriptedCodeMockClient(
        {
            "w1_radically_simple": bad_sol,
            "w1_first_principles": bad_sol,
            "w1_edge_skeptic": bad_sol,
            "w1_spec_oracle": oracle,
            "s2_redteam_edge": "```python\n```",
            "w2_radically_simple": bad_sol,
            "w2_surgical_fix": bad_sol,
            "w2_clean_rewrite": bad_sol,
            "judge_": "UNKNOWN",
        }
    )
    mem = EpisodicMemory(db_path=tmp_path / "mem_rep.db")
    try:
        trace = asyncio.run(
            solve_code(
                client,  # type: ignore[arg-type]
                SkillPack(),
                mem,
                "Implement `def compute(x: int) -> int:`.",
                num_wave1_streams=4,
                max_synthetic_repair_rounds=1,
            )
        )
    finally:
        mem.close()

    assert trace.wave2_triggered is True
    assert trace.repair_early_stopped is True
    assert trace.repair_early_stop_reason in ("repeated_synthetic_error", "no_wave2_progress")
    assert not any(t.startswith("w3_") for t in client.tags)


def test_codeforge_hc2_unanimous_fastpath_skips_spec_audit(tmp_path: Path) -> None:
    from flash_forge.code_forge import solve_code
    from flash_forge.memory import EpisodicMemory
    from flash_forge.skill_loader import SkillPack

    sol = "```python\ndef inc(x):\n    return x + 1\n```"
    oracle = (
        "```python\n"
        "def test_a(): assert inc(1) == 2\n"
        "def test_b(): assert inc(5) == 6\n"
        "def diff_probe(): return {'x': inc(0), 'y': inc(2)}\n"
        "```"
    )
    client = _ScriptedCodeMockClient(
        {
            "w1_radically_simple": sol,
            "w1_first_principles": sol + "\n# alt",
            "w1_spec_oracle": oracle,
        }
    )
    mem = EpisodicMemory(db_path=tmp_path / "mem_hc2.db")
    try:
        trace = asyncio.run(
            solve_code(
                client,  # type: ignore[arg-type]
                SkillPack(),
                mem,
                "Implement `def inc(x: int) -> int:` returning `x + 1`.",
                num_wave1_streams=3,
                enable_redteam=False,
            )
        )
    finally:
        mem.close()

    assert trace.verified is True
    assert trace.unanimous_fastpath is True
    assert not any(t.startswith("spec_audit") for t in client.tags)


def test_codeforge_stdin_mode_unaffected_by_unoracled_synthetic_guards(tmp_path: Path) -> None:
    from flash_forge.code_forge import solve_code
    from flash_forge.memory import EpisodicMemory
    from flash_forge.skill_loader import SkillPack

    stdin_problem = (
        "Read an integer N from standard input and print 2*N.\n"
        "### Sample Input 1\n```\n3\n```\n"
        "### Sample Output 1\n```\n6\n```\n\n"
        "### Sample Input 2\n```\n5\n```\n"
        "### Sample Output 2\n```\n10\n```\n"
    )
    client = _ScriptedCodeMockClient(
        {
            "w1_radically_simple": "```python\nimport sys\nprint(int(sys.stdin.read().strip()) + 1)\n```",
            "w1_first_principles": "```python\nimport sys\nprint(int(sys.stdin.read().strip()) + 2)\n```",
            "w1_edge_skeptic": "```python\nimport sys\nprint(0)\n```",
            "w1_alt_algorithm": "```python\nimport sys\nprint(1)\n```",
            "w2_radically_simple": "```python\nimport sys\nprint(int(sys.stdin.read().strip()) * 2)\n```",
            "w2_surgical_fix": "```python\nimport sys\nn = int(sys.stdin.read().strip())\nprint(n + n)\n```",
            "w2_clean_rewrite": "```python\nimport sys\nprint(int(sys.stdin.read().strip()) << 1)\n```",
        }
    )
    mem = EpisodicMemory(db_path=tmp_path / "mem_stdin.db")
    try:
        trace = asyncio.run(
            solve_code(
                client,  # type: ignore[arg-type]
                SkillPack(),
                mem,
                stdin_problem,
                num_wave1_streams=4,
                max_code_repairs=0,
                enable_brute_fuzz=False,
            )
        )
    finally:
        mem.close()

    assert trace.sample_first_mode is True
    assert trace.wave2_triggered is True
    assert trace.repair_early_stopped is False
    assert trace.verified is True
