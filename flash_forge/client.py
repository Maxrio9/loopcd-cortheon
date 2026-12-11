"""Async TensorFold-native client exploiting deduplicated B=2..16 MoE batching,
prompt caching, libtfgrammar structured outputs, thinking budgets, and loop_guard.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import ipaddress
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Callable, Iterator, Optional
from urllib.parse import urlparse

import httpx

from .stray_rescue import rescue_stray_tool_calls


_REASONING_MODEL_ID_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:deepseek|ds\d|r1|qwq|qwen3|qwen[-_]?4(?:[^a-z0-9]|$)|glm[-_]?5|nemotron|inkling|o[134](?:[-_]|$)|thinking|reasoner|gemma[-_]?4|bonsai)",
    re.IGNORECASE,
)

_QWEN4_MODEL_ID_RE = re.compile(
    r"(?:^|[^a-z0-9])qwen[-_]?4(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)


_TENSORFOLD_CAP_KEYS = frozenset(
    {
        "structures",
        "thinking_budget",
        "reasoning_optional",
        "thinking_switch",
        "loop_guard",
        "answer_limit",
        "prompt_cache",
        "decides",
    }
)


# Qwen4 (Basalt `Qwen4` dialect) writes thinking compactly: the generation prompt already ends with
# `<think>`, so a server without a reasoning parser returns `...reasoning</think>answer` (no opening tag).
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"

# Basalt (`serve/frontend.py` EFFORT) accepts these spellings for thinking-enabled requests.
# Omit "minimal": Basalt `Service.minimal_off()` treats "minimal" as enable_thinking=False for Qwen4.
BASALT_EFFORTS: tuple[str, ...] = ("none", "low", "medium", "high", "xhigh", "max")


def loopcd_enabled_from_env() -> bool:
    """LoopCD is OFF unless explicitly opted in (`--enable-loopcd` or CORTHEON_ENABLE_LOOPCD=1)."""
    return os.environ.get("CORTHEON_ENABLE_LOOPCD", "").strip().lower() in ("1", "true", "yes")


def strip_loopcd_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """Remove any `loopcd*` request field so standard OpenAI-compatible servers never see it."""
    for key in [k for k in payload if str(k).lower().startswith("loopcd")]:
        payload.pop(key, None)
    return payload


def basalt_answer_room_from_env() -> str:
    """Return configured Basalt `--answer-room` ('auto', '0', or a positive integer string)."""
    val = os.environ.get("CORTHEON_BASALT_ANSWER_ROOM", "auto").strip().lower()
    return val or "auto"


def _basalt_min_max_tokens_for_budget(thinking_budget: int, answer_room: str = "auto") -> int:
    """Compute minimum `max_tokens` so Basalt's `answer_budget` does not clamp `thinking_budget`."""
    b = int(thinking_budget)
    if b <= 0:
        return 0
    room_norm = str(answer_room or "auto").strip().lower()
    if room_norm in ("0", "none", "off", "false"):
        return b
    if room_norm == "auto":
        # Basalt auto reserve (when max_new >= 32): min(max(512, max_new // 4), max_new // 2).
        return max((4 * b + 2) // 3, b + 512 if b > 512 else b * 2)
    try:
        fixed = int(room_norm)
    except ValueError:
        return max((4 * b + 2) // 3, b + 512 if b > 512 else b * 2)
    if fixed <= 0:
        return b
    return b + fixed


def split_inline_think(content: str, reasoning: str, finish_reason: str) -> tuple[str, str]:
    """Separate inline `<think>...</think>` reasoning from the answer.

    Handles the three shapes Qwen-family servers return when no reasoning parser splits
    `reasoning_content` out: `<think>r</think>a`, compact `r</think>a` (prompt ended in `<think>`),
    and an unterminated `<think>r...` cut by the length limit (all reasoning, no answer).
    A response that already carries `reasoning_content` is returned unchanged.
    """
    _ = finish_reason
    if reasoning or not content:
        return content, reasoning
    close = content.rfind(_THINK_CLOSE)
    if close >= 0:
        head = content[:close]
        answer = content[close + len(_THINK_CLOSE):]
        open_idx = head.find(_THINK_OPEN)
        if open_idx >= 0:
            head = head[open_idx + len(_THINK_OPEN):]
        return answer.lstrip("\n"), head.strip()
    stripped = content.lstrip()
    if stripped.startswith(_THINK_OPEN):
        # Unterminated thinking: everything is reasoning (typically finish_reason == "length").
        return "", stripped[len(_THINK_OPEN):].strip()
    return content, reasoning


def _looks_like_reasoning_model(model_id: str) -> bool:
    """Heuristic prior for reasoning models on generic OpenAI-compatible backends
    that omit TensorFold's `/v1/models` capability metadata.
    """
    return bool(model_id and _REASONING_MODEL_ID_RE.search(model_id))


def _is_qwen4_model(model_id: str) -> bool:
    """True for Qwen4 checkpoints, whose generic OpenAI-compatible efforts omit medium/minimal."""
    return bool(model_id and _QWEN4_MODEL_ID_RE.search(model_id))


_QWEN_SAMPLING_RE = re.compile(r"qwen[-_]?[34]", re.IGNORECASE)
_QWEN4_RE = re.compile(r"qwen[-_]?4", re.IGNORECASE)


def direct_sampling_for_model(model_id: str) -> tuple[float, float, int]:
    """Return `(temperature, top_p, top_k)` tuned for direct/deep long-horizon calls on `model_id`."""
    if model_id and _QWEN_SAMPLING_RE.search(model_id):
        return 0.6, 0.95, 20
    return 1.0, 1.0, 0


def _is_loopback_url(url: str) -> bool:
    """Return True when *url* targets localhost or an IPv4/IPv6 loopback address.

    ``httpx`` trusts ``HTTP_PROXY`` / ``HTTPS_PROXY`` by default. Local inference
    servers should skip that proxy; remote endpoints should keep it.
    """
    if not url:
        return False
    try:
        host = urlparse(url).hostname
    except ValueError:
        return False
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    # Older supported Python releases don't delegate mapped IPv6 addresses here.
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped.is_loopback
    return address.is_loopback


@dataclass
class ModelCapabilities:
    model_id: str
    context_length: int = 32768
    structures: bool = False
    thinking_budget: bool = False
    reasoning: bool = False
    reasoning_optional: bool = True
    thinking_switch: bool = False
    loop_guard: bool = False
    answer_limit: bool = False
    prompt_cache: bool = False
    logprobs: bool = False
    decides: bool = False
    supported_efforts: list[str] = field(default_factory=list)


@dataclass
class CompletionResult:
    content: str
    reasoning: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cached_tokens: int
    latency_s: float
    raw_error: Optional[str] = None
    tag: str = ""
    first_token_logprob: Optional[float] = None
    top_logprobs: list[dict[str, Any]] = field(default_factory=list)
    rescued_stray_calls: int = 0

    @property
    def ok(self) -> bool:
        return self.raw_error is None

    def json_payload(self) -> Optional[dict[str, Any]]:
        """Parse JSON from content with defensive extraction."""
        text = (self.content or "").strip()
        if not text:
            return None
        try:
            obj = json.loads(text)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            # Fallback: grab outermost JSON object
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end > start:
                try:
                    obj = json.loads(text[start : end + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    return None
            return None


@dataclass
class CallSpec:
    messages: list[dict[str, str]]
    tag: str = ""
    max_tokens: int = 4096
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    min_p: Optional[float] = None
    seed: Optional[int] = None
    enable_thinking: bool = True
    thinking_budget: Optional[int] = None
    reasoning_effort: Optional[str] = None
    json_schema: Optional[dict[str, Any]] = None
    schema_name: str = "response"
    guided_choice: Optional[list[str]] = None
    grammar_budget: bool = True
    loop_guard: bool = True
    stop: Optional[list[str]] = None
    logprobs: bool = False
    top_logprobs: Optional[int] = None


@dataclass
class UsageScope:
    """Isolated per-solve usage & cancellation accounting (safe across concurrent proxy solves)."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    cancelled_calls: int = 0
    partial_completion_tokens: int = 0
    rescued_stray_calls: int = 0

    @property
    def usage_complete(self) -> bool:
        return self.cancelled_calls == 0

    def reset(self) -> None:
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.cached_tokens = 0
        self.cancelled_calls = 0
        self.partial_completion_tokens = 0
        self.rescued_stray_calls = 0

    def to_dict(self) -> dict[str, int]:
        out = {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cached_tokens": self.cached_tokens,
            "cancelled_calls": self.cancelled_calls,
        }
        if self.partial_completion_tokens > 0:
            out["partial_completion_tokens"] = self.partial_completion_tokens
        if self.rescued_stray_calls > 0:
            out["rescued_stray_calls"] = self.rescued_stray_calls
        return out


class TensorFoldClient:
    """Async HTTP client tuned for TensorFold native Metal/CUDA servers."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_s: float = 360.0,
        max_parallel: int = 8,
        loopcd_enabled: Optional[bool] = None,
        loopcd_logits: Optional[float] = None,
        basalt_answer_room: Optional[str] = None,
        stream: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        # LoopCD is deactivated by default: no `loopcd*` field is ever sent unless opted in.
        self.loopcd_enabled = loopcd_enabled_from_env() if loopcd_enabled is None else bool(loopcd_enabled)
        self.loopcd_logits = loopcd_logits
        self._basalt_answer_room_explicit = basalt_answer_room is not None
        self._basalt_answer_room = (
            str(basalt_answer_room).strip() if basalt_answer_room is not None else basalt_answer_room_from_env()
        )
        self._basalt_fit_max_tokens: bool = False
        self.requested_model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_parallel = max_parallel
        self.stream = bool(stream)
        self._sem = asyncio.Semaphore(max_parallel)
        self._caps: Optional[ModelCapabilities] = None
        # Adaptive runtime flags for generic OpenAI-compatible backends (oMLX, vLLM, SGLang, llama.cpp, Ollama, LM Studio)
        self._observed_reasoning: bool = False
        self._reasoning_token_floor: int = 0
        self._chat_template_kwargs_rejected: bool = False
        self._reasoning_effort_rejected: bool = False
        self._structures_rejected: bool = False
        self._logprobs_rejected: bool = False
        self._stream_options_rejected: bool = False
        # llama-server (`owned_by=llamacpp`) hard-caps reasoning via reasoning_budget_tokens.
        # Older builds reject that field; once seen, fall back to soft effort + max_tokens headroom.
        self._is_llamacpp: bool = False
        # Basalt (`owned_by=basalt`) also hard-caps thinking via reasoning_budget_tokens
        # and reserves answer room inside max_tokens via Service.answer_budget.
        self._is_basalt: bool = False
        self._reasoning_budget_tokens_rejected: bool = False
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._http = httpx.AsyncClient(
            headers=headers,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            timeout=httpx.Timeout(timeout_s, connect=10.0),
            trust_env=not _is_loopback_url(self.base_url),
        )
        # Running telemetry (client-level cumulative + ContextVar-scoped per-solve accounting)
        self.total_calls = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_cached_tokens = 0
        self.total_reasoning_tokens = 0
        self.total_rescued_stray_calls = 0
        self.total_cancelled_calls = 0
        self.total_partial_completion_tokens = 0
        self._probe_lock = asyncio.Lock()
        self._usage_scope_var: contextvars.ContextVar[Optional[UsageScope]] = contextvars.ContextVar(
            f"ff_usage_scope_{id(self)}", default=None
        )

    async def close(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> "TensorFoldClient":
        await self.probe()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    @contextlib.contextmanager
    def usage_scope(self) -> Iterator[UsageScope]:
        """Bind isolated per-solve usage counters to the current async execution context."""
        scope = UsageScope()
        token = self._usage_scope_var.set(scope)
        try:
            yield scope
        finally:
            self._usage_scope_var.reset(token)

    def current_usage_scope(self) -> Optional[UsageScope]:
        return self._usage_scope_var.get()

    def _record_usage(self, prompt_tok: int, comp_tok: int, cached_tok: int, reason_tok: int) -> None:
        self.total_calls += 1
        self.total_prompt_tokens += prompt_tok
        self.total_completion_tokens += comp_tok
        self.total_cached_tokens += cached_tok
        self.total_reasoning_tokens += reason_tok
        scope = self._usage_scope_var.get()
        if scope is not None:
            scope.calls += 1
            scope.prompt_tokens += prompt_tok
            scope.completion_tokens += comp_tok
            scope.cached_tokens += cached_tok
            scope.reasoning_tokens += reason_tok

    def _record_cancelled_call(self, *, partial_completion_tokens: int = 0) -> None:
        self.total_cancelled_calls += 1
        pt = max(0, int(partial_completion_tokens))
        self.total_partial_completion_tokens += pt
        scope = self._usage_scope_var.get()
        if scope is not None:
            scope.cancelled_calls += 1
            scope.partial_completion_tokens += pt

    def _record_rescued_stray(self, count: int) -> None:
        if count <= 0:
            return
        self.total_rescued_stray_calls += count
        scope = self._usage_scope_var.get()
        if scope is not None:
            scope.rescued_stray_calls += count

    def reset_stats(self) -> None:
        scope = self._usage_scope_var.get()
        if scope is not None:
            scope.reset()
            return
        self.total_calls = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_cached_tokens = 0
        self.total_reasoning_tokens = 0
        self.total_rescued_stray_calls = 0
        self.total_cancelled_calls = 0
        self.total_partial_completion_tokens = 0

    def stats_dict(self) -> dict[str, int]:
        scope = self._usage_scope_var.get()
        if scope is not None:
            return scope.to_dict()
        stats = {
            "calls": self.total_calls,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "reasoning_tokens": self.total_reasoning_tokens,
            "cached_tokens": self.total_cached_tokens,
            "cancelled_calls": self.total_cancelled_calls,
        }
        if self.total_partial_completion_tokens > 0:
            stats["partial_completion_tokens"] = self.total_partial_completion_tokens
        if self.total_rescued_stray_calls > 0:
            stats["rescued_stray_calls"] = self.total_rescued_stray_calls
        return stats

    async def probe(self) -> ModelCapabilities:
        if self._caps is not None:
            return self._caps
        async with self._probe_lock:
            if self._caps is not None:
                return self._caps
            r = await self._http.get(f"{self.base_url}/models")
            r.raise_for_status()
            data = r.json().get("data", [])
            if not data:
                raise RuntimeError(f"No models reported by {self.base_url}/models")
            if self.requested_model:
                requested = self.requested_model
                matched = next((item for item in data if item.get("id") == requested), None)
                if matched is None:
                    for item in data:
                        aliases = item.get("aliases")
                        if isinstance(aliases, (list, tuple)) and requested in aliases:
                            matched = item
                            break
                        alias_single = item.get("alias")
                        if isinstance(alias_single, str) and alias_single == requested:
                            matched = item
                            break
                if matched is None:
                    available: list[str] = []
                    for item in data:
                        mid = str(item.get("id", ""))
                        alias_vals: list[str] = []
                        item_aliases = item.get("aliases")
                        if isinstance(item_aliases, (list, tuple)):
                            alias_vals.extend(str(a) for a in item_aliases if a)
                        item_alias = item.get("alias")
                        if isinstance(item_alias, str) and item_alias and item_alias not in alias_vals:
                            alias_vals.append(item_alias)
                        available.append(
                            f"{mid} (aliases: {', '.join(alias_vals)})" if alias_vals else mid
                        )
                    raise RuntimeError(
                        f"Requested model {requested!r} was not found at {self.base_url}/models. "
                        f"Available models: {', '.join(available)}"
                    )
                entry = matched
            else:
                entry = data[0]
            caps_raw = entry.get("capabilities")
            caps_dict = caps_raw if isinstance(caps_raw, dict) else {}
            caps_list = {str(x).lower() for x in caps_raw if isinstance(x, str)} if isinstance(caps_raw, list) else set()
            reasoning_raw = entry.get("reasoning")
            reasoning_info = reasoning_raw if isinstance(reasoning_raw, dict) else {}
            # Detect whether backend is TensorFold native vs generic OpenAI-compatible (Ollama/vLLM/llama.cpp/LM Studio)
            is_tensorfold = (entry.get("owned_by") == "tensorfold") or bool(caps_dict.keys() & _TENSORFOLD_CAP_KEYS)
            meta_raw = entry.get("meta")
            meta = meta_raw if isinstance(meta_raw, dict) else {}
            ctx_len = int(
                entry.get("context_length")
                or entry.get("max_model_len")
                or meta.get("n_ctx")
                or 32768
            )
            efforts_raw = reasoning_info.get("supported_efforts")
            supported_efforts = [str(e) for e in efforts_raw] if isinstance(efforts_raw, (list, tuple)) else []
            is_basalt = entry.get("owned_by") == "basalt"
            if is_basalt and not supported_efforts and _looks_like_reasoning_model(str(entry.get("id", ""))):
                # Basalt's /v1/models omits capability metadata; its effort spellings are fixed.
                supported_efforts = list(BASALT_EFFORTS)
            basalt_logprobs = False
            if is_basalt:
                props_root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
                try:
                    pr = await self._http.get(f"{props_root}/props")
                    if pr.status_code == 200:
                        pdata = pr.json()
                        bmeta = pdata.get("basalt") if isinstance(pdata, dict) else None
                        if isinstance(bmeta, dict):
                            if not getattr(self, "_basalt_answer_room_explicit", False) and bmeta.get("answer_room") is not None:
                                self._basalt_answer_room = str(bmeta["answer_room"]).strip()
                            self._basalt_fit_max_tokens = bool(bmeta.get("fit_max_tokens", False))
                            bcaps = bmeta.get("capabilities")
                            if isinstance(bcaps, list) and "logprobs" in bcaps:
                                basalt_logprobs = True
                except Exception:
                    pass
            reasoning_flag = (
                bool(caps_dict.get("reasoning", False))
                if is_tensorfold
                else (
                    bool(caps_dict.get("reasoning", False))
                    or (reasoning_raw is True)
                    or bool(caps_list & {"reasoning", "thinking"})
                )
            )
            self._caps = ModelCapabilities(
                model_id=entry["id"],
                context_length=ctx_len,
                structures=bool(caps_dict.get("structures", False)) if is_tensorfold else True,
                thinking_budget=bool(caps_dict.get("thinking_budget", False)) if is_tensorfold else False,
                reasoning=reasoning_flag,
                reasoning_optional=bool(caps_dict.get("reasoning_optional", True)) if is_tensorfold else True,
                thinking_switch=bool(caps_dict.get("thinking_switch", False)) if is_tensorfold else False,
                loop_guard=bool(caps_dict.get("loop_guard", False)) if is_tensorfold else False,
                answer_limit=bool(caps_dict.get("answer_limit", False)) if is_tensorfold else False,
                prompt_cache=bool(caps_dict.get("prompt_cache", False)) if is_tensorfold else is_basalt,
                # Basalt serves logprobs/top_logprobs on every chat route (handler.CAPABILITIES).
                logprobs=bool(caps_dict.get("logprobs", False)) or ("logprobs" in caps_list) or is_basalt or basalt_logprobs,
                decides=bool(caps_dict.get("decides", False)) if is_tensorfold else False,
                supported_efforts=supported_efforts,
            )
            self._is_tensorfold = is_tensorfold
            # llama-server reports owned_by="llamacpp" and does not advertise TensorFold thinking_budget.
            self._is_llamacpp = entry.get("owned_by") == "llamacpp"
            self._is_basalt = is_basalt
            return self._caps

    @property
    def caps(self) -> ModelCapabilities:
        if self._caps is None:
            raise RuntimeError("Call await client.probe() before accessing caps")
        return self._caps

    def _hard_budget_tokens_backend(self) -> bool:
        """llama-server and Basalt both accept `reasoning_budget_tokens` as a hard thinking cap."""
        return bool(getattr(self, "_is_llamacpp", False) or getattr(self, "_is_basalt", False))

    def _needs_reasoning_headroom(self) -> bool:
        caps = self.caps
        is_tf = getattr(self, "_is_tensorfold", True)
        if caps.thinking_budget:
            return False
        if caps.supported_efforts:
            return True
        return (not is_tf) and (
            getattr(self, "_observed_reasoning", False) or _looks_like_reasoning_model(caps.model_id)
        )

    def _max_tokens_with_reasoning_headroom(self, max_tokens: int) -> int:
        if max_tokens <= 1 or not self._needs_reasoning_headroom():
            return max_tokens
        floor = max(6144, self._reasoning_token_floor)
        limit = max(max_tokens, min(max(1024, self.caps.context_length // 2), 16384))
        return max(max_tokens, min(floor, limit))

    def _build_payload(self, spec: CallSpec) -> dict[str, Any]:
        caps = self.caps
        is_tf = getattr(self, "_is_tensorfold", True)
        payload: dict[str, Any] = {
            "model": caps.model_id,
            "messages": spec.messages,
            "max_tokens": spec.max_tokens,
            "temperature": spec.temperature,
        }
        if spec.temperature > 0:
            payload["top_p"] = spec.top_p
            payload["top_k"] = spec.top_k
            if spec.min_p is not None:
                payload["min_p"] = spec.min_p
        if spec.seed is not None:
            payload["seed"] = spec.seed
        if spec.stop:
            payload["stop"] = spec.stop

        # Thinking control (works across TensorFold thinking_switch, reasoning_effort, and OpenAI-compatible servers)
        if caps.thinking_switch:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(spec.enable_thinking)}
        elif not spec.enable_thinking:
            if "none" in caps.supported_efforts:
                payload["reasoning_effort"] = "none"
            elif "off" in caps.supported_efforts:
                payload["reasoning_effort"] = "off"
            if is_tf or not getattr(self, "_chat_template_kwargs_rejected", False):
                payload["chat_template_kwargs"] = {"enable_thinking": False}

        # Always-on reasoning models (e.g. Inkling-2 where reasoning_optional=False) ignore enable_thinking=False;
        # cap their thinking budget / effort to minimal so short fast-route calls do not starve.
        if not spec.enable_thinking and not caps.reasoning_optional:
            if caps.thinking_budget:
                payload["thinking_budget"] = 0
            if "none" in caps.supported_efforts:
                payload["reasoning_effort"] = "none"
            elif "off" in caps.supported_efforts:
                payload["reasoning_effort"] = "off"
            elif "minimal" in caps.supported_efforts:
                payload["reasoning_effort"] = "minimal"

        if spec.enable_thinking:
            if spec.thinking_budget is not None and caps.thinking_budget:
                payload["thinking_budget"] = spec.thinking_budget
            elif (
                spec.thinking_budget is not None
                and self._hard_budget_tokens_backend()
                and not getattr(self, "_reasoning_budget_tokens_rejected", False)
            ):
                # Hard sampler cap. Both llama.cpp and Basalt count reasoning tokens inside max_tokens.
                # Note: explicit reasoning_budget_tokens=0 on Basalt opts out of answer_budget clamping
                # while keeping enable_thinking=True for fixed-length throughput probes.
                budget_val = int(spec.thinking_budget)
                payload["reasoning_budget_tokens"] = budget_val
                if getattr(self, "_is_basalt", False) and budget_val > 0:
                    room_val = getattr(self, "_basalt_answer_room", "auto")
                    needed_mt = _basalt_min_max_tokens_for_budget(budget_val, room_val)
                    if caps.context_length > 0:
                        needed_mt = min(needed_mt, caps.context_length)
                    if needed_mt > int(payload["max_tokens"]):
                        payload["max_tokens"] = needed_mt
            if spec.reasoning_effort and spec.reasoning_effort in caps.supported_efforts:
                payload["reasoning_effort"] = spec.reasoning_effort
            elif spec.thinking_budget is not None and spec.thinking_budget > 0 and caps.supported_efforts:
                # Map token budgets to reasoning_effort on any server advertising supported_efforts
                if spec.thinking_budget <= 550 and "minimal" in caps.supported_efforts:
                    payload["reasoning_effort"] = "minimal"
                elif spec.thinking_budget <= 1200 and "low" in caps.supported_efforts:
                    payload["reasoning_effort"] = "low"
                elif spec.thinking_budget >= 16384 and "xhigh" in caps.supported_efforts:
                    payload["reasoning_effort"] = "xhigh"
                elif spec.thinking_budget >= 16384 and "max" in caps.supported_efforts:
                    payload["reasoning_effort"] = "max"
                elif "medium" in caps.supported_efforts:
                    payload["reasoning_effort"] = "medium"
                elif "high" in caps.supported_efforts:
                    payload["reasoning_effort"] = "high"
            elif (
                not is_tf
                and not caps.thinking_budget
                and not getattr(self, "_reasoning_effort_rejected", False)
                and (getattr(self, "_observed_reasoning", False) or _looks_like_reasoning_model(caps.model_id))
            ):
                if _is_qwen4_model(caps.model_id):
                    # Generic Qwen4 endpoints only accept xhigh/high/low/off when supported_efforts is omitted.
                    if spec.reasoning_effort in ("low", "high", "xhigh"):
                        payload["reasoning_effort"] = spec.reasoning_effort
                    elif spec.reasoning_effort == "minimal":
                        payload["reasoning_effort"] = "low"
                    elif spec.reasoning_effort == "medium":
                        payload["reasoning_effort"] = "high"
                    elif spec.thinking_budget is not None:
                        payload["reasoning_effort"] = "low" if spec.thinking_budget <= 1200 else "high"
                elif spec.reasoning_effort in ("low", "medium", "high"):
                    payload["reasoning_effort"] = spec.reasoning_effort
                elif spec.thinking_budget is not None:
                    payload["reasoning_effort"] = "low" if spec.thinking_budget <= 1200 else "medium"
            # Boost max_tokens when server lacks hard thinking_budget (soft-effort DeepSeek-V4.1 on TensorFold,
            # or reasoning models behind generic OpenAI-compatible servers like oMLX/vLLM/SGLang/llama.cpp/Ollama);
            # servers with thinking_budget=True (Qwen/GLM on TensorFold) already reserve reasoning separately.
            # llama.cpp reasoning_budget_tokens is a hard cap, so it suppresses this soft floor too.
            if "reasoning_budget_tokens" not in payload:
                payload["max_tokens"] = self._max_tokens_with_reasoning_headroom(spec.max_tokens)

        # Loop guard
        if spec.loop_guard and caps.loop_guard:
            payload["loop_guard"] = True

        # Structured outputs / guided choice (TensorFold libtfgrammar OR standard OpenAI json_schema on Ollama/vLLM/llama.cpp!)
        if caps.structures and not getattr(self, "_structures_rejected", False):
            if spec.guided_choice and is_tf:
                payload["guided_choice"] = spec.guided_choice
            elif spec.json_schema is not None:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": spec.schema_name,
                        "schema": spec.json_schema,
                    },
                }
                if spec.grammar_budget and is_tf:
                    payload["grammar_budget"] = True

        if spec.logprobs:
            payload["logprobs"] = True
            if spec.top_logprobs is not None:
                payload["top_logprobs"] = int(spec.top_logprobs)

        # Prevent server-side double-nesting when talking to a TensorFold server started with --cortheon.
        # Only sent to TensorFold backends so Ollama/vLLM/llama.cpp/Basalt never see an unknown field.
        if getattr(self, "_is_tensorfold", False):
            payload["cortheon"] = False

        # LoopCD (server-side logits loop correction) is deactivated by default. When explicitly enabled,
        # the per-request knob is only ever sent to TensorFold backends.
        strip_loopcd_fields(payload)
        if getattr(self, "loopcd_enabled", False) and getattr(self, "loopcd_logits", None) is not None and is_tf:
            payload["loopcd_logits"] = float(self.loopcd_logits)

        return payload

    @staticmethod
    def _shrink_for_context_overflow(cur_payload: dict[str, Any], error_text: str) -> Optional[dict[str, Any]]:
        if "max_tokens" not in cur_payload:
            return None
        ctx_match = re.search(
            r"at\s+most\s+(\d+)\s+(?:(?:reply|completion)\s+tokens|here)",
            error_text,
            re.IGNORECASE,
        )
        low_err = error_text.lower()
        if ctx_match is None and "context window" not in low_err and "context length" not in low_err:
            return None
        orig_mt = int(cur_payload["max_tokens"])
        new_mt = (
            max(256, min(orig_mt - 1, int(ctx_match.group(1)) - 32))
            if ctx_match is not None
            else max(512, orig_mt // 2)
        )
        if new_mt >= orig_mt:
            return None
        shrunk = dict(cur_payload)
        shrunk["max_tokens"] = new_mt
        shrunk_budget = max(256, new_mt - 1024) if new_mt > 1280 else max(128, new_mt // 2)
        if "thinking_budget" in shrunk and int(shrunk["thinking_budget"]) >= new_mt:
            shrunk["thinking_budget"] = shrunk_budget
        if "reasoning_budget_tokens" in shrunk and int(shrunk["reasoning_budget_tokens"]) >= new_mt:
            shrunk["reasoning_budget_tokens"] = shrunk_budget
        return shrunk

    @staticmethod
    def _is_effort_value_or_conflict_error(body: str) -> bool:
        low = body.lower()
        return (
            ("unsupported" in low and "reasoning_effort" in low)
            or ("expected" in low and "reasoning_effort" in low)
            or ("conflicting" in low and ("thinking" in low or "reasoning_effort" in low))
        )

    async def _post_with_fallback(
        self, payload: dict[str, Any],
    ) -> tuple[Optional[httpx.Response], Optional[str], dict[str, Any]]:
        """POST with optional-field fallbacks; return the payload the server actually accepted."""
        budget = ("reasoning_budget_tokens",)
        logprobs_grp = ("logprobs", "top_logprobs")
        grammar = ("response_format", "guided_choice", "grammar_budget")
        thinking = ("chat_template_kwargs", "reasoning_effort")
        groups = [tuple(key for key in group if key in payload) for group in (budget, logprobs_grp, grammar, thinking)]
        groups = [group for group in groups if group]
        if budget[0] in payload:
            # Isolate rejections before dropping multiple groups. An older llama-server
            # can reject the native cap, but a rejection of grammar or effort alone
            # must not permanently turn off a cap that the server supports.
            removals = [
                tuple(key for group in subset for key in group)
                for size in range(1, len(groups) + 1)
                for subset in combinations(groups, size)
            ]
        else:
            # Preserve the existing grammar-first fallback on other requests.
            removals = [tuple(key for group in groups[:size] for key in group) for size in range(1, len(groups) + 1)]

        first_err = ""
        base_payload = dict(payload)
        resp = None
        sent = dict(base_payload)
        for removed in [(), *removals]:
            sent = {key: value for key, value in base_payload.items() if key not in removed}
            if "reasoning_budget_tokens" in removed:
                sent["max_tokens"] = self._max_tokens_with_reasoning_headroom(sent["max_tokens"])
            try:
                resp = await self._http.post(f"{self.base_url}/chat/completions", json=sent)
            except Exception as exc:
                return None, str(exc), sent
            if resp.status_code == 200:
                if "reasoning_budget_tokens" in removed:
                    self._reasoning_budget_tokens_rejected = True
                if "logprobs" in removed:
                    self._logprobs_rejected = True
                if "guided_choice" in removed:
                    self._structures_rejected = True
                transient_effort_err = self._is_effort_value_or_conflict_error(first_err)
                if "chat_template_kwargs" in removed and not transient_effort_err:
                    self._chat_template_kwargs_rejected = True
                if "reasoning_effort" in removed and not transient_effort_err:
                    self._reasoning_effort_rejected = True
                return resp, None, sent
            if not first_err:
                first_err = resp.text[:400]
            if resp.status_code not in (400, 422):
                break
            # Handle context-window overflow immediately before dropping optional fields
            # so supported reasoning_budget_tokens / reasoning_effort stay intact.
            ctx_payload = self._shrink_for_context_overflow(sent, resp.text)
            if ctx_payload is not None:
                try:
                    resp_ctx = await self._http.post(f"{self.base_url}/chat/completions", json=ctx_payload)
                except Exception as exc:
                    return None, str(exc), ctx_payload
                if resp_ctx.status_code == 200:
                    return resp_ctx, None, ctx_payload
                resp = resp_ctx
                sent = ctx_payload
                if not removed:
                    base_payload = dict(ctx_payload)

        return None, (f"HTTP {resp.status_code}: {resp.text[:300]}" if resp is not None else "no_response"), sent

    @staticmethod
    def _parse_completion_json(data: dict[str, Any]) -> tuple[str, str, str, int, int, int, int]:
        choice = data["choices"][0]
        msg = choice.get("message") or {}
        usage = data.get("usage") or {}
        prompt_tok = int(usage.get("prompt_tokens") or 0)
        comp_tok = int(usage.get("completion_tokens") or 0)
        prompt_details = usage.get("prompt_tokens_details") or {}
        comp_details = usage.get("completion_tokens_details") or {}
        cached_tok = int(prompt_details.get("cached_tokens") or 0)
        reason_tok = int(comp_details.get("reasoning_tokens") or 0)
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
        finish_reason = str(choice.get("finish_reason") or "stop")
        content, reasoning = split_inline_think(content, reasoning, finish_reason)
        return content, reasoning, finish_reason, prompt_tok, comp_tok, cached_tok, reason_tok

    @staticmethod
    def _parse_logprobs(data: dict[str, Any]) -> tuple[Optional[float], list[dict[str, Any]]]:
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return None, []
        lp_obj = choices[0].get("logprobs")
        if not isinstance(lp_obj, dict):
            return None, []
        content = lp_obj.get("content")
        if not isinstance(content, list) or not content:
            return None, []
        chosen_entry = next(
            (e for e in content if isinstance(e, dict) and str(e.get("token", "")).strip()),
            content[0] if isinstance(content[0], dict) else None,
        )
        if not isinstance(chosen_entry, dict) or chosen_entry.get("logprob") is None:
            return None, []
        try:
            first_lp = float(chosen_entry["logprob"])
        except (TypeError, ValueError):
            return None, []
        top_list = [e for e in (chosen_entry.get("top_logprobs") or []) if isinstance(e, dict)]
        return first_lp, top_list

    async def _post_stream_with_fallback(
        self,
        payload: dict[str, Any],
        *,
        on_content: Optional[Callable[[str], None]] = None,
    ) -> tuple[Optional[tuple[str, str, str, int, int, int, int]], Optional[str], dict[str, Any]]:
        """SSE streaming POST with optional-field fallback, true socket-close abort, and partial-token tracking."""
        base_payload = dict(payload)
        base_payload["stream"] = True
        if not getattr(self, "_stream_options_rejected", False):
            base_payload["stream_options"] = {"include_usage": True}

        budget = ("reasoning_budget_tokens",)
        logprobs_grp = ("logprobs", "top_logprobs")
        grammar = ("response_format", "guided_choice", "grammar_budget")
        thinking = ("chat_template_kwargs", "reasoning_effort")
        groups = [tuple(key for key in group if key in base_payload) for group in (budget, logprobs_grp, grammar, thinking)]
        groups = [group for group in groups if group]
        if budget[0] in base_payload:
            base_removals = [
                tuple(key for group in subset for key in group)
                for size in range(1, len(groups) + 1)
                for subset in combinations(groups, size)
            ]
        else:
            base_removals = [
                tuple(key for group in groups[:size] for key in group) for size in range(1, len(groups) + 1)
            ]

        removals: list[tuple[str, ...]] = [()]
        if "stream_options" in base_payload:
            removals.append(("stream_options",))
            removals.extend(base_removals)
            for rem in base_removals:
                removals.append(("stream_options", *rem))
        else:
            removals.extend(base_removals)

        first_err = ""
        last_status = 0
        last_err_text = ""
        sent: dict[str, Any] = base_payload
        for removed in removals:
            sent = {key: value for key, value in base_payload.items() if key not in removed}
            if "reasoning_budget_tokens" in removed:
                sent["max_tokens"] = self._max_tokens_with_reasoning_headroom(sent["max_tokens"])

            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            finish_reason = "stop"
            prompt_tok = 0
            comp_tok = 0
            cached_tok = 0
            reason_tok = 0
            observed_chunks = 0
            stream_err: Optional[str] = None

            try:
                async with self._http.stream("POST", f"{self.base_url}/chat/completions", json=sent) as resp:
                    if resp.status_code != 200:
                        raw_body = (await resp.aread()).decode("utf-8", errors="replace")
                        last_status = resp.status_code
                        last_err_text = raw_body[:300]
                        if not first_err:
                            first_err = raw_body[:400]
                        if resp.status_code not in (400, 422):
                            break
                        ctx_payload = self._shrink_for_context_overflow(sent, raw_body)
                        if ctx_payload is not None and not removed:
                            base_payload = dict(ctx_payload)
                        continue

                    if "stream_options" in removed:
                        self._stream_options_rejected = True
                    if "reasoning_budget_tokens" in removed:
                        self._reasoning_budget_tokens_rejected = True
                    if "logprobs" in removed:
                        self._logprobs_rejected = True
                    if "guided_choice" in removed:
                        self._structures_rejected = True
                    transient_effort_err = self._is_effort_value_or_conflict_error(first_err)
                    if "chat_template_kwargs" in removed and not transient_effort_err:
                        self._chat_template_kwargs_rejected = True
                    if "reasoning_effort" in removed and not transient_effort_err:
                        self._reasoning_effort_rejected = True

                    ctype = (resp.headers.get("content-type") or "").lower()
                    if "application/json" in ctype and "text/event-stream" not in ctype:
                        raw_json = json.loads((await resp.aread()).decode("utf-8", errors="replace"))
                        parsed = self._parse_completion_json(raw_json)
                        if on_content is not None and parsed[0]:
                            try:
                                on_content(parsed[0])
                            except Exception:
                                pass
                        return parsed, None, sent

                    async for raw_line in resp.aiter_lines():
                        line = raw_line.strip()
                        if not line or line.startswith(":"):
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str:
                            continue
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(chunk, dict):
                            continue
                        if chunk.get("error"):
                            stream_err = str(chunk["error"])[:300]
                            break
                        usage = chunk.get("usage")
                        if isinstance(usage, dict):
                            prompt_tok = int(usage.get("prompt_tokens") or prompt_tok)
                            comp_tok = int(usage.get("completion_tokens") or comp_tok)
                            p_det = usage.get("prompt_tokens_details") or {}
                            c_det = usage.get("completion_tokens_details") or {}
                            cached_tok = int(p_det.get("cached_tokens") or cached_tok)
                            reason_tok = int(c_det.get("reasoning_tokens") or reason_tok)
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        ch = choices[0] if isinstance(choices[0], dict) else {}
                        delta = ch.get("delta") or {}
                        if isinstance(delta, dict):
                            c_piece = delta.get("content") or ""
                            r_piece = (delta.get("reasoning_content") or "") or (delta.get("reasoning") or "")
                            if c_piece:
                                content_parts.append(str(c_piece))
                                observed_chunks += 1
                                if on_content is not None:
                                    try:
                                        on_content("".join(content_parts))
                                    except Exception:
                                        pass
                            if r_piece:
                                reasoning_parts.append(str(r_piece))
                                if not c_piece:
                                    observed_chunks += 1
                        if ch.get("finish_reason"):
                            finish_reason = str(ch["finish_reason"])
            except asyncio.CancelledError:
                partial_tok = comp_tok if comp_tok > 0 else observed_chunks
                self._record_cancelled_call(partial_completion_tokens=partial_tok)
                raise
            except Exception as exc:
                return None, str(exc), sent

            if stream_err:
                return None, stream_err, sent
            full_content, full_reasoning = split_inline_think(
                "".join(content_parts), "".join(reasoning_parts), finish_reason
            )
            return (
                full_content,
                full_reasoning,
                finish_reason,
                prompt_tok,
                comp_tok,
                cached_tok,
                reason_tok,
            ), None, sent

        return None, f"HTTP {last_status}: {last_err_text}", sent

    async def complete(
        self,
        spec: CallSpec,
        *,
        stream: Optional[bool] = None,
        on_content: Optional[Callable[[str], None]] = None,
    ) -> CompletionResult:
        await self.probe()
        caps = self.caps
        payload = self._build_payload(spec)
        # Keep logprobs requests non-streaming so router confidence always receives first-token logprobs.
        use_stream = False if spec.logprobs else (self.stream if stream is None else bool(stream))
        async with self._sem:
            t0 = time.perf_counter()
            first_lp: Optional[float] = None
            top_lps: list[dict[str, Any]] = []
            if use_stream:
                parsed, err, payload = await self._post_stream_with_fallback(payload, on_content=on_content)
                dt = time.perf_counter() - t0
                if parsed is None:
                    return CompletionResult(
                        content="",
                        reasoning="",
                        finish_reason="error",
                        prompt_tokens=0,
                        completion_tokens=0,
                        reasoning_tokens=0,
                        cached_tokens=0,
                        latency_s=dt,
                        raw_error=err,
                        tag=spec.tag,
                    )
                content, reasoning, finish_reason, prompt_tok, comp_tok, cached_tok, reason_tok = parsed
            else:
                try:
                    resp, err, payload = await self._post_with_fallback(payload)
                except asyncio.CancelledError:
                    self._record_cancelled_call()
                    raise
                dt = time.perf_counter() - t0
                if resp is None:
                    return CompletionResult(
                        content="",
                        reasoning="",
                        finish_reason="error",
                        prompt_tokens=0,
                        completion_tokens=0,
                        reasoning_tokens=0,
                        cached_tokens=0,
                        latency_s=dt,
                        raw_error=err,
                        tag=spec.tag,
                    )
                resp_json = resp.json()
                content, reasoning, finish_reason, prompt_tok, comp_tok, cached_tok, reason_tok = (
                    self._parse_completion_json(resp_json)
                )
                first_lp, top_lps = self._parse_logprobs(resp_json)
            self._record_usage(prompt_tok, comp_tok, cached_tok, reason_tok)

            if reason_tok > 0 or bool(reasoning):
                self._observed_reasoning = True

            # Adaptive recovery when a reasoning model behind a backend without hard thinking_budget
            # (or an always-on reasoning model with reasoning_optional=False on a fast-route call)
            # consumes the entire max_tokens budget inside reasoning_content (leaving empty content).
            if (
                finish_reason == "length"
                and not content.strip()
                and (reason_tok > 0 or bool(reasoning))
                and "reasoning_budget_tokens" not in payload
                and (not caps.thinking_budget or (not spec.enable_thinking and not caps.reasoning_optional))
                and spec.max_tokens > 1
            ):
                sent_max = int(payload.get("max_tokens", spec.max_tokens))
                retry_cap = min(16384, max(sent_max, max(1024, caps.context_length // 2)))
                retry_payload: Optional[dict[str, Any]] = None
                if not spec.enable_thinking:
                    next_max = min(max(sent_max * 4, 1024), retry_cap)
                    if next_max > sent_max:
                        retry_payload = dict(payload)
                        retry_payload["max_tokens"] = next_max
                elif sent_max < 6144 and retry_cap > sent_max:
                    next_max = min(max(sent_max * 2, 6144), retry_cap)
                    self._reasoning_token_floor = max(self._reasoning_token_floor, next_max)
                    retry_payload = dict(payload)
                    retry_payload["max_tokens"] = next_max
                elif not getattr(self, "_chat_template_kwargs_rejected", False):
                    # Already spent >=6144 tokens thinking without emitting visible content:
                    # run a fast enable_thinking=False commit pass seeded with the scratchpad tail.
                    notes_tail = reasoning[-2400:].strip() if reasoning else ""
                    commit_prompt = (
                        "Your reasoning scratchpad reached the token limit before emitting the final answer. "
                        "Do not continue brainstorming. Output ONLY the final requested answer/code directly now."
                    )
                    if notes_tail:
                        commit_prompt += f"\n\nScratchpad excerpt:\n{notes_tail}"
                    commit_msgs = [dict(m) for m in spec.messages]
                    if commit_msgs and commit_msgs[-1].get("role") == "user":
                        commit_msgs[-1]["content"] = f"{commit_msgs[-1].get('content', '')}\n\n{commit_prompt}"
                    else:
                        commit_msgs.append({"role": "user", "content": commit_prompt})
                    commit_spec = CallSpec(
                        messages=commit_msgs,
                        tag=spec.tag,
                        max_tokens=max(2048, min(spec.max_tokens, 4096)),
                        temperature=min(spec.temperature, 0.3),
                        top_p=spec.top_p,
                        top_k=spec.top_k,
                        min_p=spec.min_p,
                        seed=spec.seed,
                        enable_thinking=False,
                        json_schema=spec.json_schema,
                        schema_name=spec.schema_name,
                        guided_choice=spec.guided_choice,
                        grammar_budget=spec.grammar_budget,
                        loop_guard=spec.loop_guard,
                        stop=spec.stop,
                    )
                    retry_payload = self._build_payload(commit_spec)
                elif retry_cap > sent_max:
                    next_max = min(sent_max * 2, retry_cap)
                    self._reasoning_token_floor = max(self._reasoning_token_floor, next_max)
                    retry_payload = dict(payload)
                    retry_payload["max_tokens"] = next_max

                if retry_payload is not None:
                    retry_payload.pop("stream", None)
                    retry_payload.pop("stream_options", None)
                    if use_stream:
                        parsed2, _, _ = await self._post_stream_with_fallback(retry_payload, on_content=on_content)
                        dt = time.perf_counter() - t0
                        if parsed2 is not None:
                            c2, r2, fr2, pt2, ct2, cat2, rt2 = parsed2
                            self._record_usage(pt2, ct2, cat2, rt2)
                            prompt_tok += pt2
                            comp_tok += ct2
                            cached_tok += cat2
                            reason_tok += rt2
                            if c2.strip():
                                content = c2
                                finish_reason = fr2
                            if r2 and not reasoning:
                                reasoning = r2
                    else:
                        try:
                            resp2, _, _ = await self._post_with_fallback(retry_payload)
                        except asyncio.CancelledError:
                            self._record_cancelled_call()
                            raise
                        dt = time.perf_counter() - t0
                        if resp2 is not None:
                            resp2_json = resp2.json()
                            c2, r2, fr2, pt2, ct2, cat2, rt2 = self._parse_completion_json(resp2_json)
                            lp2, top_lp2 = self._parse_logprobs(resp2_json)
                            self._record_usage(pt2, ct2, cat2, rt2)
                            prompt_tok += pt2
                            comp_tok += ct2
                            cached_tok += cat2
                            reason_tok += rt2
                            if c2.strip():
                                content = c2
                                finish_reason = fr2
                                if lp2 is not None:
                                    first_lp, top_lps = lp2, top_lp2
                            if r2 and not reasoning:
                                reasoning = r2

            rescued_stray = 0
            if content and spec.json_schema is None and spec.guided_choice is None:
                rescued = rescue_stray_tool_calls(content)
                if rescued.rescued_count > 0:
                    content = rescued.text
                    rescued_stray = rescued.rescued_count
                    self._record_rescued_stray(rescued_stray)

            return CompletionResult(
                content=content,
                reasoning=reasoning,
                finish_reason=finish_reason,
                prompt_tokens=prompt_tok,
                completion_tokens=comp_tok,
                reasoning_tokens=reason_tok,
                cached_tokens=cached_tok,
                latency_s=dt,
                tag=spec.tag,
                first_token_logprob=first_lp,
                top_logprobs=top_lps,
                rescued_stray_calls=rescued_stray,
            )

    async def warm_prefix(
        self,
        messages: list[dict[str, str]],
        enable_thinking: bool = True,
        *,
        reasoning_effort: Optional[str] = None,
        thinking_budget: Optional[int] = None,
    ) -> None:
        """Populate server prompt cache for a shared prefix before B=2..8 parallel fan-out."""
        await self.probe()
        if not self.caps.prompt_cache:
            return
        eff_tb = thinking_budget
        if eff_tb is None and enable_thinking and getattr(self, "_is_basalt", False):
            # Opt out of Basalt --answer-room clamping so max_tokens=1 succeeds cleanly on thinking turns.
            eff_tb = 0
        await self.complete(
            CallSpec(
                messages=messages,
                tag="warm_cache",
                max_tokens=1,
                temperature=0.0,
                enable_thinking=enable_thinking,
                thinking_budget=eff_tb,
                reasoning_effort=reasoning_effort,
                loop_guard=False,
            )
        )

    async def batch(self, specs: list[CallSpec]) -> list[CompletionResult]:
        """Fire B=2..16 requests concurrently so TensorFold deduplicates routed MoE experts."""
        await self.probe()
        if not specs:
            return []
        return list(await asyncio.gather(*(self.complete(s) for s in specs)))

    @staticmethod
    def _extract_choice_from_text(raw_text: str, finish_reason: str, choices: list[str]) -> str:
        choice_map = {str(c).lower(): str(c) for c in choices if str(c)}
        if not choice_map:
            return ""
        strip_chars = "`\"' \t\r\n.,:;!?*()"
        picked = raw_text.strip().strip(strip_chars)
        if picked.lower() in choice_map:
            return choice_map[picked.lower()]

        lines = [ln.strip().strip(strip_chars) for ln in raw_text.splitlines() if ln.strip()]
        if finish_reason == "length":
            if lines:
                first_line = lines[0]
                if first_line.lower() in choice_map:
                    return choice_map[first_line.lower()]
                first_tok = re.split(r"[\s:;,.\-`\"'()]+", first_line, maxsplit=1)[0].strip(strip_chars)
                if first_tok.lower() in choice_map:
                    return choice_map[first_tok.lower()]
            return ""

        # Check last non-empty line first (handles brief non-grammar preambles ending in the label)
        if lines:
            last_line = lines[-1]
            if last_line.lower() in choice_map:
                return choice_map[last_line.lower()]
            line_matches = [
                choice_map[c.lower()]
                for c in sorted(choices, key=len, reverse=True)
                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(c)}(?![A-Za-z0-9_])", last_line, re.IGNORECASE)
            ]
            if len(line_matches) == 1:
                return line_matches[0]
        # Exact word-boundary fallback (longest choice first); require a UNIQUE match
        matches = [
            choice_map[c.lower()]
            for c in sorted(choices, key=len, reverse=True)
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(c)}(?![A-Za-z0-9_])", raw_text, re.IGNORECASE)
        ]
        if len(matches) == 1:
            return matches[0]
        return ""

    @staticmethod
    def _compute_choice_confidence(
        res: CompletionResult,
        choices: list[str],
        alias_to_choice: Optional[dict[str, str]] = None,
    ) -> tuple[Optional[float], Optional[float]]:
        """Derive calibrated top-1 probability and top-1-vs-top-2 margin from token logprobs."""
        alias_map = alias_to_choice or {}
        choices_lower = {c.lower(): c for c in choices}
        alias_lower = {str(k).lower(): v for k, v in alias_map.items()}
        best_lp_by_choice: dict[str, float] = {}
        for entry in res.top_logprobs:
            tok = str(entry.get("token", "")).strip("`\"' \t\r\n.,:;!?*")
            lp_raw = entry.get("logprob")
            if not tok or lp_raw is None:
                continue
            canonical = (
                tok
                if tok in choices
                else (alias_map.get(tok) or choices_lower.get(tok.lower()) or alias_lower.get(tok.lower(), ""))
            )
            if not canonical:
                continue
            try:
                lp = float(lp_raw)
            except (TypeError, ValueError):
                continue
            if canonical not in best_lp_by_choice or lp > best_lp_by_choice[canonical]:
                best_lp_by_choice[canonical] = lp

        if len(best_lp_by_choice) >= 2:
            raw_probs = sorted((math.exp(lp) for lp in best_lp_by_choice.values()), reverse=True)
            total = sum(raw_probs)
            if total > 0:
                norm = [p / total for p in raw_probs]
                conf = min(1.0, max(0.0, norm[0]))
                margin = min(1.0, max(0.0, norm[0] - norm[1]))
                return conf, margin

        if res.first_token_logprob is not None:
            conf = min(1.0, max(0.0, math.exp(res.first_token_logprob)))
            alt_probs = sorted(
                (math.exp(float(e["logprob"])) for e in res.top_logprobs if e.get("logprob") is not None),
                reverse=True,
            )
            margin = min(1.0, max(0.0, alt_probs[0] - alt_probs[1])) if len(alt_probs) >= 2 else None
            return conf, margin
        return None, None

    def _use_grammar_for_choices(self) -> bool:
        return bool(
            self.caps.structures
            and getattr(self, "_is_tensorfold", True)
            and not getattr(self, "_structures_rejected", False)
        )

    def _choice_max_tokens(self, use_grammar: bool) -> int:
        if use_grammar:
            return 16
        return 512 if not self.caps.reasoning_optional else 64

    async def decide_choice(
        self,
        prompt: str,
        choices: list[str],
        system: str = "Respond with exactly one choice label.",
        tag: str = "choice",
    ) -> tuple[str, CompletionResult]:
        """Fast (~100ms) grammar-constrained decision (with clean headroom on non-grammar backends)."""
        await self.probe()
        use_grammar = self._use_grammar_for_choices()
        spec = CallSpec(
            messages=[
                {
                    "role": "system",
                    "content": system if use_grammar else f"{system} Output ONLY the single label word, nothing else.",
                },
                {"role": "user", "content": prompt},
            ],
            tag=tag,
            max_tokens=self._choice_max_tokens(use_grammar),
            temperature=0.0,
            enable_thinking=False,
            guided_choice=choices if use_grammar else None,
            grammar_budget=use_grammar,
            loop_guard=False,
        )
        res = await self.complete(spec)
        if not res.ok:
            return "", res
        return self._extract_choice_from_text(res.content, res.finish_reason, choices), res

    async def decide_choice_with_confidence(
        self,
        prompt: str,
        choices: list[str],
        *,
        system: str = "Respond with exactly one choice label.",
        tag: str = "choice",
        use_logprobs: bool = True,
        single_token_map: Optional[dict[str, str]] = None,
    ) -> tuple[str, Optional[float], Optional[float], CompletionResult]:
        """Classify into `choices` and return `(choice, confidence, margin, result)` when logprobs exist."""
        await self.probe()
        if not (use_logprobs and self.caps.logprobs) or getattr(self, "_logprobs_rejected", False):
            picked, res = await self.decide_choice(prompt, choices, system=system, tag=tag)
            return picked, None, None, res

        use_grammar = self._use_grammar_for_choices()
        top_k_lp = min(20, max(10 if not use_grammar else 5, len(choices) * (2 if not use_grammar else 1)))
        spec = CallSpec(
            messages=[
                {
                    "role": "system",
                    "content": system if use_grammar else f"{system} Output ONLY the single label word, nothing else.",
                },
                {"role": "user", "content": prompt},
            ],
            tag=tag,
            max_tokens=self._choice_max_tokens(use_grammar),
            temperature=0.0,
            enable_thinking=False,
            guided_choice=choices if use_grammar else None,
            grammar_budget=use_grammar,
            loop_guard=False,
            logprobs=True,
            top_logprobs=top_k_lp,
        )
        res = await self.complete(spec)
        picked = self._extract_choice_from_text(res.content, res.finish_reason, choices) if res.ok else ""
        alias_to_choice: dict[str, str] = {}
        if single_token_map and all(c in single_token_map for c in choices):
            alias_to_choice = {str(single_token_map[c]): c for c in choices}

        conf, margin = self._compute_choice_confidence(res, choices, alias_to_choice) if res.ok else (None, None)

        # Retry with a compact single-token prompt when classification failed (e.g. non-grammar length overrun)
        # OR when grammar masking suppressed runner-up logprob margins.
        need_unmasked_for_margin = bool(
            res.ok
            and use_grammar
            and alias_to_choice
            and (margin is None or len(res.top_logprobs) < 2)
        )
        need_retry_for_empty = bool(res.ok and not picked)
        if (need_unmasked_for_margin or need_retry_for_empty) and alias_to_choice:
            tok_choices = [single_token_map[c] for c in choices]  # type: ignore[index]
            legend = ", ".join(f"{single_token_map[c]}={c}" for c in choices)  # type: ignore[index]
            unmasked_spec = CallSpec(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"{system} Do NOT answer or solve the enclosed request. "
                            f"Reply with ONLY one single character from: {', '.join(tok_choices)} ({legend})."
                        ),
                    },
                    {"role": "user", "content": f"{prompt}\n\nOptions: {legend}\nLetter:"},
                ],
                tag=f"{tag}_unmasked",
                max_tokens=4 if self.caps.reasoning_optional else self._choice_max_tokens(False),
                temperature=0.0,
                enable_thinking=False,
                guided_choice=None,
                grammar_budget=False,
                loop_guard=False,
                logprobs=True,
                top_logprobs=top_k_lp,
            )
            res2 = await self.complete(unmasked_spec)
            if res2.ok:
                tok_pick = self._extract_choice_from_text(res2.content, res2.finish_reason, tok_choices)
                mapped_pick = alias_to_choice.get(tok_pick, "")
                conf2, margin2 = self._compute_choice_confidence(res2, choices, alias_to_choice)
                if not picked and mapped_pick:
                    return mapped_pick, conf2, margin2, res2
                if conf2 is not None and picked and mapped_pick == picked:
                    return picked, conf2, margin2, res2
        elif need_retry_for_empty:
            word_retry_spec = CallSpec(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"{system} Do NOT answer or solve the enclosed request. "
                            f"Reply with ONLY one word from: {', '.join(choices)}."
                        ),
                    },
                    {"role": "user", "content": f"{prompt}\n\nLabel ({'/'.join(choices)}):"},
                ],
                tag=f"{tag}_retry",
                max_tokens=8 if self.caps.reasoning_optional else self._choice_max_tokens(False),
                temperature=0.0,
                enable_thinking=False,
                guided_choice=None,
                grammar_budget=False,
                loop_guard=False,
                logprobs=True,
                top_logprobs=top_k_lp,
            )
            res2 = await self.complete(word_retry_spec)
            if res2.ok:
                retry_pick = self._extract_choice_from_text(res2.content, res2.finish_reason, choices)
                if retry_pick:
                    conf2, margin2 = self._compute_choice_confidence(res2, choices, alias_to_choice)
                    return retry_pick, conf2, margin2, res2

        return picked, conf, margin, res

    async def pairwise_vote(
        self,
        rubric_prompt_ab: str,
        rubric_prompt_ba: str,
        tag_prefix: str = "judge",
    ) -> str:
        """Order-swapped pairwise tournament vote in parallel (cancels position bias).
        Returns 'A', 'B', or 'TIE'.
        """
        await self.probe()
        use_grammar = bool(self.caps.structures and getattr(self, "_is_tensorfold", True))
        sys_msg = (
            "You are a strict, impartial verifier. Compare Candidate A and Candidate B "
            "strictly against the problem specification and edge cases. Reply with only A or B."
        )
        tok_cap = 16 if use_grammar else 64
        spec_ab = CallSpec(
            messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": rubric_prompt_ab}],
            tag=f"{tag_prefix}_ab",
            max_tokens=tok_cap,
            temperature=0.0,
            enable_thinking=False,
            guided_choice=["A", "B"],
        )
        spec_ba = CallSpec(
            messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": rubric_prompt_ba}],
            tag=f"{tag_prefix}_ba",
            max_tokens=tok_cap,
            temperature=0.0,
            enable_thinking=False,
            guided_choice=["A", "B"],
        )
        r_ab, r_ba = await self.batch([spec_ab, spec_ba])
        if not (r_ab.ok and r_ba.ok):
            return "TIE"
        vote_ab = r_ab.content.strip()
        # In BA order, 'A' means original B, and 'B' means original A
        vote_ba_raw = r_ba.content.strip()
        vote_ba_mapped = "B" if vote_ba_raw == "A" else ("A" if vote_ba_raw == "B" else "TIE")
        if vote_ab == vote_ba_mapped and vote_ab in ("A", "B"):
            return vote_ab
        return "TIE"
