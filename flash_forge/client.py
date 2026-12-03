"""Async TensorFold-native client exploiting deduplicated B=2..16 MoE batching,
prompt caching, libtfgrammar structured outputs, thinking budgets, and loop_guard.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import math
import re
import time
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Optional
from urllib.parse import urlparse

import httpx

from .stray_rescue import rescue_stray_tool_calls


_REASONING_MODEL_ID_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:deepseek|ds\d|r1|qwq|qwen3|glm[-_]?5|nemotron|inkling|o[134](?:[-_]|$)|thinking|reasoner|gemma[-_]?4|bonsai)",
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


def _looks_like_reasoning_model(model_id: str) -> bool:
    """Heuristic prior for reasoning models on generic OpenAI-compatible backends
    that omit TensorFold's `/v1/models` capability metadata.
    """
    return bool(model_id and _REASONING_MODEL_ID_RE.search(model_id))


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


class TensorFoldClient:
    """Async HTTP client tuned for TensorFold native Metal/CUDA servers."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_s: float = 360.0,
        max_parallel: int = 8,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.requested_model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_parallel = max_parallel
        self._sem = asyncio.Semaphore(max_parallel)
        self._caps: Optional[ModelCapabilities] = None
        # Adaptive runtime flags for generic OpenAI-compatible backends (oMLX, vLLM, SGLang, llama.cpp, Ollama, LM Studio)
        self._observed_reasoning: bool = False
        self._reasoning_token_floor: int = 0
        self._chat_template_kwargs_rejected: bool = False
        self._reasoning_effort_rejected: bool = False
        self._structures_rejected: bool = False
        # llama-server (`owned_by=llamacpp`) hard-caps reasoning via reasoning_budget_tokens.
        # Older builds reject that field; once seen, fall back to soft effort + max_tokens headroom.
        self._is_llamacpp: bool = False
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
        # Running telemetry
        self.total_calls = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_cached_tokens = 0
        self.total_reasoning_tokens = 0
        self.total_rescued_stray_calls = 0

    async def close(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> "TensorFoldClient":
        await self.probe()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    def reset_stats(self) -> None:
        self.total_calls = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_cached_tokens = 0
        self.total_reasoning_tokens = 0
        self.total_rescued_stray_calls = 0

    def stats_dict(self) -> dict[str, int]:
        stats = {
            "calls": self.total_calls,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "reasoning_tokens": self.total_reasoning_tokens,
            "cached_tokens": self.total_cached_tokens,
        }
        if self.total_rescued_stray_calls > 0:
            stats["rescued_stray_calls"] = self.total_rescued_stray_calls
        return stats

    async def probe(self) -> ModelCapabilities:
        if self._caps is not None:
            return self._caps
        r = await self._http.get(f"{self.base_url}/models")
        r.raise_for_status()
        data = r.json().get("data", [])
        if not data:
            raise RuntimeError(f"No models reported by {self.base_url}/models")
        entry = data[0]
        if self.requested_model:
            for item in data:
                if item.get("id") == self.requested_model:
                    entry = item
                    break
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
            prompt_cache=bool(caps_dict.get("prompt_cache", False)) if is_tensorfold else False,
            logprobs=bool(caps_dict.get("logprobs", False)) or ("logprobs" in caps_list),
            decides=bool(caps_dict.get("decides", False)) if is_tensorfold else False,
            supported_efforts=supported_efforts,
        )
        self._is_tensorfold = is_tensorfold
        # llama-server reports owned_by="llamacpp" and does not advertise TensorFold thinking_budget.
        self._is_llamacpp = entry.get("owned_by") == "llamacpp"
        return self._caps

    @property
    def caps(self) -> ModelCapabilities:
        if self._caps is None:
            raise RuntimeError("Call await client.probe() before accessing caps")
        return self._caps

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
            if is_tf or not getattr(self, "_chat_template_kwargs_rejected", False):
                payload["chat_template_kwargs"] = {"enable_thinking": False}

        # Always-on reasoning models (e.g. Inkling-2 where reasoning_optional=False) ignore enable_thinking=False;
        # cap their thinking budget / effort to minimal so short fast-route calls do not starve.
        if not spec.enable_thinking and not caps.reasoning_optional:
            if caps.thinking_budget:
                payload["thinking_budget"] = 0
            if "none" in caps.supported_efforts:
                payload["reasoning_effort"] = "none"
            elif "minimal" in caps.supported_efforts:
                payload["reasoning_effort"] = "minimal"

        if spec.enable_thinking:
            if spec.thinking_budget is not None and caps.thinking_budget:
                payload["thinking_budget"] = spec.thinking_budget
            elif (
                spec.thinking_budget is not None
                and getattr(self, "_is_llamacpp", False)
                and not getattr(self, "_reasoning_budget_tokens_rejected", False)
            ):
                # Hard sampler cap. llama.cpp still counts reasoning tokens inside max_tokens,
                # so the caller's max_tokens stays the outer ceiling (no 6144 soft floor).
                payload["reasoning_budget_tokens"] = int(spec.thinking_budget)
            if spec.reasoning_effort and spec.reasoning_effort in caps.supported_efforts:
                payload["reasoning_effort"] = spec.reasoning_effort
            elif spec.thinking_budget is not None and caps.supported_efforts:
                # Map token budgets to reasoning_effort on any server advertising supported_efforts (DeepSeek-V4.1, GLM-5.3, etc.)
                if spec.thinking_budget <= 550 and "minimal" in caps.supported_efforts:
                    payload["reasoning_effort"] = "minimal"
                elif spec.thinking_budget <= 1200 and "low" in caps.supported_efforts:
                    payload["reasoning_effort"] = "low"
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
                if spec.reasoning_effort in ("low", "medium", "high"):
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
        # Only sent to TensorFold backends so Ollama/vLLM/llama.cpp never see an unknown field.
        if getattr(self, "_is_tensorfold", False):
            payload["cortheon"] = False

        return payload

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

        resp = None
        sent = dict(payload)
        for removed in [(), *removals]:
            sent = {key: value for key, value in payload.items() if key not in removed}
            if "reasoning_budget_tokens" in removed:
                sent["max_tokens"] = self._max_tokens_with_reasoning_headroom(sent["max_tokens"])
            try:
                resp = await self._http.post(f"{self.base_url}/chat/completions", json=sent)
            except Exception as exc:
                return None, str(exc), sent
            if resp.status_code == 200:
                if "reasoning_budget_tokens" in removed:
                    self._reasoning_budget_tokens_rejected = True
                if any(k in removed for k in grammar):
                    self._structures_rejected = True
                if "chat_template_kwargs" in removed:
                    self._chat_template_kwargs_rejected = True
                if "reasoning_effort" in removed:
                    self._reasoning_effort_rejected = True
                return resp, None, sent
            if resp.status_code not in (400, 422):
                break

        if resp is not None and resp.status_code in (400, 422):
            cur_payload = dict(sent)
            ctx_match = re.search(
                r"at\s+most\s+(\d+)\s+(?:reply|completion)\s+tokens",
                resp.text,
                re.IGNORECASE,
            )
            if "max_tokens" in cur_payload and (
                ctx_match is not None
                or "context window" in resp.text.lower()
                or "context length" in resp.text.lower()
            ):
                orig_mt = int(cur_payload["max_tokens"])
                new_mt = (
                    max(256, min(orig_mt - 1, int(ctx_match.group(1)) - 32))
                    if ctx_match is not None
                    else max(512, orig_mt // 2)
                )
                if new_mt < orig_mt:
                    cur_payload["max_tokens"] = new_mt
                    if "thinking_budget" in cur_payload and int(cur_payload["thinking_budget"]) >= new_mt:
                        cur_payload["thinking_budget"] = (
                            max(256, new_mt - 1024) if new_mt > 1280 else max(128, new_mt // 2)
                        )
                    try:
                        resp_ctx = await self._http.post(f"{self.base_url}/chat/completions", json=cur_payload)
                    except Exception as exc:
                        return None, str(exc), cur_payload
                    if resp_ctx.status_code == 200:
                        return resp_ctx, None, cur_payload
                    resp = resp_ctx
                    sent = cur_payload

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

    async def complete(self, spec: CallSpec) -> CompletionResult:
        await self.probe()
        caps = self.caps
        payload = self._build_payload(spec)
        async with self._sem:
            t0 = time.perf_counter()
            resp, err, payload = await self._post_with_fallback(payload)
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
            self.total_calls += 1
            self.total_prompt_tokens += prompt_tok
            self.total_completion_tokens += comp_tok
            self.total_cached_tokens += cached_tok
            self.total_reasoning_tokens += reason_tok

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
                    resp2, _, _ = await self._post_with_fallback(retry_payload)
                    dt = time.perf_counter() - t0
                    if resp2 is not None:
                        resp2_json = resp2.json()
                        c2, r2, fr2, pt2, ct2, cat2, rt2 = self._parse_completion_json(resp2_json)
                        lp2, top_lp2 = self._parse_logprobs(resp2_json)
                        self.total_calls += 1
                        self.total_prompt_tokens += pt2
                        self.total_completion_tokens += ct2
                        self.total_cached_tokens += cat2
                        self.total_reasoning_tokens += rt2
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
                    self.total_rescued_stray_calls += rescued_stray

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

    async def warm_prefix(self, messages: list[dict[str, str]], enable_thinking: bool = True) -> None:
        """Populate TensorFold's prompt cache for a shared prefix before B=4..8 parallel fan-out."""
        await self.probe()
        if not self.caps.prompt_cache:
            return
        await self.complete(
            CallSpec(
                messages=messages,
                tag="warm_cache",
                max_tokens=1,
                temperature=0.0,
                enable_thinking=enable_thinking,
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
        picked = raw_text.strip().strip("`\"' \t\r\n.,:;!?*")
        if picked in choices:
            return picked
        if finish_reason == "length":
            return ""
        # Check last non-empty line first (handles brief non-grammar preambles ending in the label)
        lines = [ln.strip().strip("`\"' \t.,:;!?*") for ln in raw_text.splitlines() if ln.strip()]
        if lines:
            last_line = lines[-1]
            if last_line in choices:
                return last_line
            line_matches = [
                c
                for c in sorted(choices, key=len, reverse=True)
                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(c)}(?![A-Za-z0-9_])", last_line)
            ]
            if len(line_matches) == 1:
                return line_matches[0]
        # Exact word-boundary fallback (longest choice first); require a UNIQUE match
        matches = [
            c
            for c in sorted(choices, key=len, reverse=True)
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(c)}(?![A-Za-z0-9_])", raw_text)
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
        best_lp_by_choice: dict[str, float] = {}
        for entry in res.top_logprobs:
            tok = str(entry.get("token", "")).strip("`\"' \t\r\n.,:;!?*")
            lp_raw = entry.get("logprob")
            if not tok or lp_raw is None:
                continue
            canonical = tok if tok in choices else alias_map.get(tok, "")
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
        if not (use_logprobs and self.caps.logprobs):
            picked, res = await self.decide_choice(prompt, choices, system=system, tag=tag)
            return picked, None, None, res

        use_grammar = self._use_grammar_for_choices()
        top_k_lp = min(20, max(5, len(choices)))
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

        # If grammar masking suppressed alternative token logprobs and a single-token alias map exists,
        # probe unmasked single-token logits to recover calibrated runner-up margins.
        if (
            res.ok
            and use_grammar
            and alias_to_choice
            and (margin is None or len(res.top_logprobs) < 2)
        ):
            tok_choices = [single_token_map[c] for c in choices]  # type: ignore[index]
            legend = ", ".join(f"{single_token_map[c]}={c}" for c in choices)  # type: ignore[index]
            unmasked_spec = CallSpec(
                messages=[
                    {
                        "role": "system",
                        "content": f"{system} Reply with ONLY one single character from: {', '.join(tok_choices)} ({legend}).",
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
                    picked = mapped_pick
                if conf2 is not None and (not picked or mapped_pick == picked):
                    return picked, conf2, margin2, res2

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
