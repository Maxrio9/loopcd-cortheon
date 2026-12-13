"""Unified FlashForge orchestrator: routing, parallel verification, repo worktree mode,
and zero-weight episodic reflexion learning.
"""

from __future__ import annotations

from collections import Counter
import dataclasses
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .client import CallSpec, TensorFoldClient, _QWEN4_RE, direct_sampling_for_model
from .code_forge import CodeCandidate, CodeForgeTrace, solve_code
from .flywheel import record_live_trace
from .hardware import (
    HardwareProfile,
    ParallelismPolicy,
    ScalingCurve,
    build_parallelism_policy,
    infer_hardware_profile,
    probe_live_scaling,
)
from .lean_verify import LeanVerifyTrace, solve_lean
from .memory import EpisodicMemory
from .reason_forge import ReasonForgeTrace, _answers_equivalent, solve_reasoning
from .router import RouteDecision, TaskMode, classify_task, route_task
from .sandbox import extract_python_code, run_in_ephemeral_worktree
from .schemas import LESSON_DISTILL_SCHEMA
from .skill_forge import SkillForge
from .skill_loader import SkillPack
from .think_forge import ThinkForgeTrace, solve_open_ended


@dataclass
class ForgeConfig:
    base_url: str = "http://127.0.0.1:8080/v1"
    referee_url: Optional[str] = None
    model: Optional[str] = None
    api_key: Optional[str] = None
    num_streams: int = 4
    deep: bool = False
    enable_memory: bool = True
    memory_db: Optional[Path] = None
    sandbox_timeout_s: float = 10.0
    record_flywheel: bool = False
    flywheel_path: Optional[Path] = None
    code_hc2: bool = True
    reason_answer_room: int = 2500
    reason_deep_escalate_budget: Optional[int] = 26000
    hardware_profile: HardwareProfile = "auto"
    scaling_curve: Optional[ScalingCurve] = None
    auto_probe_hardware: bool = False
    strict_gates: bool = True
    gate_min_confidence: float = 0.60
    gate_min_margin: float = 0.35
    code_speedup_threshold: float = 1.50
    code_speedup_c4_threshold: float = 1.65
    code_abs_c4_tok_s_threshold: float = 400.0
    direct_thinking_budget: int = 6000
    direct_max_tokens: int = 8192
    fallback_to_direct_on_error: bool = True
    request_timeout_s: float = 900.0
    enable_skill_forge: bool = True
    card_free: bool = False
    active_repl_probe: bool = False
    playbook_path: Optional[Path] = None
    stream: bool = False
    speculative: Optional[bool] = None
    adaptive_compute: bool = False
    max_pal_repairs: int = 1
    extra_rules: list[str] = field(default_factory=list)
    # LoopCD is deactivated by default (pure Cortheon over standard /v1/chat/completions).
    loopcd_enabled: bool = False
    loopcd_logits: Optional[float] = None
    # Qwen4-35B-A3B hard code needs ~30K reasoning tokens when run directly on single-GPU/unoracled.
    qwen4_direct_code_thinking_budget: int = 32768
    qwen4_direct_code_max_tokens: int = 45120
    basalt_answer_room: Optional[str] = None
    require_secondary_confirm: bool = False


def _native_direct_spec(
    prompt: str,
    *,
    tag: str,
    seed: int = 1,
    thinking_budget: int = 6000,
    max_tokens: int = 8192,
    model_id: str = "",
) -> CallSpec:
    temperature, top_p, top_k = direct_sampling_for_model(model_id)
    return CallSpec(
        messages=[{"role": "user", "content": prompt}],
        tag=tag,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=0,
        seed=seed,
        enable_thinking=True,
        thinking_budget=thinking_budget,
        reasoning_effort=None if thinking_budget >= 16384 else "high",
        loop_guard=False,
    )


async def solve_direct_consensus(
    client: TensorFoldClient,
    prompt: str,
    *,
    extract_key_fn: Callable[[str], str],
    thinking_budget: int = 6000,
    max_tokens: int = 8192,
    seeds: tuple[int, int, int] = (1, 2, 3),
) -> dict[str, Any]:
    """2-of-3 native high-effort consensus with deterministic tiebreaker for MCQ / direct tasks."""
    r1, r2 = await client.batch(
        [
            _native_direct_spec(prompt, tag="direct_s1", seed=seeds[0], thinking_budget=thinking_budget, max_tokens=max_tokens),
            _native_direct_spec(prompt, tag="direct_s2", seed=seeds[1], thinking_budget=thinking_budget, max_tokens=max_tokens),
        ]
    )
    k1 = extract_key_fn(r1.content or "") if r1.ok else ""
    k2 = extract_key_fn(r2.content or "") if r2.ok else ""
    if k1 and k1 == k2:
        return {
            "answer_key": k1,
            "text": r1.content or "",
            "consensus": "fast_pair",
            "candidates": [k1, k2],
            "escalated": False,
        }

    r3 = await client.complete(
        _native_direct_spec(prompt, tag="direct_s3", seed=seeds[2], thinking_budget=thinking_budget, max_tokens=max_tokens)
    )
    k3 = extract_key_fn(r3.content or "") if r3.ok else ""
    cand_keys = [k1, k2, k3]
    valid = [(k, r) for k, r in ((k1, r1), (k2, r2), (k3, r3)) if k]
    if not valid:
        fallback_txt = next((r.content for r in (r1, r2, r3) if r.ok and (r.content or "").strip()), "")
        return {
            "answer_key": "",
            "text": fallback_txt or "",
            "consensus": "empty_fallback",
            "candidates": cand_keys,
            "escalated": True,
        }

    counts = Counter(k for k, _ in valid)
    top_key, top_cnt = counts.most_common(1)[0]
    if top_cnt >= 2 or len(counts) == 1:
        win_txt = next(r.content for k, r in valid if k == top_key)
        return {
            "answer_key": top_key,
            "text": win_txt or "",
            "consensus": "majority_2of3" if top_cnt >= 2 else "single_valid",
            "candidates": cand_keys,
            "escalated": True,
        }

    blocks = []
    for idx, (k, r_obj) in enumerate(valid, 1):
        body = (r_obj.content or "").strip()
        reas = (r_obj.reasoning or "").strip()
        tail = (body if len(body) >= 120 else f"{reas[-900:]}\n{body}").strip()[-1200:]
        blocks.append(f"CANDIDATE {idx} (Answer: {k}):\n{tail}")
    judge_prompt = (
        f"PROBLEM:\n{prompt.strip()}\n\n"
        + "\n\n---\n\n".join(blocks)
        + "\n\nCompare every candidate carefully against the question and choose the exact right answer. "
        "Put the single final answer in \\boxed{}."
    )
    rj = await client.complete(
        CallSpec(
            messages=[{"role": "user", "content": judge_prompt}],
            tag="direct_tiebreak",
            max_tokens=3000,
            temperature=0.0,
            seed=seeds[0],
            enable_thinking=True,
            thinking_budget=1500,
            reasoning_effort="high",
            loop_guard=False,
        )
    )
    kj = extract_key_fn(rj.content or "") if rj.ok else ""
    win_k = kj or valid[0][0]
    win_txt = (rj.content or "") if kj else (valid[0][1].content or "")
    return {
        "answer_key": win_k,
        "text": win_txt,
        "consensus": "tiebreak_judge" if kj else "tiebreak_fallback",
        "candidates": cand_keys,
        "escalated": True,
    }


@dataclass
class ForgeResult:
    mode: TaskMode
    answer: str
    code: str = ""
    raw_trace: Any = None
    wall_s: float = 0.0
    token_stats: dict[str, int] = field(default_factory=dict)
    lesson_learned: Optional[str] = None
    verified: bool = False
    flywheel_recorded: bool = False
    route_decision: Optional[RouteDecision] = None
    hardware_policy: Optional[ParallelismPolicy] = None
    fallback_used: bool = False
    error: Optional[str] = None
    cancelled_calls: int = 0
    usage_complete: bool = True
    partial_completion_tokens: int = 0
    spec_hits: int = 0


SolveResult = ForgeResult


def _is_failing_code_candidate(cand: CodeCandidate) -> bool:
    return bool(
        cand.syntax_error
        or cand.fatal_error
        or cand.redteam_fatal
        or cand.failed_tests
        or cand.redteam_failures
        or (cand.total_checks > 0 and not cand.perfect)
    )


def _format_code_failure_reason(cand: CodeCandidate) -> str:
    if cand.syntax_error:
        return f"syntax_error: {cand.syntax_error[:200]}"
    if cand.fatal_error:
        return f"fatal_error: {cand.fatal_error[:200]}"
    if cand.redteam_fatal:
        return f"redteam_fatal: {cand.redteam_fatal[:200]}"
    if cand.redteam_failures:
        return f"redteam_failures ({cand.name}): {', '.join(cand.redteam_failures[:4])}"
    if cand.failed_tests:
        return f"failed_tests ({cand.name}): {', '.join(cand.failed_tests[:4])}"
    if cand.total_checks > 0 and not cand.perfect:
        return f"partial_pass ({cand.name}): {cand.total_passed}/{cand.total_checks}"
    return f"wave1_failed ({cand.name})"


def _extract_reason_flywheel_pair(
    trace: ReasonForgeTrace,
) -> Optional[tuple[str, str, str, dict[str, Any]]]:
    """Return `(chosen, rejected, rejected_reason, metadata)` for a Wave-2 ReasonForge rescue."""
    if not trace.wave2_triggered:
        return None
    final_ans = (trace.final_answer or "").strip()
    chosen = (trace.final_explanation or "").strip() or final_ans
    if not chosen:
        return None

    consensus_low = (trace.consensus_type or "").lower()
    w2_consensus = bool(
        final_ans
        and consensus_low
        and consensus_low != "fallback_extract"
        and (
            "wave2" in consensus_low
            or "consensus" in consensus_low
            or "pairwise_tiebreak" in consensus_low
        )
    )
    if not (trace.verified or w2_consensus):
        return None

    rejected = ""
    rejected_reason = ""
    rejected_branch = ""

    # Pass 1: Prefer a Wave-1 branch with a distinct wrong answer
    for o in trace.wave1_outcomes:
        o_ans = (o.norm_answer or o.raw_answer or "").strip()
        if o_ans and final_ans and not _answers_equivalent(o_ans, final_ans):
            cand = (o.raw_content or "").strip() or (o.code or "").strip() or f"ANSWER: {o_ans}"
            if cand and cand != chosen:
                rejected = cand
                rejected_branch = o.name
                rejected_reason = f"wave1_wrong_answer ({o.name}: got={o_ans!r}, winner={final_ans!r})"
                break

    # Pass 2: Wave-1 branch that errored / failed sandbox execution / produced no answer
    if not rejected:
        for o in trace.wave1_outcomes:
            exec_failed = o.exec_result is not None and not o.exec_result.ok
            no_ans = not (o.norm_answer or o.raw_answer or "").strip()
            if o.error or exec_failed or no_ans:
                err_txt = (
                    (o.error or "").strip()
                    or (o.exec_result.short_error(250) if exec_failed and o.exec_result else "")
                )
                cand = (o.raw_content or "").strip() or (o.code or "").strip() or err_txt
                if cand and cand != chosen:
                    rejected = cand
                    rejected_branch = o.name
                    rejected_reason = err_txt or f"wave1_failed ({o.name})"
                    break

    # Pass 3: Graveyard fallback when wave1_outcomes had no extractable rejected text
    if not rejected and trace.graveyard:
        gv = "\n".join(g.strip() for g in trace.graveyard[:4] if g and g.strip()).strip()
        if gv and gv != chosen:
            rejected = gv
            rejected_reason = "wave1_graveyard"

    if not rejected or rejected == chosen:
        return None

    metadata = {
        "mode": "reason",
        "wave2_triggered": bool(trace.wave2_triggered),
        "wave2_reason": trace.wave2_reason,
        "consensus_type": trace.consensus_type,
        "final_answer": final_ans,
        "trace_verified": bool(trace.verified),
        "recovered_from_disagreement": bool(trace.recovered_from_disagreement),
        "rejected_branch": rejected_branch,
    }
    return chosen, rejected, rejected_reason, metadata


def _extract_code_flywheel_pair(
    trace: CodeForgeTrace,
) -> Optional[tuple[str, str, str, dict[str, Any]]]:
    """Return `(chosen, rejected, rejected_reason, metadata)` for a Red-Team/Wave-2 CodeForge rescue."""
    if not trace.recovered_by_redteam_or_wave2:
        return None
    chosen = (trace.winner_code or "").strip()
    if not chosen:
        return None

    failing_w1 = [c for c in trace.wave1_candidates if _is_failing_code_candidate(c)]
    rejected = ""
    rejected_reason = ""
    rejected_name = ""

    # Pass 1: Prefer a failing Wave-1 candidate with distinct executable code
    for cand in failing_w1:
        cand_code = (cand.code or "").strip()
        if cand_code and cand_code != chosen:
            rejected = cand_code
            rejected_name = cand.name
            rejected_reason = _format_code_failure_reason(cand)
            break

    # Pass 2: Fallback to raw model output if failing candidate had no extracted code block
    if not rejected:
        for cand in failing_w1:
            cand_raw = (cand.raw_content or "").strip()
            if cand_raw and cand_raw != chosen:
                rejected = cand_raw
                rejected_name = cand.name
                rejected_reason = _format_code_failure_reason(cand)
                break

    if not rejected or rejected == chosen:
        return None

    metadata = {
        "mode": "code",
        "winner_name": trace.winner_name,
        "wave2_triggered": bool(trace.wave2_triggered),
        "wave2_reason": trace.wave2_reason,
        "redteam_valid_kills": list(trace.redteam_valid_kills),
        "trace_verified": bool(trace.verified),
        "recovered_by_redteam_or_wave2": bool(trace.recovered_by_redteam_or_wave2),
        "rejected_candidate": rejected_name,
    }
    return chosen, rejected, rejected_reason, metadata


class FlashForge:
    """High-level frozen-weights reasoning environment for Qwen3.8-Flash-Next."""

    def __init__(self, config: Optional[ForgeConfig] = None) -> None:
        self.config = config or ForgeConfig()
        self.client = TensorFoldClient(
            base_url=self.config.base_url,
            model=self.config.model,
            api_key=self.config.api_key,
            timeout_s=self.config.request_timeout_s,
            max_parallel=max(8, self.config.num_streams),
            stream=self.config.stream,
            loopcd_enabled=self.config.loopcd_enabled,
            loopcd_logits=self.config.loopcd_logits,
            basalt_answer_room=self.config.basalt_answer_room,
        )
        self.referee_client = (
            TensorFoldClient(
                base_url=self.config.referee_url,
                api_key=self.config.api_key,
                timeout_s=self.config.request_timeout_s,
                loopcd_enabled=self.config.loopcd_enabled,
                basalt_answer_room=self.config.basalt_answer_room,
            )
            if self.config.referee_url
            else None
        )
        self.skills = SkillPack()
        self.memory = EpisodicMemory(
            db_path=self.config.memory_db,
            enabled=self.config.enable_memory,
        )
        self._hardware_policy: Optional[ParallelismPolicy] = None
        self.skill_forge = SkillForge(
            playbook_path=self.config.playbook_path,
            enabled=self.config.enable_skill_forge,
        )

    async def resolve_hardware_policy(self) -> ParallelismPolicy:
        """Resolve and cache the active hardware topology and parallelism policy."""
        if self._hardware_policy is not None:
            return self._hardware_policy
        if getattr(self.client, "_caps", None) is None:
            await self.client.probe()
        is_tf = getattr(self.client, "_is_tensorfold", True)
        is_local_engine = bool(getattr(self.client, "_is_basalt", False) or getattr(self.client, "_is_llamacpp", False))
        resolved = infer_hardware_profile(
            self.config.base_url,
            self.config.hardware_profile,
            is_tensorfold=is_tf,
            is_local_engine=is_local_engine,
        )
        scaling = self.config.scaling_curve
        if scaling is None and self.config.auto_probe_hardware and resolved == "single_gpu":
            scaling = await probe_live_scaling(self.client)
        self._hardware_policy = build_parallelism_policy(
            resolved,
            num_streams=self.config.num_streams,
            deep=self.config.deep,
            scaling=scaling,
            code_speedup_threshold=self.config.code_speedup_threshold,
            code_speedup_c4_threshold=self.config.code_speedup_c4_threshold,
            code_abs_c4_tok_s_threshold=self.config.code_abs_c4_tok_s_threshold,
        )
        if _QWEN4_RE.search(self._current_model_id()):
            pol = self._hardware_policy
            if pol.direct_code_thinking_budget < self.config.qwen4_direct_code_thinking_budget:
                self._hardware_policy = dataclasses.replace(
                    pol,
                    direct_code_thinking_budget=self.config.qwen4_direct_code_thinking_budget,
                    direct_code_max_tokens=max(pol.direct_code_max_tokens, self.config.qwen4_direct_code_max_tokens),
                    summary=pol.summary + f"; qwen4_direct_code={self.config.qwen4_direct_code_thinking_budget}",
                )
        return self._hardware_policy

    async def __aenter__(self) -> "FlashForge":
        await self.client.probe()
        if self.referee_client:
            await self.referee_client.probe()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    async def close(self) -> None:
        await self.client.close()
        if self.referee_client:
            await self.referee_client.close()
        self.memory.close()

    async def _distill_lesson(self, domain: str, problem: str, graveyard: list[str], fix_note: str) -> Optional[str]:
        if not self.config.enable_memory or not graveyard:
            return None
        prompt = (
            f"DOMAIN: {domain}\n"
            f"TASK SUMMARY: {problem[:600]}\n"
            f"WHAT FAILED IN WAVE 1:\n" + "\n".join(graveyard[:4]) + "\n"
            f"HOW WAVE 2 / VERIFICATION FIXED IT:\n{fix_note[:600]}\n\n"
            "Distill ONE short, generalizable engineering/reasoning lesson (NOT problem-specific constants!) "
            "that prevents this mistake class in future tasks."
        )
        res = await self.client.complete(
            CallSpec(
                messages=[{"role": "user", "content": prompt}],
                tag="distill_lesson",
                max_tokens=220,
                temperature=0.0,
                enable_thinking=False,
                json_schema=LESSON_DISTILL_SCHEMA,
                schema_name="lesson",
            )
        )
        obj = res.json_payload()
        if not obj:
            return None
        rule = str(obj.get("verified_rule", "")).strip()
        if len(rule) < 12:
            return None
        self.memory.add(
            domain=domain,
            symptom=str(obj.get("symptom", "")),
            dead_end=str(obj.get("dead_end", "")),
            verified_rule=rule,
        )
        return rule

    def _current_model_id(self) -> str:
        caps = getattr(self.client, "_caps", None)
        if caps is not None and getattr(caps, "model_id", ""):
            return str(caps.model_id)
        return str(self.config.model or getattr(self.client, "requested_model", None) or "")

    def _maybe_record_flywheel(self, prompt: str, trace: Any) -> bool:
        """Record a verified Wave-2/Red-Team rescue pair into the local flywheel JSONL store.

        Never raises: any I/O or extraction failure is swallowed so solves never crash.
        """
        if not self.config.record_flywheel:
            return False
        try:
            if isinstance(trace, ReasonForgeTrace):
                extracted = _extract_reason_flywheel_pair(trace)
                domain = "math"
                source = "live_reason_forge"
            elif isinstance(trace, CodeForgeTrace):
                extracted = _extract_code_flywheel_pair(trace)
                domain = "code"
                source = "live_code_forge"
            else:
                return False

            if extracted is None:
                return False

            chosen, rejected, rejected_reason, metadata = extracted
            log_path = (
                Path(self.config.flywheel_path)
                if self.config.flywheel_path is not None
                else Path.home() / ".cortheon" / "flywheel.jsonl"
            )
            record_live_trace(
                log_path,
                prompt=prompt,
                chosen=chosen,
                rejected=rejected,
                domain=domain,
                model=self._current_model_id(),
                chosen_verified=True,
                rejected_reason=rejected_reason,
                source=source,
                metadata=metadata,
            )
            return True
        except Exception:
            return False

    async def _run_direct_pass(
        self,
        prompt: str,
        *,
        decision: RouteDecision,
        policy: ParallelismPolicy,
        t0: float,
        emit: Callable[[dict[str, Any]], None],
        tag: str = "direct_pass",
        fallback_used: bool = False,
        seed: Optional[int] = None,
    ) -> ForgeResult:
        if decision.budget_profile == "direct_code":
            thinking_budget = policy.direct_code_thinking_budget
            max_tokens = policy.direct_code_max_tokens
        else:
            thinking_budget = self.config.direct_thinking_budget
            max_tokens = self.config.direct_max_tokens

        ctx_len = int(getattr(getattr(self.client, "_caps", None), "context_length", 32768) or 32768)
        est_prompt = max(128, len(prompt) // 3 + 256)
        avail = max(1024, ctx_len - est_prompt)
        max_tokens = min(max_tokens, avail)
        if max_tokens > 2560:
            thinking_budget = min(thinking_budget, max(512, max_tokens - 2048))
        else:
            thinking_budget = min(thinking_budget, max(256, max_tokens // 2))

        res = await self.client.complete(
            _native_direct_spec(
                prompt,
                tag=tag,
                seed=(1 if seed is None else int(seed)),
                thinking_budget=thinking_budget,
                max_tokens=max_tokens,
                model_id=self._current_model_id(),
            )
        )
        wall_s = time.perf_counter() - t0
        stats, cancelled, complete, partial = self._usage_fields()
        emit(
            {
                "engine": "direct",
                "event": "done",
                "elapsed_s": wall_s,
                "summary": "direct fallback complete" if fallback_used else "direct pass complete",
                "verified": False,
                "cancelled_calls": cancelled,
                "usage_complete": complete,
            }
        )
        return ForgeResult(
            mode="direct",
            answer=res.content,
            wall_s=wall_s,
            token_stats=stats,
            verified=False,
            route_decision=decision,
            hardware_policy=policy,
            fallback_used=fallback_used,
            error=(None if res.ok else (res.raw_error or "direct_call_failed")),
            cancelled_calls=cancelled,
            usage_complete=complete,
            partial_completion_tokens=partial,
        )

    async def _fallback_to_direct(
        self,
        prompt: str,
        *,
        from_mode: TaskMode,
        reason: str,
        decision: RouteDecision,
        policy: ParallelismPolicy,
        t0: float,
        emit: Callable[[dict[str, Any]], None],
        seed: Optional[int] = None,
    ) -> ForgeResult:
        emit({"engine": from_mode, "event": "fallback", "reason": reason})
        fb_decision = RouteDecision(
            mode="direct",
            proposed_mode=decision.proposed_mode,
            confidence=decision.confidence,
            margin=decision.margin,
            deterministic=decision.deterministic,
            escalated=False,
            gate_reason=f"fallback_from_{from_mode}_{reason.split(':', 1)[0]}",
            budget_profile="direct_code" if from_mode == "code" else decision.budget_profile,
        )
        return await self._run_direct_pass(
            prompt,
            decision=fb_decision,
            policy=policy,
            t0=t0,
            emit=emit,
            tag="direct_fallback",
            fallback_used=True,
            seed=seed,
        )

    async def _run_escalated_mode(
        self,
        *,
        mode: TaskMode,
        prompt: str,
        decision: RouteDecision,
        policy: ParallelismPolicy,
        t0: float,
        external_test_code: Optional[str],
        learn: bool,
        on_event: Optional[Any],
        emit: Callable[[dict[str, Any]], None],
        seed: Optional[int] = None,
    ) -> ForgeResult:
        if mode == "code":
            code_kwargs: dict[str, Any] = (
                {
                    "num_wave1_streams": min(2, policy.code_streams),
                    "deep": False,
                    "allow_sample_first": False,
                    "enable_redteam": False,
                    "enable_wave3": False,
                    "impl_think_budget": 14000,
                    "impl_answer_room": 5000,
                    "oracle_think_budget": 2000,
                    "native_sampler": True,
                }
                if self.config.code_hc2
                else {
                    "num_wave1_streams": policy.code_streams,
                    "deep": self.config.deep,
                }
            )
            if seed is not None:
                code_kwargs["seed"] = int(seed)
            trace: CodeForgeTrace = await solve_code(
                client=self.client,
                skills=self.skills,
                memory=self.memory,
                problem=prompt,
                sandbox_timeout_s=self.config.sandbox_timeout_s,
                external_test_code=external_test_code,
                skill_forge=self.skill_forge if self.config.enable_skill_forge else None,
                card_free=self.config.card_free,
                active_repl_probe=self.config.active_repl_probe,
                on_event=on_event,
                **code_kwargs,
            )
            if self.config.enable_skill_forge and trace.used_bullet_ids:
                self.skill_forge.playbook.record_outcome(trace.used_bullet_ids, succeeded=bool(trace.verified))
            lesson = None
            if learn and trace.recovered_by_redteam_or_wave2 and trace.graveyard:
                lesson = await self._distill_lesson(
                    "code",
                    prompt,
                    trace.graveyard,
                    f"Winner `{trace.winner_name}` passed checks after Red-Team/Wave-2 repair.",
                )
            if learn and self.config.enable_skill_forge and trace.repair_trajectories and trace.verified:
                try:
                    best_tr = trace.repair_trajectories[0]
                    await self.skill_forge.curate_from_trace(
                        self.client,
                        domain="code",
                        problem=prompt,
                        failed_code=str(best_tr.get("initial_code", "")),
                        failure_error=str(best_tr.get("feedback", "")),
                        repaired_code=str(best_tr.get("repaired_code", "")),
                        source_stage=str(best_tr.get("stage", "tir_repair")),
                    )
                except Exception:
                    pass
            flywheel_recorded = self._maybe_record_flywheel(prompt, trace)
            if flywheel_recorded:
                emit({"engine": "code", "event": "flywheel_recorded", "domain": "code"})
            fence = getattr(trace, "target_language", None) or "python"
            formatted = f"```{fence}\n{trace.winner_code}\n```" if (trace.winner_code or "").strip() else ""
            stats, cancelled, complete, partial = self._usage_fields(trace)
            return ForgeResult(
                mode="code",
                answer=formatted,
                code=trace.winner_code,
                raw_trace=trace,
                wall_s=time.perf_counter() - t0,
                token_stats=stats,
                lesson_learned=lesson,
                verified=trace.verified,
                flywheel_recorded=flywheel_recorded,
                route_decision=decision,
                hardware_policy=policy,
                cancelled_calls=cancelled,
                usage_complete=complete,
                partial_completion_tokens=partial,
            )

        if mode == "lean":
            ltrace: LeanVerifyTrace = await solve_lean(
                client=self.client,
                problem=prompt,
                num_streams=self.config.num_streams,
                timeout_s=max(20.0, float(self.config.sandbox_timeout_s) * 2.5),
                on_event=on_event,
            )
            wall_s = time.perf_counter() - t0
            formatted = f"```lean\n{ltrace.winner_code}\n```" if ltrace.winner_code else ""
            stats, cancelled, complete, partial = self._usage_fields(ltrace)
            return ForgeResult(
                mode="lean",
                answer=formatted,
                code=ltrace.winner_code,
                raw_trace=ltrace,
                wall_s=wall_s,
                token_stats=stats,
                verified=bool(ltrace.verified),
                route_decision=decision,
                hardware_policy=policy,
                cancelled_calls=cancelled,
                usage_complete=complete,
                partial_completion_tokens=partial,
            )

        if mode == "think":
            ttrace: ThinkForgeTrace = await solve_open_ended(
                client=self.client,
                memory=self.memory,
                problem=prompt,
                referee_client=self.referee_client,
                num_streams=policy.think_streams,
                deep=self.config.deep,
            )
            wall_s = time.perf_counter() - t0
            think_verified = bool(ttrace.quant_verified)
            stats, cancelled, complete, partial = self._usage_fields(ttrace)
            emit(
                {
                    "engine": "think",
                    "event": "done",
                    "elapsed_s": round(wall_s, 2),
                    "verified": think_verified,
                    "cancelled_calls": cancelled,
                    "usage_complete": complete,
                    "summary": "council synthesis complete",
                }
            )
            return ForgeResult(
                mode="think",
                answer=ttrace.final_answer,
                raw_trace=ttrace,
                wall_s=wall_s,
                token_stats=stats,
                verified=think_verified,
                route_decision=decision,
                hardware_policy=policy,
                cancelled_calls=cancelled,
                usage_complete=complete,
                partial_completion_tokens=partial,
            )

        # mode == "reason"
        rtrace: ReasonForgeTrace = await solve_reasoning(
            client=self.client,
            skills=self.skills,
            memory=self.memory,
            problem=prompt,
            num_wave1_streams=policy.reason_streams,
            sandbox_timeout_s=self.config.sandbox_timeout_s,
            deep=self.config.deep,
            max_pal_repairs=self.config.max_pal_repairs,
            skill_forge=self.skill_forge if self.config.enable_skill_forge else None,
            card_free=self.config.card_free,
            active_repl_probe=self.config.active_repl_probe,
            speculative=self.config.speculative,
            adaptive_compute=self.config.adaptive_compute,
            extra_rules=self.config.extra_rules,
            on_event=on_event,
            answer_room=self.config.reason_answer_room,
            deep_escalate_budget=self.config.reason_deep_escalate_budget,
            seed=seed,
        )
        if self.config.enable_skill_forge and rtrace.used_bullet_ids:
            self.skill_forge.playbook.record_outcome(rtrace.used_bullet_ids, succeeded=bool(rtrace.verified))
        lesson = None
        if learn and rtrace.recovered_from_disagreement and rtrace.graveyard:
            lesson = await self._distill_lesson(
                "reason",
                prompt,
                rtrace.graveyard,
                f"Resolved to `{rtrace.final_answer}` via {rtrace.consensus_type}.",
            )
        if learn and self.config.enable_skill_forge and rtrace.repair_trajectories and rtrace.verified:
            try:
                best_tr = rtrace.repair_trajectories[0]
                await self.skill_forge.curate_from_trace(
                    self.client,
                    domain="math",
                    problem=prompt,
                    failed_code=str(best_tr.get("initial_code", "")),
                    failure_error=str(best_tr.get("feedback", "")),
                    repaired_code=str(best_tr.get("repaired_code", "")),
                    source_stage=str(best_tr.get("stage", "pal_tir_repair")),
                    expected_answer=rtrace.final_answer,
                )
            except Exception:
                pass
        flywheel_recorded = self._maybe_record_flywheel(prompt, rtrace)
        if flywheel_recorded:
            emit({"engine": "reason", "event": "flywheel_recorded", "domain": "math"})
        stats, cancelled, complete, partial = self._usage_fields(rtrace)
        return ForgeResult(
            mode="reason",
            answer=rtrace.final_answer,
            raw_trace=rtrace,
            wall_s=time.perf_counter() - t0,
            token_stats=stats,
            lesson_learned=lesson,
            verified=rtrace.verified,
            flywheel_recorded=flywheel_recorded,
            route_decision=decision,
            hardware_policy=policy,
            cancelled_calls=cancelled,
            usage_complete=complete,
            partial_completion_tokens=partial,
            spec_hits=int(getattr(rtrace, "spec_hits", 0) or 0),
        )

    async def route(
        self,
        prompt: str,
        *,
        external_test_code: Optional[str] = None,
    ) -> tuple[RouteDecision, ParallelismPolicy]:
        """Probe backend capabilities and compute routing + hardware parallelism policy."""
        await self.client.probe()
        policy = await self.resolve_hardware_policy()
        decision = await route_task(
            self.client,
            prompt,
            has_external_tests=bool(external_test_code),
            policy=policy,
            gate_min_confidence=self.config.gate_min_confidence,
            gate_min_margin=self.config.gate_min_margin,
            strict_gates=self.config.strict_gates,
            require_secondary_confirm=self.config.require_secondary_confirm,
        )
        return decision, policy

    def _usage_fields(self, raw_trace: Any = None) -> tuple[dict[str, int], int, bool, int]:
        stats = dict(self.client.stats_dict())
        client_cancelled = int(stats.get("cancelled_calls", 0))
        trace_cancelled = int(getattr(raw_trace, "cancelled_calls", 0) or 0) if raw_trace is not None else 0
        cancelled = max(client_cancelled, trace_cancelled)
        stats["cancelled_calls"] = cancelled
        partial = max(
            int(stats.get("partial_completion_tokens", 0)),
            int(getattr(raw_trace, "partial_completion_tokens", 0) or 0) if raw_trace is not None else 0,
        )
        if partial > 0:
            stats["partial_completion_tokens"] = partial
        return stats, cancelled, (cancelled == 0), partial

    async def solve(
        self,
        prompt: str,
        *,
        force_mode: Optional[TaskMode] = None,
        external_test_code: Optional[str] = None,
        learn: bool = True,
        on_event: Optional[Any] = None,
        precomputed_route: Optional[RouteDecision] = None,
        seed: Optional[int] = None,
    ) -> ForgeResult:
        import contextlib

        await self.client.probe()
        policy = await self.resolve_hardware_policy()
        scope_cm = (
            self.client.usage_scope()
            if callable(getattr(self.client, "usage_scope", None))
            else contextlib.nullcontext()
        )
        with scope_cm:
            if not callable(getattr(self.client, "usage_scope", None)):
                self.client.reset_stats()
            return await self._solve_scoped(
                prompt,
                policy=policy,
                force_mode=force_mode,
                external_test_code=external_test_code,
                learn=learn,
                on_event=on_event,
                precomputed_route=precomputed_route,
                seed=seed,
            )

    async def _solve_scoped(
        self,
        prompt: str,
        *,
        policy: ParallelismPolicy,
        force_mode: Optional[TaskMode] = None,
        external_test_code: Optional[str] = None,
        learn: bool = True,
        on_event: Optional[Any] = None,
        precomputed_route: Optional[RouteDecision] = None,
        seed: Optional[int] = None,
    ) -> ForgeResult:
        t0 = time.perf_counter()

        def _emit(ev: dict[str, Any]) -> None:
            if on_event is None:
                return
            try:
                on_event(ev)
            except Exception:
                pass

        if force_mode is not None:
            decision = RouteDecision(
                mode=force_mode,
                proposed_mode=force_mode,
                confidence=1.0,
                margin=None,
                deterministic=True,
                escalated=force_mode in ("code", "reason", "think", "lean"),
                gate_reason="forced_mode",
            )
        elif precomputed_route is not None:
            decision = precomputed_route
        else:
            decision = await route_task(
                self.client,
                prompt,
                has_external_tests=bool(external_test_code),
                policy=policy,
                gate_min_confidence=self.config.gate_min_confidence,
                gate_min_margin=self.config.gate_min_margin,
                strict_gates=self.config.strict_gates,
                require_secondary_confirm=self.config.require_secondary_confirm,
            )

        mode: TaskMode = decision.mode
        stream_count = (
            policy.think_streams
            if mode == "think"
            else (policy.code_streams if mode == "code" else (policy.reason_streams if mode == "reason" else 1))
        )
        _emit(
            {
                "engine": mode,
                "event": "start",
                "mode": mode,
                "streams": stream_count,
                "route_decision": {
                    "mode": decision.mode,
                    "proposed_mode": decision.proposed_mode,
                    "confidence": decision.confidence,
                    "margin": decision.margin,
                    "deterministic": decision.deterministic,
                    "escalated": decision.escalated,
                    "gate_reason": decision.gate_reason,
                    "budget_profile": decision.budget_profile,
                },
                "hardware_policy": policy.profile,
                "hardware_summary": policy.summary,
            }
        )

        if mode == "fast":
            res = await self.client.complete(
                CallSpec(
                    messages=[{"role": "user", "content": prompt}],
                    tag="fast_pass",
                    max_tokens=2048,
                    temperature=0.3,
                    seed=seed,
                    enable_thinking=False,
                    loop_guard=True,
                )
            )
            wall_s = time.perf_counter() - t0
            stats, cancelled, complete, partial = self._usage_fields()
            _emit(
                {
                    "engine": "fast",
                    "event": "done",
                    "elapsed_s": wall_s,
                    "summary": "fast pass complete",
                    "verified": False,
                    "cancelled_calls": cancelled,
                    "usage_complete": complete,
                }
            )
            return ForgeResult(
                mode="fast",
                answer=res.content,
                wall_s=wall_s,
                token_stats=stats,
                verified=False,
                route_decision=decision,
                hardware_policy=policy,
                cancelled_calls=cancelled,
                usage_complete=complete,
                partial_completion_tokens=partial,
            )

        if mode == "direct":
            return await self._run_direct_pass(
                prompt,
                decision=decision,
                policy=policy,
                t0=t0,
                emit=_emit,
                seed=seed,
            )

        try:
            out = await self._run_escalated_mode(
                mode=mode,
                prompt=prompt,
                decision=decision,
                policy=policy,
                t0=t0,
                external_test_code=external_test_code,
                learn=learn,
                on_event=on_event,
                emit=_emit,
                seed=seed,
            )
        except Exception as exc:
            if force_mode is None and self.config.fallback_to_direct_on_error:
                return await self._fallback_to_direct(
                    prompt,
                    from_mode=mode,
                    reason=f"error:{type(exc).__name__}",
                    decision=decision,
                    policy=policy,
                    t0=t0,
                    emit=_emit,
                    seed=seed,
                )
            raise

        empty_ans = not (out.code or "").strip() if mode == "code" else not (out.answer or "").strip()
        if empty_ans and force_mode is None and self.config.fallback_to_direct_on_error:
            return await self._fallback_to_direct(
                prompt,
                from_mode=mode,
                reason="empty",
                decision=decision,
                policy=policy,
                t0=t0,
                emit=_emit,
                seed=seed,
            )
        return out

    async def solve_repo_file(
        self,
        repo_dir: str | Path,
        target_rel_path: str,
        task_prompt: str,
        verify_cmd: str,
        *,
        timeout_s: float = 60.0,
    ) -> dict[str, Any]:
        """Parallel role-seeded patching in isolated ephemeral git worktrees with hard reset."""
        import contextlib

        scope_cm = (
            self.client.usage_scope()
            if callable(getattr(self.client, "usage_scope", None))
            else contextlib.nullcontext()
        )
        with scope_cm:
            if not callable(getattr(self.client, "usage_scope", None)):
                self.client.reset_stats()
            return await self._solve_repo_file_scoped(
                repo_dir, target_rel_path, task_prompt, verify_cmd, timeout_s=timeout_s
            )

    async def _solve_repo_file_scoped(
        self,
        repo_dir: str | Path,
        target_rel_path: str,
        task_prompt: str,
        verify_cmd: str,
        *,
        timeout_s: float = 60.0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        await self.client.probe()

        repo = Path(repo_dir).resolve()
        orig_content = (repo / target_rel_path).read_text(encoding="utf-8")

        shared_sys = (
            "You are a principal engineer patching a real repository file. "
            "Output ONLY the complete updated file inside a fenced code block. "
            "Never truncate functions or leave placeholders."
        )
        base_user = (
            f"TASK:\n{task_prompt}\n\n"
            f"TARGET FILE: `{target_rel_path}`\n"
            f"VERIFY COMMAND: `{verify_cmd}`\n\n"
            f"CURRENT FILE CONTENT:\n```python\n{orig_content}\n```"
        )

        roles = [
            ("minimal_patch", self.skills.card("race_minimal"), 0.20, 101),
            ("root_cause", self.skills.card("race_first_principles"), 0.55, 202),
            ("skeptic_patch", self.skills.card("race_skeptic"), 0.45, 303),
            ("alt_patch", self.skills.card("race_alt"), 0.65, 404),
        ][: self.config.num_streams]

        specs = [
            CallSpec(
                messages=[
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": f"{base_user}\n\nROLE ({name}):\n{card}"},
                ],
                tag=f"repo_w1_{name}",
                max_tokens=4096,
                temperature=temp,
                seed=seed,
                enable_thinking=True,
                thinking_budget=1500,
                loop_guard=True,
            )
            for name, card, temp, seed in roles
        ]
        results = await self.client.batch(specs)

        graveyard: list[str] = []
        passing: list[tuple[str, str, float]] = []
        for (name, _, _, _), res in zip(roles, results):
            code = extract_python_code(res.content)
            if not code:
                graveyard.append(f"[{name}] No code block produced")
                continue
            exec_res = run_in_ephemeral_worktree(repo, {target_rel_path: code}, verify_cmd, timeout_s=timeout_s)
            if exec_res.ok:
                passing.append((name, code, exec_res.elapsed_s))
            else:
                graveyard.append(f"[{name}] verify failed: {exec_res.short_error(350)}")

        # Wave 2 hard reset if none passed
        if not passing:
            w2_user = (
                f"{base_user}\n\n"
                f"GRAVEYARD OF WAVE-1 FAILURES:\n" + "\n".join(graveyard)
                + "\n\nFix the exact root cause shown above. Output the complete updated file."
            )
            w2_specs = [
                CallSpec(
                    messages=[
                        {"role": "system", "content": shared_sys},
                        {"role": "user", "content": f"{w2_user}\n\nROLE ({name}):\n{card}"},
                    ],
                    tag=f"repo_w2_{name}",
                    max_tokens=4500,
                    temperature=temp,
                    seed=seed + 1000,
                    enable_thinking=True,
                    thinking_budget=1800,
                    loop_guard=True,
                )
                for name, card, temp, seed in roles
            ]
            w2_res = await self.client.batch(w2_specs)
            for (name, _, _, _), res in zip(roles, w2_res):
                code = extract_python_code(res.content)
                if not code:
                    continue
                exec_res = run_in_ephemeral_worktree(repo, {target_rel_path: code}, verify_cmd, timeout_s=timeout_s)
                if exec_res.ok:
                    passing.append((f"w2_{name}", code, exec_res.elapsed_s))
                else:
                    graveyard.append(f"[w2_{name}] verify failed: {exec_res.short_error(350)}")

        return {
            "ok": bool(passing),
            "winner": passing[0][0] if passing else None,
            "code": passing[0][1] if passing else None,
            "passing_count": len(passing),
            "graveyard": graveyard,
            "wall_s": time.perf_counter() - t0,
            "token_stats": self.client.stats_dict(),
        }
