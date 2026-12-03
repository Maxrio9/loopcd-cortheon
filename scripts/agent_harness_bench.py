#!/usr/bin/env python3
"""Adapter & Agentic Harness Shootout on Spark1 ModelOpt + LoopCD + Patch 0050 + DFlash2."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import re
import shutil
import statistics as st
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional

from agent_tasks import AgentTask, build_agent_tasks, grade_task_workspace, materialize_task
from spark_runner import (
    ROOT,
    SparkServer,
    SparkServerConfig,
    chat_request,
    detect_host_paths,
    gpu_lock,
    update_status,
)

import os
EVAL_DIR = Path(os.environ.get("LOOPCD_EVAL_DIR") or (ROOT / "eval_harness"))
EVAL_DATA = EVAL_DIR / "data"
R2_DATA = Path(os.environ.get("LOOPCD_R2_DATA") or (ROOT / "r2_harness" / "eval" / "data"))
R2_GRADE_PATH = Path(os.environ.get("LOOPCD_R2_GRADE") or (ROOT / "r2_harness" / "eval" / "grade.py"))
if str(ROOT / "cortheon-hc") not in sys.path:
    sys.path.insert(0, str(ROOT / "cortheon-hc"))
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from flash_forge.stray_rescue import rescue_stray_tool_calls  # noqa: E402


def _load_eval_grade():
    spec = importlib.util.spec_from_file_location("spark_eval_grade", EVAL_DIR / "grade.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_r2_grade():
    spec = importlib.util.spec_from_file_location("spark_r2_grade", R2_GRADE_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids = set()
    for ln in path.read_text().splitlines():
        if ln.strip():
            try:
                ids.add(str(json.loads(ln)["id"]))
            except Exception:
                pass
    return ids


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        print(json.dumps(row, ensure_ascii=False), file=fh)


# ------------------------------------------------------------------
# Agentic Harnesses: pi_schema, hermes_schema, notools_repl
# ------------------------------------------------------------------

PI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file inside the workspace (with line numbers).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write full content to a workspace file, creating parents if needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Replace exact unique oldText with newText in a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "oldText": {"type": "string"},
                    "newText": {"type": "string"},
                },
                "required": ["path", "oldText", "newText"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command in the workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]

HERMES_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List relative file paths under a workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {"directory": {"type": "string"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read text contents of a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "patch_file",
            "description": "Apply a search-and-replace patch or write content in a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "search": {"type": "string"},
                    "replace": {"type": "string"},
                },
                "required": ["path", "search", "replace"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_terminal",
            "description": "Execute a bash command inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
                "required": ["cmd"],
            },
        },
    },
]


def _safe_ws_path(ws: Path, rel: str) -> Path:
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError("empty_path")
    p = (ws / rel).resolve()
    if not p.is_relative_to(ws.resolve()):
        raise ValueError("path_escape")
    return p


def _exec_shell(ws: Path, command: str, timeout_s: float = 15.0) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            ["bash", "-lc", command],
            cwd=str(ws),
            text=True,
            capture_output=True,
            timeout=timeout_s,
            env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": str(ws), "PYTHONDONTWRITEBYTECODE": "1"},
        )
        out = ((proc.stdout or "") + ("\nSTDERR:\n" + proc.stderr if proc.stderr else "")).strip()
        return proc.returncode, out[:6000]
    except subprocess.TimeoutExpired:
        return 124, "TIMEOUT"


def _run_tool_pi(ws: Path, name: str, args: dict[str, Any]) -> tuple[bool, bool, str, str]:
    """Returns (schema_or_edit_failed, bash_nonzero, failure_reason, output)."""
    if name == "read":
        if "path" not in args or not isinstance(args["path"], str):
            return True, False, "missing_path", "ERROR: 'path' string required"
        try:
            p = _safe_ws_path(ws, args["path"])
        except ValueError as e:
            return True, False, str(e), f"ERROR: {e}"
        if not p.is_file():
            return True, False, "file_not_found", f"ERROR: file not found: {args['path']}"
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        off = max(0, int(args.get("offset") or 1) - 1) if isinstance(args.get("offset"), (int, type(None))) else 0
        lim = int(args.get("limit") or 400) if isinstance(args.get("limit"), (int, type(None))) else 400
        sliced = [f"{i + 1}: {ln}" for i, ln in enumerate(lines[off : off + lim], start=off)]
        return False, False, "", "\n".join(sliced)[:6000]

    if name == "write":
        if not isinstance(args.get("path"), str) or not isinstance(args.get("content"), str):
            return True, False, "bad_write_args", "ERROR: 'path' and 'content' strings required"
        try:
            p = _safe_ws_path(ws, args["path"])
        except ValueError as e:
            return True, False, str(e), f"ERROR: {e}"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(args["content"], encoding="utf-8")
        return False, False, "", f"Wrote {len(args['content'])} bytes to {args['path']}"

    if name == "edit":
        old = args.get("oldText", args.get("old_text"))
        new = args.get("newText", args.get("new_text"))
        if not isinstance(args.get("path"), str) or not isinstance(old, str) or not isinstance(new, str):
            return True, False, "bad_edit_args", "ERROR: 'path', 'oldText', 'newText' strings required"
        try:
            p = _safe_ws_path(ws, args["path"])
        except ValueError as e:
            return True, False, str(e), f"ERROR: {e}"
        if not p.is_file():
            return True, False, "file_not_found", f"ERROR: file not found: {args['path']}"
        txt = p.read_text(encoding="utf-8", errors="replace")
        cnt = txt.count(old)
        if cnt == 0:
            return True, False, "edit_no_match", f"ERROR: oldText not found verbatim in {args['path']}"
        if cnt > 1:
            return True, False, "edit_ambiguous", f"ERROR: oldText matched {cnt} times in {args['path']}; provide more context"
        p.write_text(txt.replace(old, new, 1), encoding="utf-8")
        return False, False, "", f"Edited {args['path']}"

    if name == "bash":
        cmd = args.get("command")
        if not isinstance(cmd, str) or not cmd.strip():
            return True, False, "bad_bash_args", "ERROR: non-empty 'command' string required"
        rc, out = _exec_shell(ws, cmd)
        return False, (rc != 0), ("bash_nonzero" if rc != 0 else ""), f"exit={rc}\n{out}"

    return True, False, f"unknown_tool:{name}", f"ERROR: unknown tool {name}"


def _run_tool_hermes(ws: Path, name: str, args: dict[str, Any]) -> tuple[bool, bool, str, str]:
    if name == "list_files":
        d = args.get("directory", ".")
        if not isinstance(d, str):
            return True, False, "bad_dir_arg", "ERROR: 'directory' must be string"
        try:
            root = _safe_ws_path(ws, d)
        except ValueError as e:
            return True, False, str(e), f"ERROR: {e}"
        if not root.exists():
            return True, False, "dir_not_found", f"ERROR: not found: {d}"
        files = sorted(str(p.relative_to(ws)) for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        return False, False, "", "\n".join(files)[:6000]

    if name == "read_file":
        if not isinstance(args.get("path"), str):
            return True, False, "missing_path", "ERROR: 'path' string required"
        try:
            p = _safe_ws_path(ws, args["path"])
        except ValueError as e:
            return True, False, str(e), f"ERROR: {e}"
        if not p.is_file():
            return True, False, "file_not_found", f"ERROR: file not found: {args['path']}"
        return False, False, "", p.read_text(encoding="utf-8", errors="replace")[:6000]

    if name == "patch_file":
        path = args.get("path")
        search = args.get("search")
        replace = args.get("replace")
        if not isinstance(path, str) or not isinstance(search, str) or not isinstance(replace, str):
            return True, False, "bad_patch_args", "ERROR: 'path', 'search', 'replace' strings required"
        try:
            p = _safe_ws_path(ws, path)
        except ValueError as e:
            return True, False, str(e), f"ERROR: {e}"
        if not p.is_file():
            return True, False, "file_not_found", f"ERROR: file not found: {path}"
        txt = p.read_text(encoding="utf-8", errors="replace")
        if search == "":
            p.write_text(replace, encoding="utf-8")
            return False, False, "", f"Replaced full contents of {path}"
        cnt = txt.count(search)
        if cnt == 0:
            return True, False, "patch_no_match", f"ERROR: search snippet not found in {path}"
        if cnt > 1:
            return True, False, "patch_ambiguous", f"ERROR: search snippet matched {cnt} times in {path}"
        p.write_text(txt.replace(search, replace, 1), encoding="utf-8")
        return False, False, "", f"Patched {path}"

    if name == "run_terminal":
        cmd = args.get("cmd")
        if not isinstance(cmd, str) or not cmd.strip():
            return True, False, "bad_cmd_args", "ERROR: non-empty 'cmd' string required"
        rc, out = _exec_shell(ws, cmd)
        return False, (rc != 0), ("terminal_nonzero" if rc != 0 else ""), f"exit={rc}\n{out}"

    return True, False, f"unknown_tool:{name}", f"ERROR: unknown tool {name}"


_FENCE_LANG_RE = re.compile(r"```(bash|sh|python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def run_one_agent_task(
    base_url: str,
    task: AgentTask,
    harness: str,
    seed: int = 42,
    max_turns: int = 18,
    max_wall_s: float = 180.0,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"ag_{harness}_{task.task_id}_") as tmp:
        ws = Path(tmp)
        materialize_task(task, ws)

        if harness == "pi_schema":
            tools = PI_TOOLS
            sys_prompt = (
                "You are a concise coding agent using pi tools (`read`, `write`, `edit`, `bash`). "
                "Inspect files, fix all bugs cleanly, re-run tests via `bash`, and summarize briefly with TASK_COMPLETE once tests pass."
            )
            exec_fn = _run_tool_pi
        elif harness == "hermes_schema":
            tools = HERMES_TOOLS
            sys_prompt = (
                "You are an autonomous software engineer using Hermes tools (`list_files`, `read_file`, `patch_file`, `run_terminal`). "
                "Diagnose the failing code, patch it minimally and accurately, verify tests pass, and reply with TASK_COMPLETE."
            )
            exec_fn = _run_tool_hermes
        elif harness == "notools_repl":
            tools = None
            sys_prompt = (
                "You are an autonomous software engineer working inside a local workspace with NO declared tool functions. "
                "To inspect files, edit files, or run commands, emit a SINGLE fenced ```bash or ```python code block per turn. "
                "When all tests in `python3 -m unittest test_visible.py` pass and the fix is complete, reply with plain text "
                "containing TASK_COMPLETE and NO code block."
            )
            exec_fn = None
        else:
            raise ValueError(harness)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": task.goal},
        ]

        t_start = time.perf_counter()
        turns = 0
        tool_calls_total = 0
        failed_tool_calls = 0
        bash_nonzero_calls = 0
        failed_reasons: list[str] = []
        leaked_tool_turns = 0
        server_stray_rescued = 0
        client_stray_rescued = 0
        zero_code_turns = 0
        loop_triggers = 0
        prompt_toks = 0
        comp_toks = 0
        reas_toks = 0
        drafted = 0
        accepted = 0
        decode_rates: list[float] = []
        recent_actions: list[str] = []
        timed_out = False
        nudged_empty = False

        for turn_idx in range(1, max_turns + 1):
            if time.perf_counter() - t_start > max_wall_s:
                timed_out = True
                break
            turns = turn_idx
            payload: dict[str, Any] = {
                "model": "inkling-2-mini",
                "messages": messages,
                "max_tokens": 4096,
                "temperature": 0.4,
                "top_p": 0.95,
                "top_k": 20,
                "seed": seed + turn_idx,
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
            }
            if tools is not None:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"

            try:
                resp = chat_request(base_url, payload, timeout_s=max(30.0, max_wall_s - (time.perf_counter() - t_start)), stream=False)
            except Exception as exc:
                failed_reasons.append(f"http_error:{type(exc).__name__}")
                break

            prompt_toks += resp["prompt_tokens"]
            comp_toks += resp["completion_tokens"]
            reas_toks += resp["reasoning_tokens"]
            drafted += resp["drafted"]
            accepted += resp["accepted"]
            if resp["decode_tok_s"] is not None:
                decode_rates.append(float(resp["decode_tok_s"]))

            tf = resp["tensorfold"]
            server_stray_rescued += int(tf.get("rescued_stray_tool_calls") or 0)
            content = resp["content"] or ""
            tcalls = resp["tool_calls"] or []

            if tools is not None:
                asst_msg: dict[str, Any] = {"role": "assistant", "content": content}
                if tcalls:
                    asst_msg["tool_calls"] = tcalls
                messages.append(asst_msg)

                if not tcalls:
                    if re.search(r"<tool_call>|<\|content_invoke_tool", content):
                        leaked_tool_turns += 1
                    if "TASK_COMPLETE" in content or (turn_idx > 1 and not nudged_empty):
                        if "TASK_COMPLETE" in content:
                            break
                        nudged_empty = True
                        messages.append({"role": "user", "content": "If you are finished, confirm tests pass and write TASK_COMPLETE; otherwise invoke a tool."})
                        continue
                    elif not nudged_empty:
                        nudged_empty = True
                        messages.append({"role": "user", "content": "Please use your tools to inspect and fix the code now."})
                        continue
                    else:
                        break

                repeated_turn = False
                for idx, tc in enumerate(tcalls):
                    tool_calls_total += 1
                    tc_id = tc.get("id") or f"call_{turn_idx}_{idx}"
                    fn = tc.get("function") or {}
                    fn_name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments")
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                        if not isinstance(parsed_args, dict):
                            raise ValueError("args_not_dict")
                    except Exception:
                        failed_tool_calls += 1
                        failed_reasons.append("bad_json_args")
                        messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name or "unknown", "content": "ERROR: invalid JSON object arguments"})
                        continue

                    sig = f"{fn_name}:{json.dumps(parsed_args, sort_keys=True)}"
                    if recent_actions and recent_actions[-1] == sig:
                        loop_triggers += 1
                        repeated_turn = True
                    recent_actions.append(sig)

                    schema_fail, bash_nz, reason, tool_out = exec_fn(ws, fn_name, parsed_args)
                    if schema_fail:
                        failed_tool_calls += 1
                        failed_reasons.append(reason)
                    if bash_nz:
                        bash_nonzero_calls += 1
                    messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": tool_out})
                if loop_triggers >= 3 and repeated_turn:
                    break
            else:
                messages.append({"role": "assistant", "content": content})
                blocks = _FENCE_LANG_RE.findall(content)
                if not blocks:
                    rescued = rescue_stray_tool_calls(content)
                    if rescued.rescued_count > 0:
                        client_stray_rescued += rescued.rescued_count
                        blocks = _FENCE_LANG_RE.findall(rescued.text)
                if not blocks:
                    if "TASK_COMPLETE" in content and turn_idx > 1:
                        break
                    zero_code_turns += 1
                    if not nudged_empty:
                        nudged_empty = True
                        messages.append({"role": "user", "content": "No runnable ```bash or ```python block found. Emit one executable fenced block to inspect/fix/test, or say TASK_COMPLETE when done."})
                        continue
                    break

                lang, code_body = blocks[-1]
                lang = lang.lower()
                code_body = code_body.strip()
                sig = f"{lang}:{code_body}"
                if recent_actions and recent_actions[-1] == sig:
                    loop_triggers += 1
                    if loop_triggers >= 3:
                        break
                recent_actions.append(sig)
                tool_calls_total += 1

                if lang in ("bash", "sh"):
                    rc, out = _exec_shell(ws, code_body)
                else:
                    py_tmp = ws / "_repl_step.py"
                    py_tmp.write_text(code_body, encoding="utf-8")
                    try:
                        p = subprocess.run(["python3", str(py_tmp)], cwd=str(ws), text=True, capture_output=True, timeout=15.0)
                        rc = p.returncode
                        out = ((p.stdout or "") + ("\nSTDERR:\n" + p.stderr if p.stderr else "")).strip()[:6000]
                    except subprocess.TimeoutExpired:
                        rc, out = 124, "TIMEOUT"
                    finally:
                        py_tmp.unlink(missing_ok=True)
                if rc != 0:
                    bash_nonzero_calls += 1
                messages.append({"role": "user", "content": f"Execution output (exit={rc}):\n{out or '(no output)'}"})

        wall_s = time.perf_counter() - t_start
        passed, grade_msg = grade_task_workspace(task, ws)
        return {
            "id": f"{harness}:{task.task_id}",
            "task_id": task.task_id,
            "harness": harness,
            "passed": passed,
            "grade_msg": grade_msg,
            "turns": turns,
            "tool_calls_total": tool_calls_total,
            "failed_tool_calls": failed_tool_calls,
            "failed_reasons": failed_reasons,
            "bash_nonzero_calls": bash_nonzero_calls,
            "leaked_tool_turns": leaked_tool_turns,
            "server_stray_rescued": server_stray_rescued,
            "client_stray_rescued": client_stray_rescued,
            "zero_code_turns": zero_code_turns,
            "loop_triggers": loop_triggers,
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "reasoning_tokens": reas_toks,
            "wall_s": round(wall_s, 3),
            "decode_tok_s": round(st.mean(decode_rates), 2) if decode_rates else None,
            "dflash2_drafted": drafted,
            "dflash2_accepted": accepted,
            "timed_out": timed_out,
        }


# ------------------------------------------------------------------
# General & Structured Tool Regression Battery
# ------------------------------------------------------------------

def build_prompt_general(suite: str, row: dict[str, Any]) -> list[dict[str, Any]]:
    if suite == "macaq_tools":
        return row["messages"]
    if suite == "macaq_extract":
        text = (
            "Extract the information from the document below into a single JSON object "
            "with exactly these keys and value shapes:\n"
            + json.dumps(row["schema"], indent=1)
            + "\n\nOutput ONLY the JSON object, no commentary.\n\nDocument:\n"
            + row["text"]
        )
        return [{"role": "user", "content": text}]
    if suite == "ifbench":
        return [{"role": "user", "content": row["prompt"]}]
    if suite in ("aime26", "hmmt_feb26"):
        return [{"role": "user", "content": row["problem"] + "\n\nSolve the problem and put the final answer in \\boxed{}."}]
    if suite == "supergpqa":
        opts = "\n".join(chr(65 + i) + ". " + str(v) for i, v in enumerate(row["options"]))
        return [{"role": "user", "content": row["question"] + "\n\n" + opts + "\n\nAnswer with the letter of the correct option in \\boxed{}."}]
    if suite == "humanevalplus":
        text = (
            "Please provide a self-contained Python script that solves the following problem "
            "in a markdown code block:\n```python\n" + row["prompt"].strip() + "\n```"
        )
        return [{"role": "user", "content": text}]
    raise ValueError(suite)


def run_general_suite_over_server(
    base_url: str,
    arm_name: str,
    out_dir: Path,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    eval_grade = _load_eval_grade()
    r2_grade = _load_r2_grade()
    tools_schema = json.loads((EVAL_DATA / "tools_schema.json").read_text())

    specs = [
        ("macaq_tools", EVAL_DATA / "macaq_tools.jsonl", None),
        ("macaq_extract", EVAL_DATA / "macaq_extract.jsonl", None),
        ("ifbench", EVAL_DATA / "ifbench.jsonl", 60),
        ("aime26", R2_DATA / "aime26.jsonl", 30),
        ("hmmt_feb26", R2_DATA / "hmmt_feb26.jsonl", 30),
        ("supergpqa", EVAL_DATA / "supergpqa.jsonl", 60),
        ("humanevalplus", EVAL_DATA / "humanevalplus.jsonl", 60),
    ]
    summary: dict[str, Any] = {}
    for suite, data_path, limit in specs:
        rows = load_jsonl(data_path)
        if smoke:
            rows = rows[:2]
        elif limit is not None:
            # Deterministic stratified slice across dataset
            if len(rows) > limit and suite in ("ifbench", "supergpqa", "humanevalplus"):
                step = len(rows) // limit
                rows = rows[::step][:limit]
            else:
                rows = rows[:limit]

        out_path = out_dir / f"{arm_name}__{suite}.jsonl"
        done = load_done_ids(out_path)
        for idx, case in enumerate(rows):
            cid = str(case["id"])
            if cid in done:
                continue
            msgs = build_prompt_general(suite, case)
            payload: dict[str, Any] = {
                "model": "inkling-2-mini",
                "messages": msgs,
                "max_tokens": 16384 if suite in ("aime26", "hmmt_feb26") else 8192,
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "seed": 100 + idx,
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
            }
            if suite == "macaq_tools":
                payload["tools"] = tools_schema
                payload["tool_choice"] = "auto"

            t0 = time.perf_counter()
            err = None
            resp = {}
            try:
                resp = chat_request(base_url, payload, timeout_s=360.0, stream=False)
                grade_in = {"id": cid, "text": resp["content"], "tool_calls": resp["tool_calls"]}
            except Exception as exc:
                err = repr(exc)
                grade_in = {"id": cid, "text": "", "tool_calls": [], "error": err}

            if suite in ("aime26", "hmmt_feb26"):
                g = r2_grade.grade(suite, case, {"id": cid, "text": grade_in["text"]})
            else:
                try:
                    g = eval_grade.grade(suite, case, grade_in)
                except Exception as gexc:
                    g = {"correct": False, "grading_error": repr(gexc)}
            if err:
                g["correct"] = False

            rec = {
                "id": cid,
                "suite": suite,
                "arm": arm_name,
                "passed": bool(g.get("correct")),
                "grade": g,
                "error": err,
                "finish_reason": resp.get("finish_reason"),
                "prompt_tokens": resp.get("prompt_tokens", 0),
                "completion_tokens": resp.get("completion_tokens", 0),
                "reasoning_tokens": resp.get("reasoning_tokens", 0),
                "wall_s": round(resp.get("wall_s", time.perf_counter() - t0), 3),
                "decode_tok_s": resp.get("decode_tok_s"),
                "dflash2_drafted": resp.get("drafted", 0),
                "dflash2_accepted": resp.get("accepted", 0),
                "n_calls": len(resp.get("tool_calls") or []),
                "malformed_calls": g.get("malformed", []) if suite == "macaq_tools" else [],
            }
            append_jsonl(out_path, rec)

        all_recs = load_jsonl(out_path)
        summary[suite] = {
            "passed": sum(1 for r in all_recs if r["passed"]),
            "total": len(all_recs),
            "mean_tokens": round(st.mean(r["completion_tokens"] for r in all_recs), 1) if all_recs else 0.0,
            "med_wall_s": round(st.median(r["wall_s"] for r in all_recs), 2) if all_recs else 0.0,
        }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18892)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--arms", default="", help="comma-separated arm subset")
    args = ap.parse_args()

    paths = detect_host_paths()
    drafter = paths["drafter"]
    out_dir = ROOT / "runs" / "adapters"
    out_dir.mkdir(parents=True, exist_ok=True)

    arms = [
        ("base_noloop", paths["modelopt_base"], 0.0),
        ("base_l05", paths["modelopt_base"], 0.5),
        ("exl3_noloop", paths["exl3_40"], 0.0),
        ("exl3_l05", paths["exl3_40"], 0.5),
    ]
    if args.arms:
        want = {x.strip() for x in args.arms.split(",") if x.strip()}
        arms = [a for a in arms if a[0] in want]
    elif args.smoke:
        arms = [a for a in arms if a[0] in ("base_noloop", "base_l05")]

    tasks = build_agent_tasks()[: (1 if args.smoke else 12)]
    harnesses = ["pi_schema", "hermes_schema", "notools_repl"]

    with gpu_lock():
        for arm_name, model_dir, loopcd in arms:
            if not model_dir.exists():
                raise FileNotFoundError(f"Missing checkpoint {model_dir}")
            update_status("spark1_adapters", {"status": "running", "arm": arm_name, "smoke": args.smoke})
            with SparkServer(
                SparkServerConfig(
                    model_dir=model_dir,
                    port=args.port,
                    context=32768,
                    parallel=8,
                    drafter=drafter,
                    loopcd_logits=loopcd,
                    log_name=f"adapters-{arm_name}.server.log",
                )
            ) as srv:
                # 1. Agent harnesses
                ag_path = out_dir / f"{arm_name}__agent_harnesses.jsonl"
                done_ag = load_done_ids(ag_path)
                for h in harnesses:
                    for task in tasks:
                        rid = f"{h}:{task.task_id}"
                        if rid in done_ag:
                            continue
                        rec = run_one_agent_task(srv.base_url, task, h, seed=42, max_turns=(8 if args.smoke else 18))
                        rec["arm"] = arm_name
                        append_jsonl(ag_path, rec)
                        print(
                            f"[{arm_name}] {rid}: passed={rec['passed']} turns={rec['turns']} "
                            f"calls={rec['tool_calls_total']} fail={rec['failed_tool_calls']} "
                            f"stray_srv={rec['server_stray_rescued']} toks={rec['completion_tokens']} wall={rec['wall_s']}s",
                            flush=True,
                        )

                # 2. Structured tools & General non-coding battery
                gen_sum = run_general_suite_over_server(srv.base_url, arm_name, out_dir, smoke=args.smoke)
                update_status("spark1_adapters", {"status": "arm_done", "arm": arm_name, "general": gen_sum})

        update_status("spark1_adapters", {"status": "done", "smoke": args.smoke})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
