#!/usr/bin/env python3
"""Self-contained desktop RTX PRO 4500 runner, 4 GiB MemAvailable watchdog, GPU lock, and streaming metrics."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

ROOT = Path(os.environ.get("LOOPCD_ROOT") or Path(__file__).resolve().parent.parent)
BIN_DEFAULT = Path(os.environ.get("LOOPCD_TF_BIN") or (ROOT / "bin" / "tensorfold-native"))
BIN_MODELOPT = Path(os.environ.get("LOOPCD_TF_MODELOPT_BIN") or BIN_DEFAULT)
LIB_DIR_DEFAULT = Path(os.environ.get("LOOPCD_TF_LIB_DIR") or (ROOT / "lib"))
LOCK_PATH = Path(os.environ.get("LOOPCD_GPU_LOCK") or "/tmp/loopcd-cortheon-gpu.lock")
MIN_MEM_AVAILABLE_GIB = float(os.environ.get("LOOPCD_MIN_MEM_GIB") or "4.0")


def detect_host_paths() -> dict[str, Path]:
    def _cands(env_var: str, rel: str) -> list[Path]:
        val = os.environ.get(env_var)
        return ([Path(val)] if val else []) + [ROOT / "models" / rel]

    candidates = {
        "modelopt_base": _cands("LOOPCD_MODELOPT_DIR", "inkling-2-mini-modelopt"),
        "exl3_40": _cands("LOOPCD_MODEL_DIR", "inkling-2-mini-exl3-4.0bpw"),
        "exl3_475": _cands("LOOPCD_EXL3_475_DIR", "inkling-2-mini-exl3-4.75bpw"),
        "drafter": _cands("LOOPCD_DRAFTER_DIR", "dflash2-fp8"),
    }
    resolved: dict[str, Path] = {}
    for k, paths in candidates.items():
        for p in paths:
            if p.exists():
                resolved[k] = p
                break
        if k not in resolved:
            resolved[k] = paths[0]
    return resolved


def mem_available_gib() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    except Exception as exc:
        raise MemoryWatchdogAbort(f"Cannot read MemAvailable: {exc}") from exc
    raise MemoryWatchdogAbort("MemAvailable missing from /proc/meminfo")


class MemoryWatchdogAbort(RuntimeError):
    """Raised when host MemAvailable drops below the safety threshold."""


class MemoryWatchdog:
    """1-second MemAvailable monitor that terminates the managed server group on low RAM."""

    def __init__(self, threshold_gib: float = MIN_MEM_AVAILABLE_GIB) -> None:
        self.threshold_gib = threshold_gib
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._stop_evt = threading.Event()
        self._abort_reason: Optional[str] = None
        self._thread: Optional[threading.Thread] = None

    def set_proc(self, proc: Optional[subprocess.Popen[str]]) -> None:
        with self._lock:
            self._proc = proc

    def check_ok(self) -> None:
        if self._abort_reason:
            raise MemoryWatchdogAbort(self._abort_reason)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="desktop-mem-watchdog")
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def _run(self) -> None:
        while not self._stop_evt.wait(1.0):
            try:
                avail = mem_available_gib()
                reason = f"MemAvailable={avail:.2f} GiB < {self.threshold_gib:.1f} GiB" if avail < self.threshold_gib else None
            except Exception as exc:
                reason = f"memory reading failed: {exc}"
            if reason:
                msg = f"{time.strftime('%Y-%m-%d %H:%M:%S')} WATCHDOG ABORT: {reason}"
                self._abort_reason = msg
                logf = ROOT / "logs" / "watchdog.log"
                logf.parent.mkdir(parents=True, exist_ok=True)
                with logf.open("a") as fh:
                    print(msg, file=fh, flush=True)
                with self._lock:
                    proc = self._proc
                if proc is not None and proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except OSError:
                        pass
                    time.sleep(10.0)
                    if proc.poll() is None:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except OSError:
                            pass
                break


@contextlib.contextmanager
def gpu_lock(timeout_s: float = 3600.0) -> Iterator[None]:
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fh = LOCK_PATH.open("w")
    t0 = time.monotonic()
    while True:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fh.write(f"pid={os.getpid()} host={socket.gethostname()} ts={time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            fh.flush()
            break
        except BlockingIOError:
            if time.monotonic() - t0 > timeout_s:
                fh.close()
                raise TimeoutError(f"Timed out waiting for {LOCK_PATH}")
            time.sleep(1.0)
    try:
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


def wait_port_free(port: int, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return
        time.sleep(0.25)


@dataclass
class SparkServerConfig:
    model_dir: Path
    name: str = "inkling-2-mini"
    port: int = 19410
    context: int = 32768
    parallel: int = 8
    kv_cache: str = "fp8"
    drafter: Optional[Path] = None
    loopcd_logits: float = 0.5
    extra_env: dict[str, str] = field(default_factory=dict)
    log_name: str = "server.log"
    binary: Path = BIN_DEFAULT
    lib_dir: Path = LIB_DIR_DEFAULT


class SparkServer:
    """Managed TensorFold server on Desktop RTX PRO 4500 with PID file & 4 GiB MemAvailable watchdog."""

    def __init__(self, cfg: SparkServerConfig) -> None:
        self.cfg = cfg
        self.log_path = ROOT / "logs" / cfg.log_name
        self.pid_path = ROOT / "logs" / f"server-{cfg.port}.pid"
        self.proc: Optional[subprocess.Popen[str]] = None
        self.log_fh: Any = None
        self.watchdog = MemoryWatchdog()
        self.base_url = f"http://127.0.0.1:{cfg.port}/v1"

    def start(self) -> None:
        avail = mem_available_gib()
        if avail < 6.0:
            raise MemoryWatchdogAbort(f"Refusing server start: MemAvailable={avail:.2f} GiB < 6.0 GiB")
        wait_port_free(self.cfg.port)
        env = os.environ.copy()
        for bad_var in (
            "TF_INKLING2_DFLASH2_SHARED",
            "TF_INKLING2_STRAY_CALLS",
            "TF_INKLING2_IMPLICIT_CODE_TOOL",
            "TENSORFOLD_CUDA_MEMORY_LIMIT_GB",
        ):
            env.pop(bad_var, None)
        env["TENSORFOLD_MEMORY_RESERVE_GIB"] = "4"
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["TENSORFOLD_CUDA_KERNELS"] = "native"
        env["TF_INKLING2_DFLASH2_SHARED"] = "2"
        env["INKLING_THINK_CLOSE_NOTE"] = "\n\nThinking budget reached; I act now."
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{self.cfg.lib_dir}:{prev_ld}" if prev_ld else str(self.cfg.lib_dir)
        env.update(self.cfg.extra_env)

        binary_path = self.cfg.binary
        cmd = [
            str(binary_path),
            "serve",
            str(self.cfg.model_dir),
            "--name",
            self.cfg.name,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.cfg.port),
            "--context",
            str(self.cfg.context),
            "--parallel",
            str(self.cfg.parallel),
            "--kv-cache",
            self.cfg.kv_cache,
            "--prompt-cache-gib",
            "0",
            "--no-update-check",
        ]
        if self.cfg.drafter and self.cfg.drafter.exists():
            cmd += ["--drafter", str(self.cfg.drafter)]
        if self.cfg.loopcd_logits and self.cfg.loopcd_logits > 0.0:
            cmd += ["--loopcd-logits", str(self.cfg.loopcd_logits)]

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_fh = self.log_path.open("w")
        self.proc = subprocess.Popen(
            cmd,
            stdout=self.log_fh,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            start_new_session=True,
        )
        self.pid_path.write_text(f"{self.proc.pid}\n")
        self.watchdog.set_proc(self.proc)
        self.watchdog.start()

        deadline = time.monotonic() + 240.0
        while time.monotonic() < deadline:
            self.watchdog.check_ok()
            if self.proc.poll() is not None:
                self.log_fh.flush()
                tail = self.log_path.read_text(errors="replace")[-1200:]
                raise RuntimeError(f"SparkServer exited early ({self.proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.cfg.port}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        health = json.loads(resp.read().decode())
                        if health.get("status") == "ok" and not health.get("warming"):
                            return
            except Exception:
                pass
            time.sleep(0.5)
        raise RuntimeError(f"Timeout waiting for SparkServer health on port {self.cfg.port}")

    def stop(self) -> None:
        self.watchdog.stop()
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=10)
        if self.log_fh is not None:
            self.log_fh.close()
            self.log_fh = None
        if self.pid_path.exists():
            self.pid_path.unlink(missing_ok=True)
        wait_port_free(self.cfg.port, 25.0)

    def __enter__(self) -> "SparkServer":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()


def chat_request(
    base_url: str,
    payload: dict[str, Any],
    *,
    timeout_s: float = 300.0,
    stream: bool = False,
) -> dict[str, Any]:
    """Send OpenAI-compatible chat request with pure decode timing when streaming=True."""
    body = dict(payload)
    if stream:
        body["stream"] = True
        body.setdefault("stream_options", {"include_usage": True})
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer none"},
        method="POST",
    )
    t_req0 = time.perf_counter()
    if not stream:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        t_done = time.perf_counter()
        choice = (obj.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = obj.get("usage") or {}
        tf = obj.get("tensorfold") or {}
        spec = obj.get("speculative") or {}
        comp_toks = int(usage.get("completion_tokens") or 0)
        reas_toks = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        ttft = tf.get("time_to_first_token")
        srv_tps = tf.get("tokens_per_second")
        wall_s = t_done - t_req0
        return {
            "raw": obj,
            "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "tool_calls": msg.get("tool_calls") or [],
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": comp_toks,
            "reasoning_tokens": reas_toks,
            "wall_s": wall_s,
            "ttft_s": float(ttft) if ttft is not None else None,
            "decode_tok_s": float(srv_tps) if srv_tps is not None else None,
            "drafted": int(spec.get("drafted") or 0),
            "accepted": int(spec.get("accepted") or 0),
            "tensorfold": tf,
        }

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_acc: dict[int, dict[str, Any]] = {}
    finish_reason = ""
    usage: dict[str, Any] = {}
    tf_meta: dict[str, Any] = {}
    spec_meta: dict[str, Any] = {}
    t_first: Optional[float] = None
    t_last: Optional[float] = None

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            if isinstance(chunk.get("tensorfold"), dict):
                tf_meta = chunk["tensorfold"]
            if isinstance(chunk.get("speculative"), dict):
                spec_meta = chunk["speculative"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = str(c0["finish_reason"])
            delta = c0.get("delta") or {}
            has_tok = False
            if delta.get("content"):
                content_parts.append(str(delta["content"]))
                has_tok = True
            if delta.get("reasoning_content") or delta.get("reasoning"):
                reasoning_parts.append(str(delta.get("reasoning_content") or delta.get("reasoning")))
                has_tok = True
            if delta.get("tool_calls"):
                has_tok = True
                for tc in delta["tool_calls"]:
                    idx = int(tc.get("index") or 0)
                    cur = tool_acc.setdefault(idx, {"id": tc.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}})
                    if tc.get("id"):
                        cur["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        cur["function"]["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        cur["function"]["arguments"] += str(fn["arguments"])
            if has_tok:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                t_last = now

    t_done = time.perf_counter()
    comp_toks = int(usage.get("completion_tokens") or 0)
    reas_toks = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    stream_decode_tps: Optional[float] = None
    if comp_toks > 1 and t_first is not None and t_last is not None and t_last > t_first:
        stream_decode_tps = (comp_toks - 1) / (t_last - t_first)
    srv_tps = tf_meta.get("tokens_per_second")
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": [tool_acc[k] for k in sorted(tool_acc)],
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "reasoning_tokens": reas_toks,
        "wall_s": t_done - t_req0,
        "ttft_s": (t_first - t_req0) if t_first is not None else (t_done - t_req0),
        "decode_tok_s": stream_decode_tps if stream_decode_tps is not None else (float(srv_tps) if srv_tps is not None else None),
        "server_tok_s": float(srv_tps) if srv_tps is not None else None,
        "drafted": int(spec_meta.get("drafted") or 0),
        "accepted": int(spec_meta.get("accepted") or 0),
        "tensorfold": tf_meta,
    }


def append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                out.append(json.loads(ln))
            except Exception:
                pass
    return out


def load_done_ids(path: Path) -> set[str]:
    return {str(r["id"]) for r in load_jsonl(path) if "id" in r}


def update_status(section: str, data: dict[str, Any]) -> None:
    status_json = ROOT / "STATUS.json"
    status_md = ROOT / "STATUS.md"
    state: dict[str, Any] = {}
    if status_json.exists():
        try:
            state = json.loads(status_json.read_text())
        except Exception:
            state = {}
    state["host"] = socket.gethostname()
    state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    state["mem_available_gib"] = round(mem_available_gib(), 2)
    sections = state.setdefault("sections", {})
    sections[section] = {**data, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    tmp_j = status_json.with_suffix(".tmp")
    tmp_j.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n")
    tmp_j.replace(status_json)

    lines = [
        f"# Desktop Suite Status (`{state['host']}`)",
        "",
        f"- Updated: `{state['updated_at']}`",
        f"- MemAvailable: `{state['mem_available_gib']} GiB`",
        "",
    ]
    for name, info in sections.items():
        lines.append(f"## {name}")
        lines.append("```json")
        lines.append(json.dumps(info, indent=2, ensure_ascii=False))
        lines.append("```")
        lines.append("")
    tmp_m = status_md.with_suffix(".tmp")
    tmp_m.write_text("\n".join(lines))
    tmp_m.replace(status_md)
