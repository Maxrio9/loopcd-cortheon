"""Unit tests for defense-in-depth stray tool-call rescue in Cortheon."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from flash_forge.client import CallSpec, TensorFoldClient
from flash_forge.sandbox import extract_python_code
from flash_forge.stray_rescue import (
    bare_call,
    looks_python,
    rescue_stray_tool_calls,
)


def test_looks_python_and_bare_call():
    for s in ["print(1)", "apis.a.b(c=1)", "x = 1", "x[0] = 2", "import os", "total += 3", "for i in range(3):"]:
        assert looks_python(s), s
    for s in ["Hello there", "a == b", "ls -la /tmp", "cd /tmp && ls", "code", "Sure (yes)"]:
        assert not looks_python(s), s
    assert bare_call("apis.x.y(a='(', b=[1, 2])")
    for s in ["f(1) + g(2)", "print(f(1))", "x = f(1)", "f(1)\ng(2)", "f(')'"]:
        assert not bare_call(s), s


def test_rescue_raw_inkling_markers_shape1():
    raw = (
        "<|message_model|><|content_thinking|>Look at the APIs first.<|end_message|>"
        "<|message_model|><|content_text|>I'll start by exploring the APIs.<|end_message|>"
        "<|message_model|>apis.api_docs.show_api_descriptions(app_name='amazon')<|end_message|>"
    )
    res = rescue_stray_tool_calls(raw)
    assert res.rescued_count == 1
    assert res.text == (
        "I'll start by exploring the APIs.\n\n"
        "```python\nprint(apis.api_docs.show_api_descriptions(app_name='amazon'))\n```\n"
    )

    named_bash = (
        "<|message_model|><|content_text|>I'll check.<|end_message|>"
        '<|message_model|>bash<|content_invoke_tool_json|>{"name":"bash","args":{"command":"ls /tmp"}}<|end_message|>'
    )
    res_bash = rescue_stray_tool_calls(named_bash)
    assert res_bash.rescued_count == 1
    assert res_bash.text == "I'll check.\n\n```bash\nls /tmp\n```\n"

    # Shell tool carrying Python runs as Python
    named_shell_py = (
        '<|message_model|>shell<|content_invoke_tool_json|>{"name":"shell","args":{"command":"print(apis.x())"}}<|end_message|>'
    )
    res_shell_py = rescue_stray_tool_calls(named_shell_py)
    assert res_shell_py.rescued_count == 1
    assert res_shell_py.text == "```python\nprint(apis.x())\n```\n"

    # Non-code call becomes readable text under a 1-line note
    non_code = (
        "<|message_model|><|content_text|>Saving.<|end_message|>"
        '<|message_model|>write<|content_invoke_tool_json|>{"name":"write","args":{"file_path":"a","content":"b"}}<|end_message|>'
        "<|message_model|><|content_text|>Done.<|end_message|>"
    )
    res_nc = rescue_stray_tool_calls(non_code)
    assert res_nc.rescued_count == 1
    assert res_nc.text == (
        'Saving.\n\n(tool call `write` not run: this request declares no tools)\n'
        '{"name":"write","args":{"file_path":"a","content":"b"}}\nDone.'
    )


def test_rescue_tool_call_tags_and_inline_json_shape2():
    tc_raw = 'I\'ll check now.\n<tool_call>{"name": "python", "arguments": {"code": "print(2 + 2)"}}</tool_call>'
    res = rescue_stray_tool_calls(tc_raw)
    assert res.rescued_count == 1
    assert "```python\nprint(2 + 2)\n```" in res.text
    assert "<tool_call>" not in res.text

    inline_json = 'Running test.{"name": "bash", "args": {"command": "pytest -q"}}'
    res2 = rescue_stray_tool_calls(inline_json)
    assert res2.rescued_count == 1
    assert res2.text == "Running test.\n\n```bash\npytest -q\n```\n"


def test_rescue_glued_python_shape3():
    glued = "I'll start by exploring the APIs.print(apis.api_docs.show_api_descriptions(app_name='amazon'))"
    res = rescue_stray_tool_calls(glued)
    assert res.rescued_count == 1
    assert res.text == (
        "I'll start by exploring the APIs.\n\n"
        "```python\nprint(apis.api_docs.show_api_descriptions(app_name='amazon'))\n```\n"
    )
    assert extract_python_code(glued) == "print(apis.api_docs.show_api_descriptions(app_name='amazon'))"


def test_no_false_positives_on_prose_urls_json_or_fences():
    safe_cases = [
        "Use version v3.5 or visit example.com for details.",
        "Please call window.print() in the browser to export.",
        "The answer is 42.",
        '{"name": "Alice", "args": {"role": "admin"}}',
        "Option B is correct.\n\nANSWER: B",
        "Here is code:\n```python\nprint(1)\n```",
        "Try os.path.join(a, b) on Linux.",
    ]
    for txt in safe_cases:
        res = rescue_stray_tool_calls(txt)
        assert res.rescued_count == 0, f"unexpected rescue on: {txt!r}"
        assert res.text == txt


def test_sandbox_extract_rescues_stray_json_envelope():
    raw = 'Here you go: {"name": "code", "args": {"language": "python", "code": "def solve(n):\\n    return n * 2"}}'
    code = extract_python_code(raw)
    assert code == "def solve(n):\n    return n * 2"


def test_env_flag_disables_stray_rescue(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CORTHEON_STRAY_RESCUE", "0")
    glued = "I'll start now.print(apis.a())"
    res = rescue_stray_tool_calls(glued)
    assert res.rescued_count == 0
    assert res.text == glued


def test_client_complete_rescues_plain_calls_only():
    async def _run():
        client = TensorFoldClient(base_url="http://127.0.0.1:9/v1", model="inkling-test")
        await client.close()

        async def fake_post(payload, *, retry_unsupported: bool = True):
            msg_content = 'Checking.{"name": "python", "args": {"code": "print(123)"}}'
            if payload.get("response_format"):
                msg_content = '{"name": "python", "args": {"code": "print(123)"}}'
            body = {
                "choices": [{"message": {"content": msg_content, "reasoning_content": ""}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
            return httpx.Response(200, text=json.dumps(body)), None, payload

        client._http = AsyncMock()
        client._http.get = AsyncMock(
            return_value=httpx.Response(
                200,
                json={"data": [{"id": "inkling-test", "owned_by": "tensorfold", "capabilities": {"structures": False}}]},
                request=httpx.Request("GET", "http://127.0.0.1:9/v1/models"),
            )
        )
        client._post_with_fallback = fake_post  # type: ignore[method-assign]

        res_plain = await client.complete(CallSpec(messages=[{"role": "user", "content": "hi"}]))
        assert res_plain.rescued_stray_calls == 1
        assert "```python\nprint(123)\n```" in res_plain.content
        assert client.total_rescued_stray_calls == 1
        assert client.stats_dict().get("rescued_stray_calls") == 1

        # Structured schema outputs must NEVER be rewritten by stray rescue
        res_json = await client.complete(
            CallSpec(
                messages=[{"role": "user", "content": "hi"}],
                json_schema={"type": "object", "properties": {"name": {"type": "string"}}},
            )
        )
        assert res_json.rescued_stray_calls == 0
        assert res_json.content == 'Checking.{"name": "python", "args": {"code": "print(123)"}}'

    asyncio.run(_run())
