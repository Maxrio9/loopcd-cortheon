#!/usr/bin/env python3
"""12 deterministic, multi-file Python engineering & debugging tasks for Spark agent harnesses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AgentTask:
    task_id: str
    title: str
    goal: str
    files: dict[str, str]
    hidden_test_file: tuple[str, str]
    visible_cmd: str


def build_agent_tasks() -> list[AgentTask]:
    return [
        AgentTask(
            task_id="T01_ledger_double_entry",
            title="Fix double-entry ledger balance & idempotent transfer bugs",
            goal=(
                "Inspect the package in `./ledger_pkg` and run `python3 -m unittest test_visible.py`. "
                "Fix all bugs in `ledger_pkg/ledger.py` and `ledger_pkg/queries.py` so balances, overdraft prevention, "
                "floating-point/Decimal precision, and idempotent transfer keys work cleanly. "
                "Do not hardcode test inputs. Re-run `python3 -m unittest test_visible.py` after fixing."
            ),
            files={
                "ledger_pkg/__init__.py": "from .ledger import Ledger, InsufficientFunds, DuplicateKeyError\n",
                "ledger_pkg/ledger.py": """from decimal import Decimal

class InsufficientFunds(Exception):
    pass

class DuplicateKeyError(Exception):
    pass

class Ledger:
    def __init__(self):
        self.accounts = {}
        self.seen_keys = {}
        self.entries = []

    def create_account(self, name: str, balance: str | float | int = "0.00") -> None:
        self.accounts[name] = float(balance)

    def balance(self, name: str) -> Decimal:
        return Decimal(str(self.accounts[name]))

    def transfer(self, src: str, dst: str, amount: str | float | int, idempotency_key: str) -> str:
        amt = float(amount)
        if amt <= 0:
            raise ValueError("amount must be positive")
        if idempotency_key in self.seen_keys:
            return self.seen_keys[idempotency_key]
        if self.accounts.get(src, 0.0) <= amt:
            raise InsufficientFunds(src)
        self.accounts[src] -= amt
        self.accounts[dst] = self.accounts.get(dst, 0.0) + amt
        tx = {"src": src, "dst": dst, "amount": amt, "key": idempotency_key}
        self.entries.append(tx)
        self.seen_keys[idempotency_key] = idempotency_key
        return idempotency_key
""",
                "ledger_pkg/queries.py": """from .ledger import Ledger

def total_volume(ledger: Ledger, account: str) -> float:
    return sum(e["amount"] for e in ledger.entries if e["src"] == account)
""",
                "test_visible.py": """from decimal import Decimal
import unittest
from ledger_pkg import Ledger, InsufficientFunds
from ledger_pkg.queries import total_volume

class TestLedgerVisible(unittest.TestCase):
    def test_exact_balance_and_volume(self):
        l = Ledger()
        l.create_account("alice", "10.00")
        l.create_account("bob", "0.00")
        l.transfer("alice", "bob", "3.30", "k1")
        l.transfer("alice", "bob", "6.70", "k2")
        self.assertEqual(l.balance("alice"), Decimal("0.00"))
        self.assertEqual(l.balance("bob"), Decimal("10.00"))
        self.assertEqual(total_volume(l, "bob"), Decimal("10.00"))

if __name__ == "__main__":
    unittest.main()
""",
            },
            hidden_test_file=(
                "test_hidden.py",
                """from decimal import Decimal
import unittest
from ledger_pkg import Ledger, InsufficientFunds, DuplicateKeyError
from ledger_pkg.queries import total_volume

class TestLedgerHidden(unittest.TestCase):
    def test_decimal_precision(self):
        l = Ledger()
        l.create_account("a", "0.30")
        l.create_account("b", "0.00")
        l.transfer("a", "b", "0.10", "k1")
        l.transfer("a", "b", "0.20", "k2")
        self.assertEqual(l.balance("a"), Decimal("0.00"))
        self.assertEqual(l.balance("b"), Decimal("0.30"))

    def test_idempotency_conflict(self):
        l = Ledger()
        l.create_account("a", "10.00")
        l.create_account("b", "0.00")
        l.create_account("c", "0.00")
        r1 = l.transfer("a", "b", "2.50", "dup1")
        r2 = l.transfer("a", "b", "2.50", "dup1")
        self.assertEqual(r1, r2)
        self.assertEqual(l.balance("a"), Decimal("7.50"))
        with self.assertRaises((DuplicateKeyError, ValueError)):
            l.transfer("a", "c", "2.50", "dup1")

    def test_self_transfer_and_volume(self):
        l = Ledger()
        l.create_account("a", "5.00")
        l.create_account("b", "1.00")
        l.transfer("a", "b", "2.00", "k1")
        self.assertEqual(total_volume(l, "b"), Decimal("2.00"))
        with self.assertRaises(InsufficientFunds):
            l.transfer("a", "b", "99.00", "k2")

if __name__ == "__main__":
    unittest.main()
""",
            ),
            visible_cmd="python3 -m unittest test_visible.py",
        ),
        AgentTask(
            task_id="T02_sqlite_migration",
            title="Debug SQLite task queue schema migration & atomic claim",
            goal=(
                "Inspect `store.py` and `test_visible.py`. Fix schema migration when opening an older DB "
                "(missing `priority` column), FIFO+priority job claiming, and retry increment bugs. "
                "Verify with `python3 -m unittest test_visible.py`."
            ),
            files={
                "store.py": """import sqlite3

class JobStore:
    def __init__(self, db_path: str):
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS jobs (id INTEGER PRIMARY KEY, payload TEXT, status TEXT DEFAULT 'pending', attempts INTEGER DEFAULT 0)"
        )
        self.conn.commit()

    def enqueue(self, payload: str, priority: int = 0) -> int:
        cur = self.conn.execute("INSERT INTO jobs(payload, priority) VALUES (?, ?)", (payload, priority))
        self.conn.commit()
        return cur.lastrowid

    def claim_next(self):
        row = self.conn.execute(
            "SELECT * FROM jobs WHERE status = 'pending' ORDER BY priority ASC, id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        self.conn.execute("UPDATE jobs SET status = 'running' WHERE id = ?", (row["id"],))
        self.conn.commit()
        return dict(row)

    def requeue(self, job_id: int) -> None:
        self.conn.execute("UPDATE jobs SET status = 'pending' WHERE id = ?", (job_id,))
        self.conn.commit()
""",
                "test_visible.py": """import sqlite3, tempfile, unittest
from pathlib import Path
from store import JobStore

class TestStoreVisible(unittest.TestCase):
    def test_legacy_db_and_priority_fifo(self):
        with tempfile.TemporaryDirectory() as d:
            p = str(Path(d) / "legacy.db")
            c = sqlite3.connect(p)
            c.execute("CREATE TABLE jobs (id INTEGER PRIMARY KEY, payload TEXT, status TEXT DEFAULT 'pending', attempts INTEGER DEFAULT 0)")
            c.execute("INSERT INTO jobs(payload) VALUES ('old1')")
            c.commit()
            c.close()
            st = JobStore(p)
            st.enqueue("hi1", priority=10)
            st.enqueue("hi2", priority=10)
            j1 = st.claim_next()
            self.assertEqual(j1["payload"], "hi1")
            st.requeue(j1["id"])
            j2 = st.claim_next()
            self.assertEqual(j2["attempts"], 1)

if __name__ == "__main__":
    unittest.main()
""",
            },
            hidden_test_file=(
                "test_hidden.py",
                """import sqlite3, tempfile, unittest
from pathlib import Path
from store import JobStore

class TestStoreHidden(unittest.TestCase):
    def test_ordering_and_requeue_empty(self):
        with tempfile.TemporaryDirectory() as d:
            p = str(Path(d) / "q.db")
            st = JobStore(p)
            st.enqueue("low1", priority=1)
            st.enqueue("med", priority=5)
            st.enqueue("high1", priority=20)
            st.enqueue("high2", priority=20)
            self.assertEqual(st.claim_next()["payload"], "high1")
            self.assertEqual(st.claim_next()["payload"], "high2")
            j = st.claim_next()
            self.assertEqual(j["payload"], "med")
            st.requeue(j["id"])
            j2 = st.claim_next()
            self.assertEqual(j2["payload"], "med")
            self.assertEqual(j2["attempts"], 1)
            self.assertEqual(st.claim_next()["payload"], "low1")
            self.assertIsNone(st.claim_next())

if __name__ == "__main__":
    unittest.main()
""",
            ),
            visible_cmd="python3 -m unittest test_visible.py",
        ),
        AgentTask(
            task_id="T03_ttl_lru_cache",
            title="Fix TTL + LRU eviction and clock edge cases",
            goal=(
                "Inspect `cache.py` and `test_visible.py`. Fix TTL expiration, LRU ordering on `get`/`set` hits, "
                "update-in-place capacity overflow, and `len()` / eviction of expired keys before active ones."
            ),
            files={
                "cache.py": """class TTLCache:
    def __init__(self, maxsize: int, ttl_s: float, clock=None):
        self.maxsize = maxsize
        self.ttl_s = ttl_s
        self.clock = clock or (lambda: 0.0)
        self._data = {}

    def set(self, key, value) -> None:
        now = self.clock()
        if len(self._data) >= self.maxsize:
            oldest = next(iter(self._data))
            del self._data[oldest]
        self._data[key] = (value, now + self.ttl_s)

    def get(self, key, default=None):
        if key not in self._data:
            return default
        val, exp = self._data[key]
        if self.clock() > exp:
            del self._data[key]
            return default
        return val

    def __len__(self) -> int:
        return len(self._data)
""",
                "test_visible.py": """import unittest
from cache import TTLCache

class TestCacheVisible(unittest.TestCase):
    def test_lru_update_and_expiry(self):
        t = [0.0]
        c = TTLCache(2, 10.0, clock=lambda: t[0])
        c.set("a", 1)
        t[0] = 1.0
        c.set("b", 2)
        self.assertEqual(c.get("a"), 1)  # touches a
        c.set("c", 3)  # must evict b, not a
        self.assertEqual(c.get("a"), 1)
        self.assertIsNone(c.get("b"))
        t[0] = 11.0  # b/a expired at exact boundary >= exp or >
        c.set("a", 99)  # overwriting existing should keep len<=2

if __name__ == "__main__":
    unittest.main()
""",
            },
            hidden_test_file=(
                "test_hidden.py",
                """import unittest
from cache import TTLCache

class TestCacheHidden(unittest.TestCase):
    def test_overwrite_and_purge_expired_first(self):
        t = [0.0]
        c = TTLCache(2, 5.0, clock=lambda: t[0])
        c.set("k1", 1)
        t[0] = 2.0
        c.set("k2", 2)
        t[0] = 3.0
        c.set("k1", 10)  # refresh k1
        self.assertEqual(len(c), 2)
        self.assertEqual(c.get("k1"), 10)
        t[0] = 7.5  # k2 expired at 7.0, k1 valid until 8.0
        self.assertEqual(len(c), 1)
        c.set("k3", 30)  # must NOT evict k1
        self.assertEqual(c.get("k1"), 10)
        self.assertEqual(c.get("k3"), 30)
        t[0] = 8.0
        self.assertIsNone(c.get("k1"))  # exact boundary exp == now expires

if __name__ == "__main__":
    unittest.main()
""",
            ),
            visible_cmd="python3 -m unittest test_visible.py",
        ),
        AgentTask(
            task_id="T04_expr_evaluator",
            title="Fix recursive expression parser precedence, unary minus & power",
            goal=(
                "Inspect `expr.py` and `test_visible.py`. Fix right-associative `^`, unary `-` binding vs `^`, "
                "integer vs float division (`/`), and variable lookup errors."
            ),
            files={
                "expr.py": """import re

TOK_RE = re.compile(r"\\s*(\\d+(?:\\.\\d+)?|[A-Za-z_][A-Za-z0-9_]*|[+\\-*/^()])")

def evaluate(src: str, env: dict[str, float] | None = None) -> float:
    tokens = TOK_RE.findall(src)
    if "".join(tokens) != re.sub(r"\\s+", "", src):
        raise ValueError(f"invalid token in {src!r}")
    pos = [0]
    vars_ = env or {}

    def peek():
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def take():
        tok = tokens[pos[0]]
        pos[0] += 1
        return tok

    def parse_expr():
        val = parse_term()
        while peek() in ("+", "-"):
            op = take()
            rhs = parse_term()
            val = val + rhs if op == "+" else val - rhs
        return val

    def parse_term():
        val = parse_pow()
        while peek() in ("*", "/"):
            op = take()
            rhs = parse_pow()
            val = val * rhs if op == "*" else val / rhs
        return val

    def parse_pow():
        val = parse_unary()
        while peek() == "^":
            take()
            rhs = parse_unary()
            val = val ** rhs
        return val

    def parse_unary():
        if peek() == "-":
            take()
            return -parse_unary()
        return parse_atom()

    def parse_atom():
        tok = take()
        if tok == "(":
            val = parse_expr()
            if take() != ")":
                raise ValueError("missing )")
            return val
        if tok[0].isdigit() or "." in tok:
            return float(tok)
        return float(vars_[tok])

    res = parse_expr()
    if pos[0] != len(tokens):
        raise ValueError("trailing tokens")
    return res
""",
                "test_visible.py": """import unittest
from expr import evaluate

class TestExprVisible(unittest.TestCase):
    def test_right_assoc_and_unary(self):
        self.assertEqual(evaluate("2^3^2"), 512.0)
        self.assertEqual(evaluate("-2^2"), -4.0)
        self.assertEqual(evaluate("(-2)^2"), 4.0)

if __name__ == "__main__":
    unittest.main()
""",
            },
            hidden_test_file=(
                "test_hidden.py",
                """import unittest
from expr import evaluate

class TestExprHidden(unittest.TestCase):
    def test_complex(self):
        self.assertEqual(evaluate("2 ^ 1 ^ 3"), 2.0)
        self.assertEqual(evaluate("-3^2 + 10/2*3"), 6.0)
        self.assertEqual(evaluate("2^-2"), 0.25)
        self.assertEqual(evaluate("--5 + x*2", {"x": 3.5}), 12.0)
        with self.assertRaises(ValueError):
            evaluate("1 + * 2")
        with self.assertRaises((ValueError, KeyError)):
            evaluate("missing + 1", {})

if __name__ == "__main__":
    unittest.main()
""",
            ),
            visible_cmd="python3 -m unittest test_visible.py",
        ),
        AgentTask(
            task_id="T05_interval_scheduler",
            title="Fix closed-interval union, intersection & uncovered gap finder",
            goal=(
                "Inspect `intervals.py` and `test_visible.py`. Fix interval merging (including touching/unsorted intervals), "
                "interval intersection across two sorted/unsorted lists, and gap detection inside `[lo, hi]`."
            ),
            files={
                "intervals.py": """def merge_intervals(iv: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not iv:
        return []
    out = [iv[0]]
    for a, b in iv[1:]:
        pa, pb = out[-1]
        if a < pb:
            out[-1] = (pa, pb if pb > b else b)
        else:
            out.append((a, b))
    return out

def intersect_intervals(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> list[tuple[int, int]]:
    a = merge_intervals(a)
    b = merge_intervals(b)
    i = j = 0
    res = []
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if lo < hi:
            res.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return res

def uncovered_gaps(iv: list[tuple[int, int]], lo: int, hi: int) -> list[tuple[int, int]]:
    merged = merge_intervals(iv)
    cur = lo
    gaps = []
    for a, b in merged:
        if a > cur:
            gaps.append((cur, min(a, hi)))
        cur = max(cur, b)
        if cur >= hi:
            break
    if cur < hi:
        gaps.append((cur, hi))
    return gaps
""",
                "test_visible.py": """import unittest
from intervals import merge_intervals, intersect_intervals, uncovered_gaps

class TestIntervalsVisible(unittest.TestCase):
    def test_merge_touch_and_intersect(self):
        self.assertEqual(merge_intervals([(5, 8), (1, 3), (3, 5)]), [(1, 8)])
        self.assertEqual(intersect_intervals([(1, 4), (6, 10)], [(4, 6)]), [(4, 4), (6, 6)])
        self.assertEqual(uncovered_gaps([(20, 30)], 0, 10), [(0, 10)])

if __name__ == "__main__":
    unittest.main()
""",
            },
            hidden_test_file=(
                "test_hidden.py",
                """import unittest
from intervals import merge_intervals, intersect_intervals, uncovered_gaps

class TestIntervalsHidden(unittest.TestCase):
    def test_edge_cases(self):
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(merge_intervals([(10, 12), (1, 5), (4, 8), (8, 10)]), [(1, 12)])
        self.assertEqual(intersect_intervals([(0, 5), (5, 7)], [(2, 6), (8, 9)]), [(2, 6)])
        self.assertEqual(intersect_intervals([(1, 2)], [(2, 3)]), [(2, 2)])
        self.assertEqual(uncovered_gaps([], 3, 9), [(3, 9)])
        self.assertEqual(uncovered_gaps([(-5, 2), (5, 7), (9, 20)], 0, 10), [(2, 5), (7, 9)])
        self.assertEqual(uncovered_gaps([(15, 20)], 0, 10), [(0, 10)])

if __name__ == "__main__":
    unittest.main()
""",
            ),
            visible_cmd="python3 -m unittest test_visible.py",
        ),
        AgentTask(
            task_id="T06_csv_cli_aggregator",
            title="Fix CSV CLI parser, quoted commas & grouped rollups",
            goal=(
                "Inspect `cli_report.py` and `test_visible.py`. Fix CSV parsing with quoted commas/whitespace, "
                "missing numeric coercion, `--filter` flag handling, and sorted deterministic JSON output."
            ),
            files={
                "cli_report.py": """import argparse, json, sys

def aggregate_csv(text: str, filter_region: str | None = None) -> dict[str, float]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return {}
    headers = [h.strip() for h in lines[0].split(",")]
    reg_idx = headers.index("region")
    amt_idx = headers.index("amount")
    totals = {}
    for ln in lines[1:]:
        parts = ln.split(",")
        region = parts[reg_idx].strip()
        if filter_region and region != filter_region:
            continue
        totals[region] = totals.get(region, 0.0) + float(parts[amt_idx])
    return totals

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--filter")
    args = ap.parse_args(argv)
    data = open(args.input).read()
    print(json.dumps(aggregate_csv(data, args.filter)))

if __name__ == "__main__":
    main()
""",
                "test_visible.py": """import json, subprocess, tempfile, unittest
from pathlib import Path
from cli_report import aggregate_csv

class TestCsvVisible(unittest.TestCase):
    def test_quoted_fields_and_round(self):
        csv_txt = 'id,region,note,amount\\n1,eu,"foo, bar",12.50\\n2,us,ok,7\\n3,eu,x,0.10\\n'
        res = aggregate_csv(csv_txt)
        self.assertEqual(res, {"eu": 12.6, "us": 7.0})

if __name__ == "__main__":
    unittest.main()
""",
            },
            hidden_test_file=(
                "test_hidden.py",
                """import json, subprocess, sys, tempfile, unittest
from pathlib import Path
from cli_report import aggregate_csv

class TestCsvHidden(unittest.TestCase):
    def test_bad_rows_and_cli(self):
        csv_txt = 'note,region,amount\\n"a,b,c", "apac" , 10.25\\nbad,eu,\\nx,apac,2.75\\n'
        self.assertEqual(aggregate_csv(csv_txt), {"apac": 13.0})
        self.assertEqual(aggregate_csv(csv_txt, filter_region="eu"), {})
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "in.csv"
            p.write_text(csv_txt)
            out = subprocess.check_output([sys.executable, "cli_report.py", "--input", str(p), "--filter", "apac"], text=True)
            self.assertEqual(json.loads(out), {"apac": 13.0})

if __name__ == "__main__":
    unittest.main()
""",
            ),
            visible_cmd="python3 -m unittest test_visible.py",
        ),
        AgentTask(
            task_id="T07_router_middleware",
            title="Fix path parameter routing, method 405 vs 404 & middleware chain",
            goal=(
                "Inspect `router.py` and `test_visible.py`. Fix parameterized path matching (`/users/{id}/posts`), "
                "trailing-slash normalization, HTTP 405 when path matches another method vs 404, and middleware execution order."
            ),
            files={
                "router.py": """class Router:
    def __init__(self):
        self.routes = []
        self.middlewares = []

    def use(self, mw):
        self.middlewares.append(mw)

    def add(self, method: str, pattern: str, handler):
        self.routes.append((method.upper(), pattern, handler))

    def dispatch(self, method: str, path: str, headers=None):
        req = {"method": method.upper(), "path": path, "headers": headers or {}, "params": {}}
        for m, pat, handler in self.routes:
            if m == req["method"] and pat == path:
                def call():
                    return handler(req)
                for mw in self.middlewares:
                    nxt = call
                    call = lambda m=mw, n=nxt: m(req, n)
                return call()
        return {"status": 404, "body": "not found"}
""",
                "test_visible.py": """import unittest
from router import Router

class TestRouterVisible(unittest.TestCase):
    def test_params_and_mw_order(self):
        r = Router()
        seen = []
        r.use(lambda req, nxt: (seen.append("m1_in"), nxt(), seen.append("m1_out"))[1])
        r.use(lambda req, nxt: (seen.append("m2_in"), nxt(), seen.append("m2_out"))[1])
        r.add("GET", "/users/{id}/posts", lambda req: {"status": 200, "body": req["params"]["id"]})
        res = r.dispatch("GET", "/users/42/posts/")
        self.assertEqual(res["status"], 200)
        self.assertEqual(res["body"], "42")
        self.assertEqual(seen, ["m1_in", "m2_in", "m2_out", "m1_out"])

if __name__ == "__main__":
    unittest.main()
""",
            },
            hidden_test_file=(
                "test_hidden.py",
                """import unittest
from router import Router

class TestRouterHidden(unittest.TestCase):
    def test_405_and_specificity(self):
        r = Router()
        r.add("GET", "/items/{item_id}", lambda req: {"status": 200, "body": "dyn:" + req["params"]["item_id"]})
        r.add("GET", "/items/special", lambda req: {"status": 200, "body": "static"})
        r.add("POST", "/items/{item_id}", lambda req: {"status": 201, "body": "created"})
        self.assertEqual(r.dispatch("GET", "/items/special")["body"], "static")
        self.assertEqual(r.dispatch("DELETE", "/items/99")["status"], 405)
        self.assertEqual(r.dispatch("GET", "/unknown/path")["status"], 404)
        self.assertEqual(r.dispatch("GET", "/")["status"], 404)

if __name__ == "__main__":
    unittest.main()
""",
            ),
            visible_cmd="python3 -m unittest test_visible.py",
        ),
        AgentTask(
            task_id="T08_depgraph_toposort",
            title="Fix deterministic topological sort, cycle reporting & transitive deps",
            goal=(
                "Inspect `deps.py` and `test_visible.py`. Fix lexical tie-breaking in Kahn's algorithm, "
                "explicit `CycleError` containing participating cycle nodes, and transitive dependency closure."
            ),
            files={
                "deps.py": """class CycleError(Exception):
    def __init__(self, cycle_nodes):
        self.cycle_nodes = list(cycle_nodes)
        super().__init__(f"cycle detected: {cycle_nodes}")

def topo_order(graph: dict[str, list[str]]) -> list[str]:
    # graph[node] = list of prerequisites (node depends on each prereq)
    order = []
    seen = set()
    for node in graph:
        if node not in seen:
            order.append(node)
            seen.add(node)
    return order

def transitive_deps(graph: dict[str, list[str]], target: str) -> set[str]:
    return set(graph.get(target, []))
""",
                "test_visible.py": """import unittest
from deps import CycleError, topo_order, transitive_deps

class TestDepsVisible(unittest.TestCase):
    def test_order_and_cycle(self):
        g = {"app": ["lib", "cfg"], "lib": ["core"], "cfg": ["core"], "core": []}
        self.assertEqual(topo_order(g), ["core", "cfg", "lib", "app"])
        self.assertEqual(transitive_deps(g, "app"), {"cfg", "lib", "core"})

if __name__ == "__main__":
    unittest.main()
""",
            },
            hidden_test_file=(
                "test_hidden.py",
                """import unittest
from deps import CycleError, topo_order, transitive_deps

class TestDepsHidden(unittest.TestCase):
    def test_implicit_prereq_and_cycle(self):
        g = {"b": ["c"], "a": ["d"], "c": []}
        self.assertEqual(topo_order(g), ["c", "b", "d", "a"])
        cyc = {"x": ["y"], "y": ["z"], "z": ["x"], "ok": []}
        with self.assertRaises(CycleError) as ctx:
            topo_order(cyc)
        self.assertTrue({"x", "y", "z"}.intersection(set(ctx.exception.cycle_nodes)))
        self.assertNotIn("ok", ctx.exception.cycle_nodes)
        self.assertEqual(transitive_deps(g, "b"), {"c"})

if __name__ == "__main__":
    unittest.main()
""",
            ),
            visible_cmd="python3 -m unittest test_visible.py",
        ),
        AgentTask(
            task_id="T09_unified_patch_apply",
            title="Fix unified diff hunk parser & strict context patch applier",
            goal=(
                "Inspect `patcher.py` and `test_visible.py`. Fix multi-hunk unified diff parsing, line-offset "
                "tracking across prior hunks, context verification failure on mismatch, and trailing-newline handling."
            ),
            files={
                "patcher.py": """import re

class PatchConflict(Exception):
    pass

def apply_unified_patch(original: str, patch_text: str) -> str:
    lines = original.splitlines(keepends=True)
    for raw in patch_text.splitlines(keepends=True):
        if raw.startswith("+") and not raw.startswith("+++"):
            lines.append(raw[1:])
    return "".join(lines)
""",
                "test_visible.py": """import unittest
from patcher import PatchConflict, apply_unified_patch

class TestPatcherVisible(unittest.TestCase):
    def test_two_hunks_and_conflict(self):
        src = "a\\nb\\nc\\nd\\ne\\nf\\n"
        patch = (
            "--- a/f\\n+++ b/f\\n"
            "@@ -1,3 +1,4 @@\\n"
            " a\\n"
            "+x\\n"
            " b\\n"
            " c\\n"
            "@@ -5,2 +6,2 @@\\n"
            " e\\n"
            "-f\\n"
            "+g\\n"
        )
        self.assertEqual(apply_unified_patch(src, patch), "a\\nx\\nb\\nc\\nd\\ne\\ng\\n")

if __name__ == "__main__":
    unittest.main()
""",
            },
            hidden_test_file=(
                "test_hidden.py",
                """import unittest
from patcher import PatchConflict, apply_unified_patch

class TestPatcherHidden(unittest.TestCase):
    def test_delete_insert_and_mismatch(self):
        src = "1\\n2\\n3\\n4\\n5\\n"
        patch = "@@ -2,3 +2,2 @@\\n 2\\n-3\\n 4\\n"
        self.assertEqual(apply_unified_patch(src, patch), "1\\n2\\n4\\n5\\n")
        bad_patch = "@@ -1,2 +1,2 @@\\n-NOPE\\n+YEP\\n 2\\n"
        with self.assertRaises(PatchConflict):
            apply_unified_patch(src, bad_patch)

if __name__ == "__main__":
    unittest.main()
""",
            ),
            visible_cmd="python3 -m unittest test_visible.py",
        ),
        AgentTask(
            task_id="T10_markdown_table_parser",
            title="Fix Markdown table extractor, escaped pipes & column alignment",
            goal=(
                "Inspect `mdtable.py` and `test_visible.py`. Fix escaped `\\|` pipes inside cells, "
                "outer-pipe stripping, minimum separator dashes (`---`, `:---:`, `---:`), and missing/extra cell handling."
            ),
            files={
                "mdtable.py": """def parse_markdown_table(md: str) -> list[dict[str, str]]:
    lines = [ln.strip() for ln in md.splitlines() if "|" in ln]
    if len(lines) < 3:
        return []
    headers = [c.strip() for c in lines[0].split("|") if c.strip()]
    rows = []
    for ln in lines[2:]:
        cells = [c.strip() for c in ln.split("|") if c.strip()]
        rows.append(dict(zip(headers, cells)))
    return rows
""",
                "test_visible.py": """import unittest
from mdtable import parse_markdown_table

class TestMdVisible(unittest.TestCase):
    def test_escaped_pipe_and_empty_cell(self):
        md = "| key | expr | note |\\n| :--- | :---: | ---: |\\n| a | x \\\\| y | |\\n| b | ok | done |\\n"
        self.assertEqual(
            parse_markdown_table(md),
            [{"key": "a", "expr": "x | y", "note": ""}, {"key": "b", "expr": "ok", "note": "done"}],
        )

if __name__ == "__main__":
    unittest.main()
""",
            },
            hidden_test_file=(
                "test_hidden.py",
                """import unittest
from mdtable import parse_markdown_table

class TestMdHidden(unittest.TestCase):
    def test_non_table_and_short_rows(self):
        self.assertEqual(parse_markdown_table("just | text\\nmore | text\\n"), [])
        md = "name | val\\n--- | :---\\nalpha | 1\\nbeta\\n"
        self.assertEqual(parse_markdown_table(md), [{"name": "alpha", "val": "1"}, {"name": "beta", "val": ""}])

if __name__ == "__main__":
    unittest.main()
""",
            ),
            visible_cmd="python3 -m unittest test_visible.py",
        ),
        AgentTask(
            task_id="T11_log_p95_aggregator",
            title="Fix access-log parser, p95 nearest-rank percentile & window filter",
            goal=(
                "Inspect `logagg.py` and `test_visible.py`. Fix malformed line resilience, status bucket counting (`2xx`, `5xx`), "
                "endpoint filtering, and exact nearest-rank p95 latency calculation per route."
            ),
            files={
                "logagg.py": """import re

LINE_RE = re.compile(r"(\\S+)\\s+(\\S+)\\s+(\\d+)\\s+(\\d+(?:\\.\\d+)?)ms")

def summarize_logs(text: str, since_ts: str | None = None) -> dict:
    by_route = {}
    for ln in text.splitlines():
        m = LINE_RE.match(ln.strip())
        if not m:
            continue
        ts, route, status_s, ms_s = m.groups()
        d = by_route.setdefault(route, {"count": 0, "errors_5xx": 0, "latencies": []})
        d["count"] += 1
        d["latencies"].append(float(ms_s))
    return by_route
""",
                "test_visible.py": """import unittest
from logagg import summarize_logs

class TestLogVisible(unittest.TestCase):
    def test_summary_and_p95(self):
        logs = "\\n".join([
            "2026-12-01T10:00:00Z /api/a 200 10ms",
            "2026-12-01T10:01:00Z /api/a 502 100ms",
            "2026-12-01T10:02:00Z /api/b 200 20ms",
            "CORRUPT LINE",
        ])
        out = summarize_logs(logs, since_ts="2026-12-01T10:01:00Z")
        self.assertNotIn("/api/b_bad", out)
        self.assertEqual(out["/api/a"]["count"], 1)
        self.assertEqual(out["/api/a"]["errors_5xx"], 1)
        self.assertEqual(out["/api/a"]["p95_ms"], 100.0)

if __name__ == "__main__":
    unittest.main()
""",
            },
            hidden_test_file=(
                "test_hidden.py",
                """import unittest
from logagg import summarize_logs

class TestLogHidden(unittest.TestCase):
    def test_p95_nearest_rank_and_buckets(self):
        lines = [f"2026-12-01T10:00:{i:02d}Z /x {200 if i < 19 else 503} {i + 1}ms" for i in range(20)]
        lines.append("2026-12-01T10:00:59Z /x 404 999ms")
        out = summarize_logs("\\n".join(lines))
        self.assertEqual(out["/x"]["count"], 21)
        self.assertEqual(out["/x"]["errors_5xx"], 1)
        # 21 sorted values: 1..20, 999 -> ceil(0.95*21)=20th value -> 20.0
        self.assertEqual(out["/x"]["p95_ms"], 20.0)

if __name__ == "__main__":
    unittest.main()
""",
            ),
            visible_cmd="python3 -m unittest test_visible.py",
        ),
        AgentTask(
            task_id="T12_retry_backoff_queue",
            title="Fix retry scheduler permanent vs transient exceptions & dead-lettering",
            goal=(
                "Inspect `retry_q.py` and `test_visible.py`. Fix max-attempt off-by-one, permanent exception immediate "
                "dead-lettering without wasting retries, and deterministic jitter-free exponential backoff schedule calculation."
            ),
            files={
                "retry_q.py": """class PermanentError(Exception):
    pass

class RetryRunner:
    def __init__(self, max_attempts: int = 3, base_delay: float = 0.5):
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.dead_letter = []

    def run_item(self, item_id: str, fn):
        delays = []
        for attempt in range(self.max_attempts - 1):
            try:
                return {"ok": True, "result": fn(), "attempts": attempt + 1, "delays": delays}
            except Exception as exc:
                delays.append(self.base_delay)
        self.dead_letter.append(item_id)
        return {"ok": False, "result": None, "attempts": self.max_attempts - 1, "delays": delays}
""",
                "test_visible.py": """import unittest
from retry_q import PermanentError, RetryRunner

class TestRetryVisible(unittest.TestCase):
    def test_attempts_and_permanent(self):
        r = RetryRunner(max_attempts=3, base_delay=0.25)
        n = [0]
        def flaky():
            n[0] += 1
            if n[0] < 3:
                raise RuntimeError("transient")
            return "done"
        res = r.run_item("job1", flaky)
        self.assertTrue(res["ok"])
        self.assertEqual(res["attempts"], 3)
        self.assertEqual(res["delays"], [0.25, 0.5])

        calls = [0]
        def perm():
            calls[0] += 1
            raise PermanentError("bad payload")
        res2 = r.run_item("job2", perm)
        self.assertFalse(res2["ok"])
        self.assertEqual(calls[0], 1)
        self.assertIn("job2", r.dead_letter)

if __name__ == "__main__":
    unittest.main()
""",
            },
            hidden_test_file=(
                "test_hidden.py",
                """import unittest
from retry_q import PermanentError, RetryRunner

class TestRetryHidden(unittest.TestCase):
    def test_exhausted_exponential_delays(self):
        r = RetryRunner(max_attempts=4, base_delay=1.0)
        res = r.run_item("bad", lambda: (_ for _ in ()).throw(ValueError("boom")))
        self.assertFalse(res["ok"])
        self.assertEqual(res["attempts"], 4)
        self.assertEqual(res["delays"], [1.0, 2.0, 4.0])
        self.assertEqual(r.dead_letter, ["bad"])

if __name__ == "__main__":
    unittest.main()
""",
            ),
            visible_cmd="python3 -m unittest test_visible.py",
        ),
    ]


def materialize_task(task: AgentTask, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for rel, content in task.files.items():
        p = (dst / rel).resolve()
        if not p.is_relative_to(dst.resolve()):
            raise ValueError(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def grade_task_workspace(task: AgentTask, ws: Path, *, python_bin: str = "python3") -> tuple[bool, str]:
    import subprocess

    h_name, h_src = task.hidden_test_file
    (ws / h_name).write_text(h_src, encoding="utf-8")
    p_vis = subprocess.run([python_bin, "-m", "unittest", "test_visible.py"], cwd=str(ws), text=True, capture_output=True, timeout=20)
    p_hid = subprocess.run([python_bin, "-m", "unittest", h_name], cwd=str(ws), text=True, capture_output=True, timeout=20)
    ok = (p_vis.returncode == 0) and (p_hid.returncode == 0)
    msg = f"vis={p_vis.returncode} hid={p_hid.returncode}"
    if not ok:
        tail = ((p_hid.stderr or "") + (p_vis.stderr or ""))[-220:].replace("\n", " | ")
        msg += f" err={tail}"
    return ok, msg
