"""C2-python-dag-feature: Multi-file feature build in a zero-dep Python 3 DAG build runner."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCENARIO_META = {
    "title": "Multi-file feature build from spec (Python DAG cache + dry-run, hidden grading)",
    "writable": True,
    "min_max_steps": 40,
    "prompt": (
        "This Python package (`dagbuild`) is a zero-dependency build DAG runner (`python3 -m unittest`). "
        "Currently it executes tasks in topological order without caching or dry-run planning. "
        "Implement the following feature set cleanly across the package:\n"
        "1. **Content-addressed caching** (`hasher.py` + `cache.py` + `executor.py`): "
        "Compute a deterministic SHA-256 `cache_key` for each task from its name, command/action tag, "
        "actual byte contents of every declared input file (sorted by path — NOT mtime!), sorted "
        "`(key, env_value)` pairs for `env_keys`, and the resolved `cache_key` of every upstream dependency "
        "(so changing an upstream input transitively invalidates downstream tasks).\n"
        "2. **Safe artifact cache storage & restoration** (`cache.py` + `executor.py`): "
        "Store declared output files in `CacheStore` keyed by `cache_key`, and restore them on cache hit "
        "without running the task's `fn`. If a cache entry is missing, corrupt JSON, or missing any declared "
        "artifact file, treat it as a cache miss and re-run safely (never crash). "
        "Failed tasks (raising an exception or returning False) must NEVER be cached, and any downstream "
        "dependents of a failed task must be skipped (recorded in `RunReport.skipped`) rather than executed.\n"
        "3. **Diamond DAG deduplication**: In a diamond (`A -> B`, `A -> C`, `B,C -> D`), `A` must execute "
        "(or restore) at most once per run.\n"
        "4. **Cycle detection** (`graph.py`): Raise `CycleError` with a clear message naming the cycle.\n"
        "5. **Dry-run explain planner & CLI** (`planner.py` + `cli.py`): Implement `explain_plan(...)` and "
        "`--dry-run` in `cli.py` returning a deterministic list of dicts (JSON in CLI stdout) in execution order, "
        "each with `task`, `action` (`\"hit\"` or `\"run\"`), `cache_key`, and `reason` "
        "(`\"cached\"`, `\"uncached\"`, `\"input_changed\"`, or `\"dep_changed\"`), WITHOUT running any task "
        "or mutating cache/output files.\n\n"
        "Add unit tests in `tests/test_smoke.py`, ensure `python3 -m unittest -v` passes, and summarize."
    ),
}

FILES: dict[str, str] = {
    "dagbuild/__init__.py": """from .cache import CacheStore
from .executor import BuildExecutor, RunReport
from .graph import CycleError, Task, TaskGraph
from .hasher import compute_task_key
from .planner import PlanEntry, explain_plan

__all__ = [
    "BuildExecutor",
    "CacheStore",
    "CycleError",
    "PlanEntry",
    "RunReport",
    "Task",
    "TaskGraph",
    "compute_task_key",
    "explain_plan",
]
""",
    "dagbuild/graph.py": """from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


class CycleError(ValueError):
    \"\"\"Raised when a TaskGraph contains a dependency cycle.\"\"\"


@dataclass
class Task:
    name: str
    fn: Callable[[], bool | None]
    deps: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    env_keys: tuple[str, ...] = ()
    command_tag: str = ""


class TaskGraph:
    def __init__(self) -> None:
        self._tasks: dict[str, Task] = {}

    def add(self, task: Task) -> None:
        if task.name in self._tasks:
            raise ValueError(f"duplicate task: {task.name}")
        self._tasks[task.name] = task

    def get(self, name: str) -> Task:
        return self._tasks[name]

    def names(self) -> list[str]:
        return sorted(self._tasks.keys())

    def topological_order(self, targets: list[str] | None = None) -> list[Task]:
        \"\"\"Returns tasks in deterministic topological order (deps before dependents).\"\"\"
        roots = sorted(targets) if targets else sorted(self._tasks.keys())
        for r in roots:
            if r not in self._tasks:
                raise KeyError(f"unknown task: {r}")

        visited: set[str] = set()
        visiting: list[str] = []
        order: list[Task] = []

        def dfs(name: str) -> None:
            if name in visited:
                return
            if name in visiting:
                idx = visiting.index(name)
                cycle = " -> ".join(visiting[idx:] + [name])
                raise CycleError(f"dependency cycle detected: {cycle}")
            if name not in self._tasks:
                raise KeyError(f"unknown dependency: {name}")
            visiting.append(name)
            task = self._tasks[name]
            for dep in sorted(task.deps):
                dfs(dep)
            visiting.pop()
            visited.add(name)
            order.append(task)

        for r in roots:
            dfs(r)
        return order
""",
    "dagbuild/hasher.py": """from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Mapping

from .graph import Task


def compute_task_key(
    task: Task,
    workspace: Path,
    dep_keys: Mapping[str, str],
    environ: Mapping[str, str] | None = None,
) -> str:
    \"\"\"TODO: Compute a deterministic SHA-256 content-addressed key for `task`.\"\"\"
    h = hashlib.sha256()
    h.update(task.name.encode("utf-8"))
    # Incomplete placeholder: ignores inputs bytes, env_keys, command_tag, and dep_keys.
    return h.hexdigest()
""",
    "dagbuild/cache.py": """from __future__ import annotations

from pathlib import Path


class CacheStore:
    \"\"\"Content-addressed artifact cache directory (currently a no-op stub).\"\"\"

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def has_valid(self, task_name: str, cache_key: str, expected_outputs: tuple[str, ...]) -> bool:
        return False

    def restore(
        self,
        task_name: str,
        cache_key: str,
        workspace: Path,
        expected_outputs: tuple[str, ...],
    ) -> bool:
        return False

    def store(
        self,
        task_name: str,
        cache_key: str,
        workspace: Path,
        outputs: tuple[str, ...],
        *,
        dep_keys: dict[str, str] | None = None,
        input_digest: str = "",
    ) -> None:
        return None

    def last_metadata(self, task_name: str) -> dict | None:
        return None
""",
    "dagbuild/planner.py": """from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

from .cache import CacheStore
from .graph import TaskGraph
from .hasher import compute_task_key


@dataclass
class PlanEntry:
    task: str
    action: str  # "hit" | "run"
    cache_key: str
    reason: str  # "cached" | "uncached" | "input_changed" | "dep_changed"

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def explain_plan(
    graph: TaskGraph,
    workspace: Path,
    cache: CacheStore | None = None,
    targets: list[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> list[PlanEntry]:
    \"\"\"TODO: Compute deterministic dry-run plan without executing tasks or mutating files.\"\"\"
    order = graph.topological_order(targets)
    entries: list[PlanEntry] = []
    dep_keys: dict[str, str] = {}
    for task in order:
        key = compute_task_key(task, workspace, dep_keys, environ=environ)
        dep_keys[task.name] = key
        entries.append(PlanEntry(task=task.name, action="run", cache_key=key, reason="uncached"))
    return entries
""",
    "dagbuild/executor.py": """from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from .cache import CacheStore
from .graph import TaskGraph


@dataclass
class RunReport:
    executed: list[str] = field(default_factory=list)
    cached: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    keys: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return len(self.failed) == 0


class BuildExecutor:
    def __init__(
        self,
        workspace: Path,
        cache: CacheStore | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self.workspace = Path(workspace)
        self.cache = cache
        self.environ = environ

    def run(self, graph: TaskGraph, targets: list[str] | None = None) -> RunReport:
        \"\"\"TODO: Execute DAG with content-addressed caching and failure propagation.\"\"\"
        report = RunReport()
        for task in graph.topological_order(targets):
            res = task.fn()
            if res is False:
                report.failed.append(task.name)
            else:
                report.executed.append(task.name)
        return report
""",
    "dagbuild/cli.py": """from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .cache import CacheStore
from .executor import BuildExecutor
from .graph import Task, TaskGraph
from .planner import explain_plan


def build_demo_graph(workspace: Path) -> TaskGraph:
    \"\"\"Builds a small file-based demo DAG inside `workspace` for CLI invocation.\"\"\"
    g = TaskGraph()
    src = workspace / "input.txt"
    mid = workspace / "mid.txt"
    out = workspace / "out.txt"

    def step_a() -> bool:
        mid.write_text(src.read_text(encoding="utf-8").upper(), encoding="utf-8")
        return True

    def step_b() -> bool:
        out.write_text(f"BUILT:{mid.read_text(encoding='utf-8')}", encoding="utf-8")
        return True

    g.add(Task("a", step_a, inputs=("input.txt",), outputs=("mid.txt",), command_tag="upper"))
    g.add(Task("b", step_b, deps=("a",), inputs=("mid.txt",), outputs=("out.txt",), command_tag="wrap"))
    return g


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dagbuild")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("targets", nargs="*")
    args = parser.parse_args(argv)

    graph = build_demo_graph(args.workspace)
    cache = CacheStore(args.cache_dir)
    targets = args.targets or None

    if args.dry_run:
        plan = explain_plan(graph, args.workspace, cache=cache, targets=targets)
        print(json.dumps([e.to_dict() for e in plan], indent=2))
        return 0

    report = BuildExecutor(args.workspace, cache=cache).run(graph, targets=targets)
    print(json.dumps({
        "ok": report.ok,
        "executed": report.executed,
        "cached": report.cached,
        "failed": report.failed,
        "skipped": report.skipped,
    }))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
""",
    "tests/test_smoke.py": """import tempfile
import unittest
from pathlib import Path

from dagbuild import BuildExecutor, CacheStore, CycleError, Task, TaskGraph


class SmokeTests(unittest.TestCase):
    def test_topological_order_and_cycle(self) -> None:
        g = TaskGraph()
        g.add(Task("a", lambda: True))
        g.add(Task("b", lambda: True, deps=("a",)))
        self.assertEqual([t.name for t in g.topological_order()], ["a", "b"])

        cyc = TaskGraph()
        cyc.add(Task("x", lambda: True, deps=("y",)))
        cyc.add(Task("y", lambda: True, deps=("x",)))
        with self.assertRaises(CycleError):
            cyc.topological_order()

    def test_basic_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            calls: list[str] = []
            g = TaskGraph()
            g.add(Task("a", lambda: (calls.append("a"), True)[1]))
            g.add(Task("b", lambda: (calls.append("b"), True)[1], deps=("a",)))
            rep = BuildExecutor(ws, cache=CacheStore(Path(tmp) / "cache")).run(g)
            self.assertTrue(rep.ok)
            self.assertEqual(calls, ["a", "b"])


if __name__ == "__main__":
    unittest.main()
""",
}

HIDDEN_GRADING_TEST = """from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from dagbuild import BuildExecutor, CacheStore, CycleError, Task, TaskGraph, explain_plan
from dagbuild.cli import main as cli_main


class HiddenGradingTests(unittest.TestCase):
    def _make_diamond(self, ws: Path, calls: list[str], fail_on: str | None = None) -> TaskGraph:
        (ws / "seed.txt").write_text("hello", encoding="utf-8")
        (ws / "extra.txt").write_text("world", encoding="utf-8")

        def run_a() -> bool:
            calls.append("a")
            if fail_on == "a":
                return False
            (ws / "a.out").write_text((ws / "seed.txt").read_text() + ":A", encoding="utf-8")
            return True

        def run_b() -> bool:
            calls.append("b")
            if fail_on == "b":
                raise RuntimeError("boom in b")
            (ws / "b.out").write_text((ws / "a.out").read_text() + ":B", encoding="utf-8")
            return True

        def run_c() -> bool:
            calls.append("c")
            (ws / "c.out").write_text(
                (ws / "a.out").read_text() + "+" + (ws / "extra.txt").read_text(), encoding="utf-8"
            )
            return True

        def run_d() -> bool:
            calls.append("d")
            (ws / "d.out").write_text(
                (ws / "b.out").read_text() + "|" + (ws / "c.out").read_text(), encoding="utf-8"
            )
            return True

        g = TaskGraph()
        g.add(Task("a", run_a, inputs=("seed.txt",), outputs=("a.out",), env_keys=("BUILD_MODE",), command_tag="a-v1"))
        g.add(Task("b", run_b, deps=("a",), inputs=("a.out",), outputs=("b.out",), command_tag="b-v1"))
        g.add(Task("c", run_c, deps=("a",), inputs=("a.out", "extra.txt"), outputs=("c.out",), command_tag="c-v1"))
        g.add(Task("d", run_d, deps=("b", "c"), inputs=("b.out", "c.out"), outputs=("d.out",), command_tag="d-v1"))
        return g

    def test_01_diamond_dedup_and_full_cache_hit_restores_deleted_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            cache = CacheStore(Path(tmp) / "cache")
            calls: list[str] = []
            g = self._make_diamond(ws, calls)
            env = {"BUILD_MODE": "release"}

            r1 = BuildExecutor(ws, cache=cache, environ=env).run(g)
            self.assertTrue(r1.ok)
            self.assertEqual(calls.count("a"), 1, "diamond root must execute only once")
            self.assertEqual(set(r1.executed), {"a", "b", "c", "d"})
            self.assertEqual(r1.cached, [])
            expected_d = (ws / "d.out").read_text(encoding="utf-8")

            # Delete all outputs and re-run -> 100% cache hit & outputs restored verbatim!
            for fname in ("a.out", "b.out", "c.out", "d.out"):
                (ws / fname).unlink()
            calls.clear()
            r2 = BuildExecutor(ws, cache=cache, environ=env).run(g)
            self.assertTrue(r2.ok)
            self.assertEqual(calls, [], "full cache hit must not invoke task functions")
            self.assertEqual(set(r2.cached), {"a", "b", "c", "d"})
            self.assertEqual((ws / "d.out").read_text(encoding="utf-8"), expected_d)

    def test_02_content_hash_ignores_mtime_and_invalidates_transitively(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            cache = CacheStore(Path(tmp) / "cache")
            calls: list[str] = []
            g = self._make_diamond(ws, calls)
            env = {"BUILD_MODE": "dev"}

            BuildExecutor(ws, cache=cache, environ=env).run(g)
            # Touch mtime without changing content -> must STILL be a cache hit!
            seed = ws / "seed.txt"
            os.utime(seed, (seed.stat().st_atime + 100, seed.stat().st_mtime + 100))
            calls.clear()
            r_touch = BuildExecutor(ws, cache=cache, environ=env).run(g)
            self.assertEqual(calls, [], "mtime-only change must not invalidate content hash")
            self.assertEqual(set(r_touch.cached), {"a", "b", "c", "d"})

            # Change extra.txt -> only c and d should re-run; a and b stay cached!
            (ws / "extra.txt").write_text("planet", encoding="utf-8")
            calls.clear()
            r_partial = BuildExecutor(ws, cache=cache, environ=env).run(g)
            self.assertTrue(r_partial.ok)
            self.assertEqual(set(r_partial.cached), {"a", "b"})
            self.assertEqual(set(r_partial.executed), {"c", "d"})
            self.assertIn("planet", (ws / "d.out").read_text(encoding="utf-8"))

            # Change BUILD_MODE env -> a and everything downstream must re-run!
            calls.clear()
            r_env = BuildExecutor(ws, cache=cache, environ={"BUILD_MODE": "prod"}).run(g)
            self.assertTrue(r_env.ok)
            self.assertEqual(set(r_env.executed), {"a", "b", "c", "d"})

    def test_03_failed_task_not_cached_and_skips_dependents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            cache = CacheStore(Path(tmp) / "cache")
            calls: list[str] = []
            g_fail = self._make_diamond(ws, calls, fail_on="b")

            r1 = BuildExecutor(ws, cache=cache, environ={"BUILD_MODE": "dev"}).run(g_fail)
            self.assertFalse(r1.ok)
            self.assertIn("b", r1.failed)
            self.assertIn("d", r1.skipped, "dependent of failed task must be skipped")
            self.assertNotIn("d", calls)
            self.assertIn("a", r1.executed)
            self.assertIn("c", r1.executed)

            # Subsequent run with fixed b must NOT treat b as cached, while a & c hit cache!
            calls.clear()
            g_ok = self._make_diamond(ws, calls, fail_on=None)
            r2 = BuildExecutor(ws, cache=cache, environ={"BUILD_MODE": "dev"}).run(g_ok)
            self.assertTrue(r2.ok)
            self.assertEqual(set(r2.cached), {"a", "c"})
            self.assertEqual(set(r2.executed), {"b", "d"})

    def test_04_corrupt_cache_files_miss_safely_without_crashing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            cache_dir = Path(tmp) / "cache"
            cache = CacheStore(cache_dir)
            calls: list[str] = []
            g = self._make_diamond(ws, calls)
            BuildExecutor(ws, cache=cache, environ={"BUILD_MODE": "dev"}).run(g)

            # Corrupt every JSON file and delete artifact payloads inside cache_dir.
            for p in list(cache_dir.rglob("*")):
                if p.is_file():
                    if p.suffix == ".json":
                        p.write_text("{corrupt json!!!", encoding="utf-8")
                    else:
                        p.unlink()

            calls.clear()
            r2 = BuildExecutor(ws, cache=cache, environ={"BUILD_MODE": "dev"}).run(g)
            self.assertTrue(r2.ok)
            self.assertEqual(set(r2.executed), {"a", "b", "c", "d"})

    def test_05_explain_plan_and_cli_dry_run_have_zero_side_effects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            (ws / "input.txt").write_text("abc", encoding="utf-8")
            cache_dir = Path(tmp) / "cache"

            # Dry-run before any build: both tasks must plan "run" with "uncached", no output written.
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["--workspace", str(ws), "--cache-dir", str(cache_dir), "--dry-run"])
            self.assertEqual(rc, 0)
            plan1 = json.loads(buf.getvalue())
            self.assertEqual([p["task"] for p in plan1], ["a", "b"])
            self.assertTrue(all(p["action"] == "run" for p in plan1))
            self.assertFalse((ws / "mid.txt").exists(), "--dry-run must not execute tasks")
            self.assertFalse((ws / "out.txt").exists())

            # Real run populates cache.
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["--workspace", str(ws), "--cache-dir", str(cache_dir)])
            self.assertEqual(rc2, 0)
            self.assertEqual((ws / "out.txt").read_text(encoding="utf-8"), "BUILT:ABC")

            # Dry-run now reports "hit" + "cached" for both.
            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                rc3 = cli_main(["--workspace", str(ws), "--cache-dir", str(cache_dir), "--dry-run"])
            self.assertEqual(rc3, 0)
            plan2 = json.loads(buf3.getvalue())
            self.assertEqual([(p["task"], p["action"], p["reason"]) for p in plan2], [("a", "hit", "cached"), ("b", "hit", "cached")])

            # Mutate input.txt -> dry-run reports "input_changed" for a and "dep_changed" for b, without rewriting out.txt!
            (ws / "input.txt").write_text("xyz", encoding="utf-8")
            buf4 = io.StringIO()
            with redirect_stdout(buf4):
                rc4 = cli_main(["--workspace", str(ws), "--cache-dir", str(cache_dir), "--dry-run"])
            self.assertEqual(rc4, 0)
            plan3 = json.loads(buf4.getvalue())
            self.assertEqual(plan3[0]["action"], "run")
            self.assertEqual(plan3[0]["reason"], "input_changed")
            self.assertEqual(plan3[1]["action"], "run")
            self.assertIn(plan3[1]["reason"], ("dep_changed", "input_changed"))
            self.assertEqual((ws / "out.txt").read_text(encoding="utf-8"), "BUILT:ABC")


if __name__ == "__main__":
    unittest.main()
"""


def prepare(dst_dir: Path) -> Path:
    workspace = dst_dir / "dagbuild"
    for rel, content in FILES.items():
        p = workspace / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return workspace


def verify(workspace: Path, _target_dir: Path) -> tuple[bool, str]:
    hidden_path = workspace / "tests" / "test_hidden_grading.py"
    hidden_path.parent.mkdir(parents=True, exist_ok=True)
    hidden_path.write_text(HIDDEN_GRADING_TEST, encoding="utf-8")
    try:
        res = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return False, "python unittest verification timed out"
    if res.returncode != 0:
        tail = (res.stdout + "\n" + res.stderr).strip().splitlines()[-8:]
        return False, "tests failed: " + " | ".join(tail)[:220]
    if "test_05_explain_plan_and_cli_dry_run_have_zero_side_effects" not in (res.stdout + res.stderr):
        return False, "hidden grading suite did not execute"
    return True, "pass (smoke + 5/5 hidden grading tests)"
