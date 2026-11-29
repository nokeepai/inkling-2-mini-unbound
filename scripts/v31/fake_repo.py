"""Deterministic mock repository, tools and tasks for the long agent session test (long_session.py).

The repo is a small Python project assembled from the lab's agent task modules:
  app/<name>.py         24 working modules (agent_train_tasks/*/module.py) + 15 (agent_hard_tasks/*/fixed.py)
  tests/test_<name>.py  their test scripts (plain asserts; run as `python -I tests/test_<name>.py`)
  data/*.csv, logs/*.log generated, seeded, so long prefills have realistic non-code tool output too
A task replaces one module: a fix task puts agent_hard_tasks/<t>/buggy.py there (3 interacting bugs), a feature
task stubs one function with NotImplementedError. Solved = that module's test script exits 0.

Tools (same schemas in native and text mode): list_files, read_file, grep, run_tests, edit_file. Every output is a
pure function of the repo state, so the same calls give the same results in every run.
"""
from __future__ import annotations

import ast
import json
import random
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TINKER = Path(__file__).resolve().parent.parent / "tinker"
HARD, TRAIN = TINKER / "agent_hard_tasks", TINKER / "agent_train_tasks"
WORKSPACE = "/workspace"
MAX_READ_LINES, MAX_HITS, MAX_LIST = 400, 60, 400
TEST_TIMEOUT = 10
Rec = dict[str, Any]

TOOLS: list[Rec] = [
    {"type": "function", "function": {
        "name": "list_files", "description": "List files under a directory of the repository (recursive).",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Directory relative to the repo root; default '.'"}}}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a text file with line numbers. Optionally a line range.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "grep", "description": "Search files for a regular expression; returns path:line: text.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string"}, "path": {"type": "string", "description": "file or directory; default '.'"}},
            "required": ["pattern"]}}},
    {"type": "function", "function": {
        "name": "run_tests", "description": "Run one test script (e.g. tests/test_foo.py) or, with no path, all of them.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "edit_file",
        "description": "Replace one exact, unique occurrence of old_string with new_string in a file. "
                       "An empty old_string creates a new file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}},
            "required": ["path", "old_string", "new_string"]}}},
]

# ---------------------------------------------------------------- repo


def module_name(task_dir: Path) -> str:
    return task_dir.name.split("_", 1)[1]


def test_script(src: str, name: str) -> str:
    """The task test script, importing from app/<name>.py with the repo root on sys.path."""
    src = src.replace("os.path.dirname(os.path.abspath(__file__))",
                      "os.path.dirname(os.path.dirname(os.path.abspath(__file__)))", 1)
    return src.replace("from solution import *", f"from app.{name} import *", 1)


def descriptions() -> dict[str, str]:
    out = {}
    for d in sorted(HARD.glob("t[0-9][0-9]_*")) + sorted(TRAIN.glob("m[0-9][0-9]_*")):
        out[module_name(d)] = json.loads((d / "meta.json").read_text())["description"]
    return out


def csv_file(name: str) -> str:
    rng = random.Random(name)
    stores = ["north", "south", "harbour", "airport", "old_town", "campus"]
    lines = ["date,store,sku,units,unit_price_cents,discount_cents"]
    for i in range(120):
        lines.append(f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d},{rng.choice(stores)},"
                     f"SKU{rng.randint(1000, 1099)},{rng.randint(1, 40)},{rng.randint(99, 4999)},"
                     f"{rng.choice([0, 0, 0, 50, 100, 250])}")
    return "\n".join(lines) + "\n"


def log_file(name: str) -> str:
    rng = random.Random(name)
    paths = ["/api/cart", "/api/orders", "/api/inventory", "/api/reports/daily", "/health", "/api/users/me"]
    out = []
    for i in range(110):
        status = rng.choice([200] * 12 + [201, 204, 304, 400, 404, 500])
        out.append(f"2026-10-{rng.randint(1, 30):02d}T{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:"
                   f"{rng.randint(0, 59):02d}Z INFO http method={rng.choice(['GET', 'GET', 'POST', 'PUT'])} "
                   f"path={rng.choice(paths)} status={status} ms={rng.randint(2, 900)} "
                   f"req={rng.randrange(16**8):08x}")
    return "\n".join(out) + "\n"


def base_files() -> dict[str, str]:
    files: dict[str, str] = {"app/__init__.py": ""}
    for d in sorted(HARD.glob("t[0-9][0-9]_*")):
        n = module_name(d)
        files[f"app/{n}.py"] = (d / "fixed.py").read_text()
        files[f"tests/test_{n}.py"] = test_script((d / "tests.py").read_text(), n)
    for d in sorted(TRAIN.glob("m[0-9][0-9]_*")):
        n = module_name(d)
        files[f"app/{n}.py"] = (d / "module.py").read_text()
        files[f"tests/test_{n}.py"] = test_script((d / "tests.py").read_text(), n)
    desc = descriptions()
    files["README.md"] = ("# shopkit\n\nUtility modules for a small retail back office. Each module in `app/` has a "
                          "test script in `tests/` (run `python tests/test_<name>.py`).\n\n## Modules\n\n"
                          + "".join(f"- `app/{n}.py`: {desc[n]}\n" for n in sorted(desc)))
    for y, m in [(2025, k) for k in range(1, 13)] + [(2026, k) for k in range(1, 13)]:
        files[f"data/sales_{y}_{m:02d}.csv"] = csv_file(f"sales_{y}_{m:02d}")
    for day in range(1, 31):
        files[f"logs/api-2026-10-{day:02d}.log"] = log_file(f"api-{day}")
    return files

# ---------------------------------------------------------------- tasks


@dataclass(frozen=True)
class Task:
    name: str
    kind: str          # fix | feature
    module: str
    source: str        # the module text the session starts from
    prompt: str


def stub_function(src: str, test_src: str) -> tuple[str, str] | None:
    """Stub the longest top-level function or method whose name the tests use. Returns (new_src, qualname)."""
    tree = ast.parse(src)
    cands = []
    for node in tree.body:
        defs = [(node, node.name)] if isinstance(node, ast.FunctionDef) else \
            [(f, f"{node.name}.{f.name}") for f in node.body if isinstance(f, ast.FunctionDef)] \
            if isinstance(node, ast.ClassDef) else []
        for f, qual in defs:
            if not f.name.startswith("_") and re.search(rf"\b{f.name}\b", test_src) and len(f.body) >= 3:
                cands.append((f.end_lineno - f.lineno, f, qual))
    if not cands:
        return None
    _, f, qual = max(cands, key=lambda c: (c[0], c[2]))
    lines = src.splitlines(keepends=True)
    first = f.body[0]
    keep_doc = isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) \
        and isinstance(first.value.value, str)
    body_start = (f.body[1] if keep_doc else first).lineno - 1
    indent = re.match(r"\s*", lines[body_start]).group(0)
    stub = f"{indent}raise NotImplementedError(\"TODO: implement {qual}\")\n"
    return "".join(lines[:body_start]) + stub + "".join(lines[f.end_lineno:]), qual


FIX_TASKS = ("t01", "t02", "t04", "t05", "t06", "t09", "t11", "t12")
FEATURE_MODULES = ("m02", "m05", "m10", "m17")


def fix_prompt(n: str, desc: str) -> str:
    return (f"New task. `python tests/test_{n}.py` is failing. `app/{n}.py` is {desc[0].lower() + desc[1:]} "
            f"Find the bugs in `app/{n}.py` and fix them with edit_file. Don't modify the tests. Run the tests "
            "until they pass, then tell me briefly what was wrong.")


def feature_prompt(n: str, qual: str) -> str:
    return (f"New task. `{qual}` in `app/{n}.py` is not implemented yet (it raises NotImplementedError). "
            f"Implement it so that `tests/test_{n}.py` passes, following the style of the rest of the module. "
            "Don't modify the tests. Run the tests to confirm, then summarise the change.")


def tasks() -> list[Task]:
    desc = descriptions()
    out = []
    for tid in FIX_TASKS:
        d = next(HARD.glob(f"{tid}_*"))
        n = module_name(d)
        out.append(Task(f"fix_{n}", "fix", n, (d / "buggy.py").read_text(), fix_prompt(n, desc[n])))
    for mid in FEATURE_MODULES:
        d = next(TRAIN.glob(f"{mid}_*"))
        n = module_name(d)
        stub = stub_function((d / "module.py").read_text(), (d / "tests.py").read_text())
        if stub is None:
            raise SystemExit(f"{d.name}: no function to stub")
        out.append(Task(f"feat_{n}", "feature", n, stub[0], feature_prompt(n, stub[1])))
    return out

# ---------------------------------------------------------------- tool execution


@dataclass
class Repo:
    files: dict[str, str] = field(default_factory=dict)

    @classmethod
    def for_task(cls, task: Task) -> "Repo":
        files = base_files()
        files[f"app/{task.module}.py"] = task.source
        return cls(files)

    def norm(self, path: str | None) -> str:
        p = (path or ".").strip()
        p = p[len(WORKSPACE):] if p.startswith(WORKSPACE) else p
        p = re.sub(r"^(\./)+", "", p.lstrip("/")).rstrip("/")
        return "." if p in ("", ".") else p

    def under(self, path: str) -> list[str]:
        p = self.norm(path)
        return sorted(f for f in self.files if p == "." or f == p or f.startswith(p + "/"))

    def call(self, name: str, args: Rec) -> str:
        fn = {"list_files": self.list_files, "read_file": self.read_file, "grep": self.grep,
              "run_tests": self.run_tests, "edit_file": self.edit_file}.get(name)
        if fn is None:
            return f"Error: unknown tool {name!r}. Available: list_files, read_file, grep, run_tests, edit_file."
        try:
            return fn(**args)
        except TypeError as e:
            return f"Error: bad arguments for {name}: {e}"

    def list_files(self, path: str = ".") -> str:
        hits = self.under(path)
        if not hits:
            return f"Error: no such directory: {path}"
        more = f"\n... {len(hits) - MAX_LIST} more" if len(hits) > MAX_LIST else ""
        return "\n".join(hits[:MAX_LIST]) + more

    def read_file(self, path: str, start_line: int | None = None, end_line: int | None = None) -> str:
        p = self.norm(path)
        if p not in self.files:
            return f"Error: file not found: {path}"
        lines = self.files[p].splitlines()
        a = max(1, int(start_line or 1))
        b = min(len(lines), int(end_line or len(lines)), a + MAX_READ_LINES - 1)
        body = "\n".join(f"{i:6d}\t{lines[i - 1]}" for i in range(a, b + 1))
        tail = f"\n... ({len(lines) - b} more lines; use start_line)" if b < len(lines) else ""
        return body + tail if lines else "(empty file)"

    def grep(self, pattern: str, path: str = ".") -> str:
        try:
            rx = re.compile(pattern)
        except re.error as e:
            return f"Error: bad regex: {e}"
        hits = [f"{f}:{i}: {line.strip()[:200]}" for f in self.under(path)
                for i, line in enumerate(self.files[f].splitlines(), 1) if rx.search(line)]
        if not hits:
            return "No matches."
        more = f"\n... {len(hits) - MAX_HITS} more matches" if len(hits) > MAX_HITS else ""
        return "\n".join(hits[:MAX_HITS]) + more

    def edit_file(self, path: str, old_string: str, new_string: str) -> str:
        p = self.norm(path)
        if p not in self.files:
            if old_string == "":
                self.files[p] = new_string
                return f"Created {p}."
            return f"Error: file not found: {path}"
        n = self.files[p].count(old_string) if old_string else 0
        if n != 1:
            return f"Error: old_string found {n} times in {p}; it must match exactly once."
        self.files[p] = self.files[p].replace(old_string, new_string, 1)
        return f"Edited {p}: replaced {len(old_string.splitlines()) or 1} line(s) with {len(new_string.splitlines()) or 1}."

    def run_tests(self, path: str | None = None) -> str:
        targets = [self.norm(path)] if path else [f for f in self.files if f.startswith("tests/test_")]
        missing = [t for t in targets if t not in self.files]
        if missing:
            return f"Error: no such test file: {missing[0]}"
        with tempfile.TemporaryDirectory() as d:
            for f, text in self.files.items():
                if f.endswith(".py"):
                    (Path(d) / f).parent.mkdir(parents=True, exist_ok=True)
                    (Path(d) / f).write_text(text)
            results = [self._run_one(d, t) for t in sorted(targets)]
        failed = [r for r in results if not r[1]]
        lines = [f"{'PASS' if ok else 'FAIL'} {t}" for t, ok, _ in results]
        detail = "".join(f"\n\n--- {t} ---\n{out}" for t, _, out in failed[:3])
        return "\n".join(lines) + f"\n\n{len(results) - len(failed)} passed, {len(failed)} failed" + detail

    @staticmethod
    def _run_one(root: str, test: str) -> tuple[str, bool, str]:
        try:
            res = subprocess.run([sys.executable, "-I", test], cwd=root, capture_output=True, text=True,
                                 timeout=TEST_TIMEOUT)
        except subprocess.TimeoutExpired:
            return test, False, f"Timed out after {TEST_TIMEOUT} seconds (possible infinite loop)."
        out = (res.stdout + res.stderr).replace(root, WORKSPACE).strip()
        return test, res.returncode == 0, "\n".join(out.splitlines()[-25:])

    def solved(self, task: Task) -> bool:
        return self.run_tests(f"tests/test_{task.module}.py").startswith("PASS")


def self_check() -> None:
    """Every task fails at the start and passes with the reference module (fix: fixed.py; feature: module.py)."""
    for t in tasks():
        r = Repo.for_task(t)
        assert not r.solved(t), f"{t.name}: passes before any change"
        ref = next(HARD.glob("t*_" + t.module)) / "fixed.py" if t.kind == "fix" else \
            next(TRAIN.glob("m*_" + t.module)) / "module.py"
        r.files[f"app/{t.module}.py"] = ref.read_text()
        assert r.solved(t), f"{t.name}: reference does not pass"
    allr = Repo(base_files()).run_tests()
    assert "0 failed" in allr, allr[-500:]
    print(f"fake_repo self-check passed: {len(tasks())} tasks fail at start and pass with the reference; "
          f"all {allr.count('PASS ')} test scripts pass on the clean repo")


if __name__ == "__main__":
    self_check()
