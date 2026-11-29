"""Realistic earlier turns for the long agent session test: a user has already asked the agent about other parts of
the repo (explain a module, check its tests, find usages, summarise a data file or a log), and the agent answered with
real tool calls on the same mock repo. Turns are added until the history reaches the target size (about 4 characters
per token was the brief's estimate; Inkling's tokenizer gives about 2.25 on this content, numbered code lines and
CSV/log digits being token-dense, so that measured ratio is the default), then the live task's user message goes last.

No call is repeated inside a prefill (that would teach repetition), and the prefill never touches the task's module.
Native mode: OpenAI `tools` + assistant `tool_calls` + `tool` messages (arguments as JSON strings; vLLM parses them
into the objects the Inkling chat template requires). Text mode: tools described in the system prompt, calls as a
```tool_call fenced JSON block in the assistant text, results as user messages (Tinker's proxy takes only
system/user/assistant).
"""
from __future__ import annotations

import ast
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterator

import fake_repo as F

Rec = dict[str, Any]
# Measured with out/final/configs/tokenizer.json on these histories: 2.22-2.50 chars/token from 15k to 120k
# tokens (2.25 at 30k-120k). --chars-per-token 4 gives the brief's rough estimate instead (about 1.8x more real tokens).
CHARS_PER_TOKEN = 2.25

SYSTEM_NATIVE = (
    "You are a coding agent working in a Python repository mounted at /workspace. Use the tools to inspect files, "
    "search, run the test scripts and edit code. Make small, targeted edits with edit_file, run the relevant tests "
    "after changing code, and when the request is done reply with a short summary and no tool call.")
SYSTEM_TEXT = SYSTEM_NATIVE + (
    "\n\nTools are called by writing exactly one fenced block like this at the end of your reply:\n"
    "```tool_call\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"app/example.py\"}}\n```\n"
    "The result comes back in the next message. Reply without a tool_call block when you are done.\n\n"
    "Available tools (JSON Schema):\n")


@dataclass(frozen=True)
class Step:
    pre: str          # assistant text before the call
    name: str
    args: Rec


@dataclass(frozen=True)
class Episode:
    user: str
    steps: tuple[Step, ...]
    final: str        # assistant's closing text; may use {out0}, {out1}... facts computed from tool output


def system_prompt(tool_mode: str) -> str:
    if tool_mode == "native":
        return SYSTEM_NATIVE
    return SYSTEM_TEXT + json.dumps([t["function"] for t in F.TOOLS], indent=1)


def text_call(name: str, args: Rec) -> str:
    return "```tool_call\n" + json.dumps({"name": name, "arguments": args}) + "\n```"


def text_result(name: str, output: str) -> str:
    return f"Tool result ({name}):\n{output}"

# ---------------------------------------------------------------- facts for the scripted summaries


def module_facts(src: str) -> Rec:
    tree = ast.parse(src)
    classes = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
    funcs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    methods = [f"{c.name}.{m.name}" for c in tree.body if isinstance(c, ast.ClassDef)
               for m in c.body if isinstance(m, ast.FunctionDef) and not m.name.startswith("__")]
    doc = (ast.get_docstring(tree) or "").strip().splitlines()
    return {"classes": classes, "funcs": funcs, "methods": methods, "doc": doc[0] if doc else "",
            "lines": len(src.splitlines())}


def names(xs: list[str], n: int = 6) -> str:
    xs = [f"`{x}`" for x in xs[:n]]
    return ", ".join(xs) if xs else "nothing public"


def explain_text(path: str, facts: Rec, desc: str) -> str:
    parts = [f"`{path}` ({facts['lines']} lines) is {desc[0].lower() + desc[1:]}"]
    if facts["classes"]:
        parts.append(f"It defines the class(es) {names(facts['classes'])} with methods {names(facts['methods'], 8)}.")
    if facts["funcs"]:
        parts.append(f"Top-level helpers: {names(facts['funcs'], 8)}.")
    parts.append("State lives on the instances and the helpers are pure, so it is easy to test in isolation.")
    return " ".join(parts)


def csv_facts(text: str) -> str:
    rows = [r.split(",") for r in text.strip().splitlines()[1:]]
    units = sum(int(r[3]) for r in rows)
    gross = sum(int(r[3]) * int(r[4]) for r in rows)
    disc = sum(int(r[5]) for r in rows)
    store = Counter(r[1] for r in rows).most_common(1)[0][0]
    return (f"{len(rows)} rows. Total units {units:,}; gross revenue ${gross / 100:,.2f}; discounts "
            f"${disc / 100:,.2f}. The store with the most lines is `{store}`.")


def log_facts(text: str) -> str:
    errs = re.findall(r"path=(\S+) status=5\d\d", text)
    slow = sum(int(m) > 500 for m in re.findall(r"ms=(\d+)", text))
    top = Counter(errs).most_common(1)
    where = f", most on `{top[0][0]}`" if top else ""
    return f"{len(errs)} server errors (5xx){where}, and {slow} requests slower than 500 ms."

# ---------------------------------------------------------------- episode generators


def episodes(repo: F.Repo, task: F.Task, rng: random.Random) -> Iterator[Episode]:
    desc = F.descriptions()
    mods = sorted(m for m in desc if m != task.module)
    rng.shuffle(mods)
    data = sorted(f for f in repo.files if f.startswith(("data/", "logs/")))
    rng.shuffle(data)
    yield Episode("Before we start on anything, give me a quick tour of the repo layout.",
                  (Step("I'll list the files first.", "list_files", {"path": "."}),
                   Step("", "read_file", {"path": "README.md"})),
                  "The repo is `shopkit`: modules in `app/`, one test script per module in `tests/`, monthly sales "
                  "exports in `data/` and API logs in `logs/`. Each test script runs standalone with plain asserts.")
    di = 0
    for i, m in enumerate(mods):
        yield explain_episode(repo, m, desc[m], rng)
        yield tests_episode(repo, m, rng)
        if i % 2 == 0:
            g = grep_episode(repo, m, rng)
            if g:
                yield g
        for _ in range(2):
            if di < len(data):
                yield data_episode(data[di], rng)
                di += 1
    while di < len(data):
        yield data_episode(data[di], rng)
        di += 1


ASK_EXPLAIN = ["Can you explain how `{p}` works?", "What does `{p}` do? Keep it short.",
               "I'm new to this code. Walk me through `{p}`.", "Summarise `{p}` for me."]
ASK_TESTS = ["Do the tests for `{m}` pass right now?", "Run the `{m}` tests and tell me what they cover.",
             "Is `{m}` covered by tests? Check they pass."]
PRE = ["", "Let me read it.", "I'll open the file.", "Reading the module first."]


def explain_episode(repo: F.Repo, m: str, desc: str, rng: random.Random) -> Episode:
    p = f"app/{m}.py"
    return Episode(rng.choice(ASK_EXPLAIN).format(p=p), (Step(rng.choice(PRE), "read_file", {"path": p}),),
                   explain_text(p, module_facts(repo.files[p]), desc))


def tests_episode(repo: F.Repo, m: str, rng: random.Random) -> Episode:
    t = f"tests/test_{m}.py"
    n_asserts = repo.files[t].count("assert ")
    return Episode(rng.choice(ASK_TESTS).format(m=m),
                   (Step("", "run_tests", {"path": t}), Step("They pass; let me see what they check.", "read_file", {"path": t})),
                   f"`{t}` passes. It has {n_asserts} asserts exercising the public API of `app/{m}.py`, including "
                   "edge cases such as empty inputs and invalid arguments.")


def grep_episode(repo: F.Repo, m: str, rng: random.Random) -> Episode | None:
    facts = module_facts(repo.files[f"app/{m}.py"])
    pool = facts["funcs"] + [x.split(".")[1] for x in facts["methods"]]
    if not pool:
        return None
    name = rng.choice(pool)
    hits = repo.grep(rf"\b{name}\b", ".")
    n = 0 if hits == "No matches." else len(hits.splitlines())
    return Episode(f"Where is `{name}` used across the codebase?",
                   (Step("I'll search for it.", "grep", {"pattern": rf"\b{name}\b"}),),
                   f"`{name}` appears on {n} line(s): its definition in `app/{m}.py` and its uses in "
                   f"`tests/test_{m}.py`. Nothing else in the repo depends on it, so changing it is low-risk.")


def data_episode(path: str, rng: random.Random) -> Episode:
    if path.startswith("data/"):
        return Episode(f"What's in `{path}`? Give me the totals.", (Step(rng.choice(PRE), "read_file", {"path": path}),),
                       f"`{path}`: {{facts}}")
    return Episode(f"Anything unusual in `{path}`?", (Step("", "read_file", {"path": path}),), f"In `{path}`: {{facts}}")

# ---------------------------------------------------------------- rendering


@dataclass
class History:
    messages: list[Rec]
    chars: int
    turns: int
    calls: int
    chars_per_token: float = CHARS_PER_TOKEN

    @property
    def est_tokens(self) -> int:
        return int(self.chars / self.chars_per_token)


def message_chars(m: Rec) -> int:
    n = len(m.get("content") or "")
    for tc in m.get("tool_calls") or []:
        n += len(tc["function"]["name"]) + len(tc["function"]["arguments"])
    return n


def tools_chars(tool_mode: str) -> int:
    return len(json.dumps(F.TOOLS)) if tool_mode == "native" else 0


def render_episode(ep: Episode, repo: F.Repo, tool_mode: str, call_no: int) -> tuple[list[Rec], int]:
    msgs: list[Rec] = [{"role": "user", "content": ep.user}]
    outs = []
    for st in ep.steps:
        out = repo.call(st.name, st.args)
        outs.append(out)
        if tool_mode == "native":
            cid = f"call_{call_no:05d}"
            msgs.append({"role": "assistant", "content": st.pre, "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": st.name, "arguments": json.dumps(st.args)}}]})
            msgs.append({"role": "tool", "tool_call_id": cid, "name": st.name, "content": out})
        else:
            msgs.append({"role": "assistant", "content": (st.pre + "\n\n" if st.pre else "") + text_call(st.name, st.args)})
            msgs.append({"role": "user", "content": text_result(st.name, out)})
        call_no += 1
    final = ep.final
    if "{facts}" in final:
        text = repo.files[ep.steps[0].args["path"]]
        final = final.replace("{facts}", csv_facts(text) if ep.steps[0].args["path"].startswith("data/") else log_facts(text))
    msgs.append({"role": "assistant", "content": final})
    return msgs, call_no


def build(task: F.Task, prefill_tokens: int, tool_mode: str, chars_per_token: float = CHARS_PER_TOKEN) -> History:
    """System prompt + earlier episodes up to ~prefill_tokens (chars / chars_per_token) + the task's user message."""
    repo = F.Repo.for_task(task)
    rng = random.Random(f"v31-prefill-{task.name}")
    msgs: list[Rec] = [{"role": "system", "content": system_prompt(tool_mode)}]
    target = prefill_tokens * chars_per_token
    chars = tools_chars(tool_mode) + message_chars(msgs[0]) + len(task.prompt)
    seen: set[tuple[str, str]] = set()
    call_no, turns = 0, 0
    for ep in episodes(repo, task, rng):
        if chars >= target:
            break
        sigs = {(s.name, json.dumps(s.args, sort_keys=True)) for s in ep.steps}
        if sigs & seen:
            continue
        seen |= sigs
        new, call_no = render_episode(ep, repo, tool_mode, call_no)
        msgs += new
        chars += sum(message_chars(m) for m in new)
        turns += 1
    msgs.append({"role": "user", "content": task.prompt})
    return History(messages=msgs, chars=chars, turns=turns, calls=call_no, chars_per_token=chars_per_token)
