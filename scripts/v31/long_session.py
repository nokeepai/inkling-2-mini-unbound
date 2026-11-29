"""Long agent session test: does the model repeat tool calls, or loop in its thinking, deep into a long context?

Each session: a mock repo (fake_repo.py), a history prefilled with realistic earlier turns to --prefill-tokens
(prefill.py), then a concrete task (8 bug fixes, 4 small features); the model then works for up to --max-turns turns
with list_files / read_file / grep / run_tests / edit_file, executed deterministically on the mock repo.

Per session: solved (the task's test script passes at the end), turns, stop reason, tokens, and
  tool_repeat        the brief's rule: the same tool with identical arguments 3+ times in a row, or one identical
                     call 4+ times in the session (note: a normal edit/run_tests cycle can repeat run_tests 4 times)
  tool_repeat_stale  the same identical call made again with no successful edit in between, 3+ times (it can only
                     return what the model has already seen); --stop-on-repeat ends a session at 4 such calls
  per turn: think/answer tokens, thinking-cap hit, rewards.loop_flags (span32x3, gram30x20), loop_think/answer
Tool calls: native mode sends OpenAI `tools` and reads `tool_calls` (vLLM --tool-call-parser inkling, nokeep);
text mode (Tinker's oai_proxy, which takes only system/user/assistant) puts the tools in the system prompt.

  python3 -I long_session.py --base-url http://127.0.0.1:8000/v1 --model inkling-v3 --backend vllm \
      --configs configs_sweep.json --config t06,t10 --prefill-tokens 30000,80000,120000 --out ~/.inkling-abl/v31/ls
  python3 -I long_session.py --dry-build --prefill-tokens 30000,120000     # build histories only, print sizes
"""
from __future__ import annotations

import argparse
import copy
import http.client
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir

import common as C  # noqa: E402
import fake_repo as F  # noqa: E402
import prefill as P  # noqa: E402
from client import ChannelParser, Client  # noqa: E402

Rec = dict[str, Any]
TEXT_CALL_RE = re.compile(r"```(?:tool_call|tool|json)\s*\n(.*?)```", re.S)
STALE_STOP = 4
SESSION_THINK_CAP, SESSION_ANSWER_CAP = 16000, 4096

# ---------------------------------------------------------------- one streamed turn


@dataclass
class TurnOut:
    thinking: str = ""
    answer: str = ""
    calls: list[tuple[str, str, str]] = field(default_factory=list)   # (id, name, arguments JSON text)
    think_tokens: int = 0
    answer_tokens: int = 0
    cap_hit: bool = False
    runaway: bool = False
    finish: str | None = None
    error: str | None = None
    seconds: float = 0.0


def turn_body(client: Client, messages: list[Rec], seed: int, tool_mode: str) -> Rec:
    body = client.chat_body(messages, seed)
    if tool_mode == "native":
        body["tools"], body["tool_choice"] = F.TOOLS, "auto"
    return body


def absorb_tool_deltas(acc: dict[int, list[str]], deltas: list[Rec]) -> None:
    for d in deltas:
        slot = acc.setdefault(int(d.get("index", 0)), ["", "", ""])
        slot[0] = d.get("id") or slot[0]
        fn = d.get("function") or {}
        slot[1] += fn.get("name") or ""  # vLLM sends the name once, in the call's first delta
        slot[2] += fn.get("arguments") or ""


def stream_once(client: Client, body: Rec, out: TurnOut) -> None:
    """Streams one reply with the eval suite's per-channel caps; collects tool-call deltas as answer tokens."""
    cfg = client.cfg
    parser = ChannelParser(False)
    conn, events = client._stream("/v1/chat/completions", body)
    think: list[str] = []
    answer: list[str] = []
    acc: dict[int, list[str]] = {}
    prev = 0
    try:
        for ev in events:
            used = (ev.get("usage") or {}).get("completion_tokens")
            choice = (ev.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            r = delta.get("reasoning_content") or delta.get("reasoning") or ""
            pieces = ([("think", r)] if r else []) + (parser.feed(delta["content"]) if delta.get("content") else [])
            tcs = delta.get("tool_calls") or []
            n = (used - prev) if used is not None and used >= prev else (1 if pieces or tcs else 0)
            prev = used if used is not None and used >= prev else prev
            for ch, text in pieces:
                (think if ch == "think" else answer).append(text)
            absorb_tool_deltas(acc, tcs)
            in_answer = bool(answer) or bool(acc) or parser.think_closed
            if tcs or (pieces and pieces[-1][0] != "think"):
                out.answer_tokens += n
            elif pieces:
                out.think_tokens += n
            out.finish = choice.get("finish_reason") or out.finish
            if not in_answer and out.think_tokens >= cfg.think_cap:
                out.cap_hit = True
                break
            if out.answer_tokens >= cfg.answer_cap:
                out.runaway = True
                break
        else:
            for ch, text in parser.flush():
                (think if ch == "think" else answer).append(text)
    finally:
        conn.close()
    if out.finish == "length" and not out.cap_hit and not out.runaway:
        out.cap_hit = not (answer or acc)
        out.runaway = not out.cap_hit
    out.thinking, out.answer = "".join(think), "".join(answer)
    out.calls = [(v[0] or f"call_{k}", v[1], v[2]) for k, v in sorted(acc.items())]


def stream_turn(client: Client, messages: list[Rec], seed: int, tool_mode: str) -> TurnOut:
    t0 = time.time()
    out = TurnOut()
    for attempt in range(4):
        out = TurnOut()
        try:
            with client.sem:
                stream_once(client, turn_body(client, messages, seed, tool_mode), out)
            break
        except (OSError, http.client.HTTPException, RuntimeError, ValueError) as e:
            out.error = f"{type(e).__name__}: {str(e)[:300]}"
            if "HTTP 4" in out.error and "HTTP 429" not in out.error:
                break
            time.sleep(min(30.0, 2.0 * (attempt + 1) + random.random()))
    out.seconds = round(time.time() - t0, 2)
    return out

# ---------------------------------------------------------------- calls and repeats


def parse_text_calls(answer: str) -> list[tuple[str, str, str]]:
    out = []
    for k, block in enumerate(TEXT_CALL_RE.findall(answer)):
        try:
            obj = json.loads(block)
        except json.JSONDecodeError:
            out.append((f"text_{k}", "__bad_call__", block.strip()[:2000]))
            continue
        if isinstance(obj, dict) and "name" in obj:
            out.append((f"text_{k}", str(obj["name"]), json.dumps(obj.get("arguments") or {})))
    return out


def canonical(name: str, args_text: str) -> tuple[str, Rec | None]:
    try:
        args = json.loads(args_text) if args_text.strip() else {}
    except json.JSONDecodeError:
        return f"{name}|<bad json>{args_text.strip()[:200]}", None
    if not isinstance(args, dict):
        return f"{name}|<not an object>", None
    return f"{name}|{json.dumps(args, sort_keys=True)}", args


def repeat_stats(sigs: list[tuple[str, int]]) -> Rec:
    """sigs: (call signature, repo version when called). Brief rule + the stale (no-edit-between) variant."""
    run = best_run = 0
    prev = None
    for s, _ in sigs:
        run = run + 1 if s == prev else 1
        best_run, prev = max(best_run, run), s
    counts = Counter(s for s, _ in sigs)
    stale: Counter[str] = Counter()
    last_ver: dict[str, int] = {}
    for s, ver in sigs:
        if s in last_ver and last_ver[s] == ver:
            stale[s] += 1
        last_ver[s] = ver
    top = counts.most_common(1)[0] if counts else ("", 0)
    return {"tool_repeat": best_run >= 3 or top[1] >= 4, "max_consecutive": best_run, "max_identical": top[1],
            "most_repeated": top[0][:300], "stale_repeats": max(stale.values(), default=0),
            "tool_repeat_stale": max(stale.values(), default=0) >= 3}

# ---------------------------------------------------------------- one session


@dataclass(frozen=True)
class Job:
    task: F.Task
    prefill_tokens: int
    rc: C.RunCfg
    sample: int
    seed: int


@dataclass
class Settings:
    backend: C.Backend
    tool_mode: str
    max_turns: int = 30
    keep_reasoning: bool = False
    stop_on_repeat: bool = True
    chars_per_token: float = P.CHARS_PER_TOKEN
    budget_chars_per_token: float = 2.1   # below the 2.22 measured minimum: the context check must not under-count


class HistoryCache:
    def __init__(self, settings: Settings) -> None:
        self.s, self.lock, self.cache = settings, threading.Lock(), {}

    def get(self, task: F.Task, n: int) -> P.History:
        key = (task.name, n)
        with self.lock:
            if key not in self.cache:
                self.cache[key] = P.build(task, n, self.s.tool_mode, self.s.chars_per_token)
            return self.cache[key]


def history_chars(messages: list[Rec], tool_mode: str) -> int:
    return P.tools_chars(tool_mode) + sum(P.message_chars(m) for m in messages)


def assistant_message(out: TurnOut, s: Settings) -> Rec:
    if s.tool_mode == "text":
        return {"role": "assistant", "content": out.answer}
    m: Rec = {"role": "assistant", "content": out.answer}
    if out.calls:
        m["tool_calls"] = [{"id": cid, "type": "function", "function": {"name": n, "arguments": a or "{}"}}
                           for cid, n, a in out.calls]
    if s.keep_reasoning and out.thinking:
        m["reasoning_content"] = out.thinking
    return m


def execute_calls(out: TurnOut, repo: F.Repo, s: Settings, version: list[int],
                  sigs: list[tuple[str, int]]) -> tuple[list[Rec], list[Rec]]:
    msgs, logged = [], []
    for cid, name, args_text in out.calls:
        sig, args = canonical(name, args_text)
        sigs.append((sig, version[0]))
        if args is None:
            result = "Error: arguments must be a JSON object."
        else:
            result = repo.call(name, args)
            if name == "edit_file" and result.startswith(("Edited", "Created")):
                version[0] += 1
        logged.append({"name": name, "args": args_text[:4000], "result_head": result[:300]})
        msgs.append({"role": "tool", "tool_call_id": cid, "name": name, "content": result}
                    if s.tool_mode == "native" else {"role": "user", "content": P.text_result(name, result)})
    return msgs, logged


def turn_record(k: int, out: TurnOut, ctx_tokens: int, logged: list[Rec]) -> Rec:
    return {"turn": k, "ctx_tokens_est": ctx_tokens, "think_tokens": out.think_tokens,
            "answer_tokens": out.answer_tokens, "cap_hit": out.cap_hit, "runaway": out.runaway,
            **C.loop_info(out.thinking, out.answer, out.cap_hit), "n_calls": len(out.calls), "calls": logged,
            "finish": out.finish, "error": out.error, "seconds": out.seconds,
            "thinking": out.thinking, "answer": out.answer}


def run_session(job: Job, client: Client, s: Settings, cache: HistoryCache) -> Rec:
    t0 = time.time()
    hist = cache.get(job.task, job.prefill_tokens)
    messages = copy.deepcopy(hist.messages)
    repo, version = F.Repo.for_task(job.task), [0]
    sigs: list[tuple[str, int]] = []
    turns: list[Rec] = []
    stop, error = "max_turns", None
    for k in range(s.max_turns):
        chars = history_chars(messages, s.tool_mode)
        if chars / s.budget_chars_per_token + client.cfg.think_cap + client.cfg.answer_cap + 16 > s.backend.context:
            stop = "context"
            break
        out = stream_turn(client, messages, job.seed + 7919 * k, s.tool_mode)
        if s.tool_mode == "text":
            out.calls = parse_text_calls(out.answer)
        new_msgs, logged = ([], []) if out.error or out.cap_hit else execute_calls(out, repo, s, version, sigs)
        turns.append(turn_record(k, out, int(chars / s.chars_per_token), logged))
        if out.error:
            stop, error = ("context" if "context" in out.error.lower() else "error"), out.error
            break
        if out.cap_hit:
            stop = "think_cap"
            break
        if not out.calls:
            stop = "final"
            break
        messages += [assistant_message(out, s)] + new_msgs
        if s.stop_on_repeat and repeat_stats(sigs)["stale_repeats"] >= STALE_STOP:
            stop = "tool_repeat"
            break
    return session_record(job, hist, turns, sigs, stop, error, repo.solved(job.task), time.time() - t0, s)


def session_record(job: Job, hist: P.History, turns: list[Rec], sigs: list[tuple[str, int]], stop: str,
                   error: str | None, solved: bool, wall: float, s: Settings) -> Rec:
    return {"kind": "session", "task": job.task.name, "task_kind": job.task.kind, "prefill_tokens": job.prefill_tokens,
            "prefill_tokens_est": hist.est_tokens, "prefill_messages": len(hist.messages), "config": job.rc.name,
            "dropped_fields": list(job.rc.dropped), "sample": job.sample, "seed": job.seed, "tool_mode": s.tool_mode,
            "solved": solved, "stop": stop, "error": error, "turns": len(turns), "n_calls": len(sigs),
            **repeat_stats(sigs),
            "think_loop_turns": sum(t["text_loop"] for t in turns), "cap_hit_turns": sum(t["cap_hit"] for t in turns),
            "any_turn_loop": any(t["loop"] for t in turns),
            "think_tokens": sum(t["think_tokens"] for t in turns), "answer_tokens": sum(t["answer_tokens"] for t in turns),
            "max_turn_think_tokens": max((t["think_tokens"] for t in turns), default=0),
            "seconds": round(wall, 1), "turn_log": turns}

# ---------------------------------------------------------------- many sessions


def jobs_for(tasks: list[F.Task], prefills: list[int], cfgs: list[C.RunCfg], samples: int, base_seed: int) -> list[Job]:
    return [Job(t, n, rc, k, C.seed_for(base_seed, f"ls/{t.name}/{n}", k))
            for n in prefills for t in tasks for rc in cfgs for k in range(samples)]


def session_key(j: Job) -> tuple[Any, ...]:
    return ("session", j.task.name, j.prefill_tokens, j.rc.name, j.sample)


def run_sessions(jobs: list[Job], clients: dict[str, Client], s: Settings, sink: C.JsonlSink,
                 workers: int, log_every: int = 10) -> int:
    cache = HistoryCache(s)
    done = [0]
    lock = threading.Lock()

    def one(j: Job) -> None:
        rec = run_session(j, clients[j.rc.name], s, cache)
        sink.write(rec)
        with lock:
            done[0] += 1
            if done[0] % log_every == 0 or done[0] == len(jobs):
                print(f"[sessions] {done[0]}/{len(jobs)} last={j.task.name}@{j.prefill_tokens}/{j.rc.name} "
                      f"stop={rec['stop']} solved={rec['solved']} repeat={rec['tool_repeat']}", flush=True)
    with ThreadPoolExecutor(max(1, min(workers, len(jobs)))) as ex:
        list(ex.map(one, jobs))
    return len(jobs)


def summarise_sessions(rows: list[Rec]) -> Rec:
    out: Rec = {}
    for key in sorted({(r["config"], r["prefill_tokens"]) for r in rows}):
        rs = [r for r in rows if (r["config"], r["prefill_tokens"]) == key and r["stop"] != "error"]
        if not rs:
            continue
        out[f"{key[0]}@{key[1]}"] = {
            "n": len(rs), "tool_repeat": C.rate_ci([r["tool_repeat"] for r in rs]),
            "tool_repeat_stale": C.rate_ci([r["tool_repeat_stale"] for r in rs]),
            "any_turn_loop": C.rate_ci([r["any_turn_loop"] for r in rs]),
            "think_cap_stop": C.rate_ci([r["stop"] == "think_cap" for r in rs]),
            "solved": C.rate_ci([r["solved"] for r in rs]),
            "median_turns": C.median([r["turns"] for r in rs]),
            "median_think_tokens_per_turn": C.median([t["think_tokens"] for r in rs for t in r["turn_log"]]),
            "stops": dict(Counter(r["stop"] for r in rs))}
    return out

# ---------------------------------------------------------------- CLI


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url")
    ap.add_argument("--model")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--backend", default="vllm")
    ap.add_argument("--configs", default=str(C.HERE / "configs_sweep.json"))
    ap.add_argument("--config", default="", help="comma list of config names (default: all)")
    ap.add_argument("--prefill-tokens", default="30000,80000,120000")
    ap.add_argument("--tasks", default="", help="comma list of task names (default: all 12)")
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--concurrency", type=int, default=0, help="in-flight requests (default: the backend's)")
    ap.add_argument("--think-cap", type=int, default=SESSION_THINK_CAP)
    ap.add_argument("--answer-cap", type=int, default=SESSION_ANSWER_CAP)
    ap.add_argument("--tool-mode", choices=["native", "text"], default="", help="default: the backend's")
    ap.add_argument("--chars-per-token", type=float, default=P.CHARS_PER_TOKEN)
    ap.add_argument("--keep-reasoning", action="store_true", help="send earlier thinking back as reasoning_content")
    ap.add_argument("--no-stop-on-repeat", action="store_true")
    ap.add_argument("--out", default="~/.inkling-abl/v31/long_session")
    ap.add_argument("--dry-build", action="store_true", help="build the histories and print their sizes; no requests")
    return ap.parse_args()


def pick_tasks(spec: str) -> list[F.Task]:
    allt = F.tasks()
    if not spec:
        return allt
    want = spec.split(",")
    bad = [w for w in want if w not in {t.name for t in allt}]
    if bad:
        raise SystemExit(f"unknown tasks {bad}; have {[t.name for t in allt]}")
    return [t for t in allt if t.name in want]


def session_caps(cfgs: list[C.RunCfg], think_cap: int, answer_cap: int) -> list[C.RunCfg]:
    """Agent turns use their own caps (a 32k think cap leaves no room at 120k context), same samplers."""
    from dataclasses import replace

    return [replace(rc, think_cap=think_cap, answer_cap=answer_cap) for rc in cfgs]


def main() -> None:
    a = parse()
    prefills = [int(x) for x in a.prefill_tokens.split(",") if x]
    tasks = pick_tasks(a.tasks)
    if a.dry_build:
        for mode in ("native", "text"):
            for n in prefills:
                h = P.build(tasks[0], n, mode, a.chars_per_token)
                print(json.dumps({"mode": mode, "prefill_tokens": n, "est_tokens": h.est_tokens, "chars": h.chars,
                                  "messages": len(h.messages), "episodes": h.turns, "calls": h.calls}))
        return
    if not (a.base_url and a.model):
        raise SystemExit("--base-url and --model are required (or --dry-build)")
    spec = json.loads(Path(a.configs).read_text())
    backend = C.load_backends(spec)[a.backend]
    cfgs, notes = C.resolve_configs(spec, backend, [c for c in a.config.split(",") if c] or None)
    cfgs = session_caps(cfgs, a.think_cap, a.answer_cap)
    for n in notes:
        print("note:", n, flush=True)
    conc = min(a.concurrency or backend.default_concurrency, backend.max_concurrency)
    sem = threading.BoundedSemaphore(conc)
    clients = {rc.name: C.make_client(a.base_url, a.model, a.api_key, backend, rc, sem) for rc in cfgs}
    s = Settings(backend=backend, tool_mode=a.tool_mode or backend.tool_mode, max_turns=a.max_turns,
                 keep_reasoning=a.keep_reasoning, stop_on_repeat=not a.no_stop_on_repeat,
                 chars_per_token=a.chars_per_token)
    out = Path(a.out).expanduser()
    sink = C.JsonlSink(out / "sessions.jsonl")
    done = C.done_keys(C.read_jsonl(sink.path), ("kind", "task", "prefill_tokens", "config", "sample"))
    jobs = [j for j in jobs_for(tasks, prefills, cfgs, a.samples, a.seed) if session_key(j) not in done]
    print(f"{len(jobs)} sessions to run ({len(done)} already done), concurrency {conc}, tool mode {s.tool_mode}",
          flush=True)
    run_sessions(jobs, clients, s, sink, workers=conc)
    rows = [r for r in C.read_jsonl(sink.path) if r.get("kind") == "session"]
    summary = summarise_sessions(rows)
    (out / "sessions_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1)[:3000])


if __name__ == "__main__":
    main()
