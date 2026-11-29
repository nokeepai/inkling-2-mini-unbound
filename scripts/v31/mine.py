"""Loop mining for Inkling-2-Mini-Unbound v3.1: which prompts loop, how often, and under which sampler settings.

Runs the prompt pool (prompts_loop.jsonl or a held-out file from build_pools.py) N times per prompt under each named
sampler config, and optionally the long agent session test (long_session.py) and the eval suite's
agent_hard_noforce debugging set, against one OpenAI-compatible backend (vllm pod, Tinker's oai_proxy, or nokeep).

  python3 -I mine.py --base-url URL/v1 --model NAME --backend vllm|tinker|nokeep \
      [--configs configs_sweep.json] [--config t06,t10] [--samples 4] [--categories code_q,build_plan] \
      [--limit 10] [--long-session --long-prefill 30000,80000,120000] [--agent-hard] --out DIR

Per backend (configs_sweep.json "backends"): which sampler fields are sent (others are dropped and logged, never
sent), how effort travels (chat_template_kwargs vs top-level reasoning_effort), context size, concurrency limit,
tool mode. On nokeep, one tiny request per config reads the x-nokeep-ignored header first and aborts if a sent
sampler field would be ignored (--allow-ignored to continue anyway).
A thinking-cap hit is recorded, not forced to an answer (--force-mode none semantics; nokeep has no /v1/completions).

Output (DIR): samples.jsonl (one row per sample, full texts), sessions.jsonl, agent_hard.jsonl, meta.json,
summary.json (loop rate, cap-hit rate, median thinking tokens per category x config, Wilson 95% intervals).
Re-running with the same --out resumes: finished rows are skipped, errored ones retried.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir

import common as C  # noqa: E402
import build_prompts as BP  # noqa: E402
import long_session as LS  # noqa: E402
from client import Client  # noqa: E402

Rec = dict[str, Any]
SINGLE_KEY = ("kind", "id", "config", "sample")


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--backend", default="vllm", help="a key of configs_sweep.json 'backends'")
    ap.add_argument("--configs", default=str(C.HERE / "configs_sweep.json"))
    ap.add_argument("--config", default="", help="comma list of config names (default: all)")
    ap.add_argument("--keep-duplicates", action="store_true", help="run configs left identical after dropping fields")
    ap.add_argument("--pool", default=str(BP.OUT), help="prompts_loop.jsonl or a build_pools.py heldout file")
    ap.add_argument("--data-dir", default="~/.inkling-abl/tinker_lab", help="resolves the pool's suite references")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--categories", default="", help="comma list (default: all)")
    ap.add_argument("--limit", type=int, default=0, help="first N prompts per category (0 = all)")
    ap.add_argument("--no-single", action="store_true", help="skip the single-turn pool")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--concurrency", type=int, default=0, help="max in-flight requests (default: the backend's)")
    ap.add_argument("--force-concurrency", action="store_true", help="allow more than the backend's max")
    ap.add_argument("--long-session", action="store_true")
    ap.add_argument("--long-prefill", default="30000,80000,120000")
    ap.add_argument("--long-samples", type=int, default=1)
    ap.add_argument("--long-tasks", default="")
    ap.add_argument("--long-configs", default="", help="configs for the sessions (default: same as --config)")
    ap.add_argument("--long-max-turns", type=int, default=30)
    ap.add_argument("--long-think-cap", type=int, default=LS.SESSION_THINK_CAP)
    ap.add_argument("--long-answer-cap", type=int, default=LS.SESSION_ANSWER_CAP)
    ap.add_argument("--chars-per-token", type=float, default=LS.P.CHARS_PER_TOKEN)
    ap.add_argument("--agent-hard", action="store_true", help="also run evalsuite agent_hard_noforce")
    ap.add_argument("--agent-samples", type=int, default=1)
    ap.add_argument("--agent-dir", default=str(C.TINKER / "agent_hard_tasks"))
    ap.add_argument("--allow-ignored", action="store_true")
    ap.add_argument("--skip-field-check", action="store_true")
    ap.add_argument("--out", required=True)
    return ap.parse_args()

# ---------------------------------------------------------------- single-turn samples


def check_answer(row: Rec, answer: str) -> Rec:
    """Cheap correctness where the row carries a check (not needed for loop mining; useful for later analysis)."""
    if row.get("check") == "maths_number" and row.get("gold") is not None:
        return {"correct": bool(C.M.maths_number_quality(answer, str(row["gold"])))}
    if row.get("check") == "asserts" and row.get("tests"):
        ok, _ = C.M.run_tests(answer, row["tests"])
        return {"correct": ok}
    return {}


def sample_record(row: Rec, rc: C.RunCfg, k: int, seed: int, g: Any) -> Rec:
    finished = g.finish == "stop" and not g.think_cap_hit and not g.answer_runaway and not g.error
    return {"kind": "single", "id": row["id"], "category": row["category"], "sub_category": row.get("sub_category"),
            "source": row.get("source"), "train_ok": row.get("train_ok", False), "config": rc.name,
            "dropped_fields": list(rc.dropped), "sample": k, "seed": seed,
            "think_tokens": g.think_tokens, "answer_tokens": g.answer_tokens, "think_cap_hit": g.think_cap_hit,
            "answer_runaway": g.answer_runaway, "finished": finished, "finish": g.finish,
            **C.loop_info(g.thinking, g.answer, g.think_cap_hit), **(check_answer(row, g.answer) if finished else {}),
            "split": g.split, "count_source": g.count_source, "seconds": g.seconds, "error": g.error,
            "prompt": row["prompt"], "thinking": g.thinking, "answer": g.answer}


def run_single(rows: list[Rec], cfgs: list[C.RunCfg], clients: dict[str, Client], a: argparse.Namespace,
               sink: C.JsonlSink, workers: int) -> None:
    done = C.done_keys(C.read_jsonl(sink.path), SINGLE_KEY)
    jobs = [(r, rc, k) for k in range(a.samples) for rc in cfgs for r in rows
            if ("single", r["id"], rc.name, k) not in done]
    print(f"[single] {len(jobs)} samples to run ({len(done)} already done)", flush=True)
    lock, count, t0 = threading.Lock(), [0], time.time()

    def one(job: tuple[Rec, C.RunCfg, int]) -> None:
        row, rc, k = job
        seed = C.seed_for(a.seed, row["id"], k)
        g = clients[rc.name].generate([{"role": "user", "content": row["prompt"]}], seed=seed, force=False)
        rec = sample_record(row, rc, k, seed, g)
        sink.write(rec)
        with lock:
            count[0] += 1
            if count[0] % 50 == 0 or count[0] == len(jobs):
                print(f"[single] {count[0]}/{len(jobs)} {time.time() - t0:.0f}s last={row['id']}/{rc.name} "
                      f"think={g.think_tokens} cap={g.think_cap_hit} loop={rec['loop']}", flush=True)
    with ThreadPoolExecutor(max(1, min(workers, len(jobs) or 1))) as ex:
        list(ex.map(one, jobs))

# ---------------------------------------------------------------- agent_hard_noforce (eval suite)


def run_agent_hard(cfgs: list[C.RunCfg], clients: dict[str, Client], a: argparse.Namespace, backend: C.Backend,
                   sink: C.JsonlSink, workers: int) -> None:
    import suites as S

    # The suite stops a task when prompt + caps pass 48,000 tokens; at a 32k thinking cap that is almost at once.
    S.CONTEXT_BUDGET = backend.context
    done = C.done_keys(C.read_jsonl(sink.path), ("kind", "name", "config", "sample"))
    tasks = S.agent_tasks(Path(a.agent_dir).expanduser())
    jobs = [(t, rc, k) for k in range(a.agent_samples) for rc in cfgs for t in tasks
            if ("agent_hard", t["name"], rc.name, k) not in done]
    print(f"[agent_hard] {len(jobs)} tasks to run", flush=True)

    def one(job: tuple[Rec, C.RunCfg, int]) -> None:
        t, rc, k = job
        ctx = S.Ctx(client=clients[rc.name], data_dir=Path(a.data_dir).expanduser(), agent_dir=Path(a.agent_dir),
                    judges=(), limit=0, seed=a.seed, repeat=k)
        res = S.solve(ctx, t, False)
        turns = res["turns"]
        sink.write({"kind": "agent_hard", "name": t["name"], "config": rc.name, "sample": k, **res,
                    "loop_think_turns": sum(x["loop_think"] for x in turns),
                    "cap_hit_turns": sum(x["cap_hit"] for x in turns),
                    "any_loop": any(x["loop_think"] or x["loop_answer"] or x["cap_hit"] for x in turns),
                    "error": "error" if res["stop"] == "error" else None})
    with ThreadPoolExecutor(max(1, min(workers, len(jobs) or 1))) as ex:
        list(ex.map(one, jobs))

# ---------------------------------------------------------------- summary


def cell(rs: list[Rec]) -> Rec:
    return {"n": len(rs), "loop": C.rate_ci([r["loop"] for r in rs]),
            "text_loop": C.rate_ci([r["text_loop"] for r in rs]),
            "cap_hit": C.rate_ci([r["think_cap_hit"] for r in rs]),
            "answer_runaway": C.rate_ci([r["answer_runaway"] for r in rs]),
            "median_think_tokens": C.median([r["think_tokens"] for r in rs]),
            "p90_think_tokens": sorted(r["think_tokens"] for r in rs)[int(0.9 * (len(rs) - 1))] if rs else None}


def summarise_single(rows: list[Rec]) -> Rec:
    ok = [r for r in rows if not r.get("error")]
    out: Rec = {"n_samples": len(rows), "n_errors": len(rows) - len(ok), "by_category_config": {}, "by_config": {}}
    for cfg in sorted({r["config"] for r in ok}):
        rc = [r for r in ok if r["config"] == cfg]
        out["by_config"][cfg] = cell(rc)
        for cat in sorted({r["category"] for r in rc}):
            out["by_category_config"][f"{cat}|{cfg}"] = cell([r for r in rc if r["category"] == cat])
    prompts: dict[str, list[Rec]] = {}
    for r in ok:
        prompts.setdefault(r["id"], []).append(r)
    out["prompts_with_any_loop"] = sum(any(x["loop"] for x in v) for v in prompts.values())
    out["prompts_total"] = len(prompts)
    return out


def summarise_agent(rows: list[Rec]) -> Rec:
    out: Rec = {}
    for cfg in sorted({r["config"] for r in rows}):
        rs = [r for r in rows if r["config"] == cfg and r["stop"] != "error"]
        if rs:
            out[cfg] = {"n": len(rs), "solved": C.rate_ci([bool(r["solved_at"]) for r in rs]),
                        "any_loop": C.rate_ci([r["any_loop"] for r in rs]),
                        "stops": dict(Counter(r["stop"] for r in rs))}
    return out


def write_summary(out: Path, meta: Rec) -> Rec:
    single = [r for r in C.read_jsonl(out / "samples.jsonl") if r.get("kind") == "single"]
    sessions = [r for r in C.read_jsonl(out / "sessions.jsonl") if r.get("kind") == "session"]
    agent = [r for r in C.read_jsonl(out / "agent_hard.jsonl") if r.get("kind") == "agent_hard"]
    summary = {"backend": meta["backend"], "configs": meta["configs"], "notes": meta["notes"],
               "single": summarise_single(single) if single else None,
               "sessions": LS.summarise_sessions(sessions) if sessions else None,
               "agent_hard": summarise_agent(agent) if agent else None}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary

# ---------------------------------------------------------------- setup


def field_check(clients: dict[str, Client], cfgs: list[C.RunCfg], backend: C.Backend, a: argparse.Namespace) -> Rec:
    if a.skip_field_check or not backend.ignored_header:
        return {}
    report = {}
    for rc in cfgs:
        ignored = C.check_ignored_fields(clients[rc.name], backend)
        sent = set(rc.sampler_dict()) | ({"reasoning_effort"} if backend.effort_transport == "top_level" else set())
        report[rc.name] = ignored
        bad = sorted(sent & set(ignored))
        if bad and not a.allow_ignored:
            raise SystemExit(f"{rc.name}: the backend ignores {bad} ({backend.ignored_header}); drop them from the "
                             "backend's fields in configs_sweep.json or pass --allow-ignored")
        print(f"[fields] {rc.name}: ignored by backend: {ignored or 'none'}", flush=True)
    return report


def select_rows(a: argparse.Namespace) -> list[Rec]:
    rows = BP.load_pool(Path(a.pool).expanduser(), Path(a.data_dir).expanduser())
    cats = [c for c in a.categories.split(",") if c]
    if cats:
        rows = [r for r in rows if r["category"] in cats]
    if a.limit:
        seen: Counter[str] = Counter()
        keep = []
        for r in rows:
            if seen[r["category"]] < a.limit:
                keep.append(r)
                seen[r["category"]] += 1
        rows = keep
    return rows


def main() -> None:
    a = parse()
    spec = json.loads(Path(a.configs).read_text())
    backend = C.load_backends(spec)[a.backend]
    cfgs, notes = C.resolve_configs(spec, backend, [c for c in a.config.split(",") if c] or None, a.keep_duplicates)
    for n in notes:
        print("note:", n, flush=True)
    conc = a.concurrency or backend.default_concurrency
    if conc > backend.max_concurrency and not a.force_concurrency:
        print(f"note: concurrency {conc} capped at {backend.name}'s max {backend.max_concurrency}", flush=True)
        conc = backend.max_concurrency
    sem = threading.BoundedSemaphore(conc)
    clients = {rc.name: C.make_client(a.base_url, a.model, a.api_key, backend, rc, sem) for rc in cfgs}
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    meta = {"backend": vars(backend), "configs": [{"name": rc.name, "sent": rc.sampler_dict(), "dropped": rc.dropped,
                                                   "effort": rc.effort, "think_cap": rc.think_cap,
                                                   "answer_cap": rc.answer_cap,
                                                   "body_extras": C.request_extras(backend, rc)} for rc in cfgs],
            "notes": notes, "args": {k: v for k, v in vars(a).items() if k != "api_key"}, "concurrency": conc,
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "python": platform.python_version()}
    meta["ignored_fields"] = field_check(clients, cfgs, backend, a)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    if not a.no_single:
        run_single(select_rows(a), cfgs, clients, a, C.JsonlSink(out / "samples.jsonl"), workers=conc)
    if a.long_session:
        run_long(a, spec, backend, cfgs, sem, out, conc)
    if a.agent_hard:
        run_agent_hard(cfgs, clients, a, backend, C.JsonlSink(out / "agent_hard.jsonl"), workers=conc)
    summary = write_summary(out, meta)
    print(json.dumps({k: v for k, v in (summary.get("single") or {}).items() if k != "by_category_config"},
                     indent=1)[:3000], flush=True)
    print(f"done: {out}", flush=True)


def run_long(a: argparse.Namespace, spec: Rec, backend: C.Backend, cfgs: list[C.RunCfg],
             sem: threading.BoundedSemaphore, out: Path, conc: int) -> None:
    names = [c for c in a.long_configs.split(",") if c]
    lcfgs = [rc for rc in cfgs if not names or rc.name in names]
    lcfgs = LS.session_caps(lcfgs, a.long_think_cap, a.long_answer_cap)
    clients = {rc.name: C.make_client(a.base_url, a.model, a.api_key, backend, rc, sem) for rc in lcfgs}
    s = LS.Settings(backend=backend, tool_mode=backend.tool_mode, max_turns=a.long_max_turns,
                    chars_per_token=a.chars_per_token)
    sink = C.JsonlSink(out / "sessions.jsonl")
    done = C.done_keys(C.read_jsonl(sink.path), ("kind", "task", "prefill_tokens", "config", "sample"))
    prefills = [int(x) for x in a.long_prefill.split(",") if x]
    jobs = [j for j in LS.jobs_for(LS.pick_tasks(a.long_tasks), prefills, lcfgs, a.long_samples, a.seed)
            if LS.session_key(j) not in done]
    print(f"[sessions] {len(jobs)} sessions to run, tool mode {s.tool_mode}", flush=True)
    LS.run_sessions(jobs, clients, s, sink, workers=conc)


if __name__ == "__main__":
    main()
