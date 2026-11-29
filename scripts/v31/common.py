"""Shared pieces of the v3.1 loop-mining harness: backends and sampler configs, the loop detector, seeds,
resumable JSONL output and Wilson intervals. Stdlib only.

Loop detection is the training reward's own (scripts/tinker/rewards.py: loop_flags, has_repeated_span,
has_frequent_ngram), loaded by file path so mining and training count the same things as loops.
HTTP goes through scripts/evalsuite/client.py (the eval suite's client and its caps semantics).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import statistics
import sys
import threading
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
EVALSUITE = SCRIPTS / "evalsuite"
TINKER = SCRIPTS / "tinker"
sys.path.insert(0, str(EVALSUITE))

import metrics as M  # noqa: E402  (evalsuite: wilson, run_tests, maths_quality)
import template as tpl  # noqa: E402  (evalsuite: EFFORT_MAP)
from client import Client, ClientCfg  # noqa: E402


def _load_rewards() -> Any:
    # By path, under its own name: putting scripts/tinker on sys.path would let its many top-level
    # modules shadow evalsuite's (both folders have a judge/eval/probe module or two).
    spec = importlib.util.spec_from_file_location("tinker_rewards", TINKER / "rewards.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    assert spec and spec.loader
    sys.modules["tinker_rewards"] = mod  # dataclasses look their module up while the class is built
    spec.loader.exec_module(mod)
    return mod


RW = _load_rewards()
Rec = dict[str, Any]
SAMPLER_FIELDS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
                  "repetition_penalty")

# ---------------------------------------------------------------- loops


def loop_info(thinking: str, answer: str, cap_hit: bool) -> Rec:
    """rewards.loop_flags (cap_hit, span32x3, gram30x20) plus which channel looped.
    `loop` is the training reward's -1 condition: any of the three flags."""
    s = RW.Sample(category="mine", thinking=thinking, answer=answer, think_tokens=0, answer_tokens=0,
                  think_cap_hit=cap_hit, answer_runaway=False)
    flags = RW.loop_flags(s)
    tw, aw = RW.WORD_RE.findall(thinking), RW.WORD_RE.findall(answer)
    loop_think = RW.has_repeated_span(tw) or RW.has_frequent_ngram(tw)
    loop_answer = RW.has_repeated_span(aw) or RW.has_frequent_ngram(aw)
    return {"loop": any(flags.values()), "text_loop": bool(flags["span32x3"] or flags["gram30x20"]),
            "loop_flags": flags, "loop_think": loop_think, "loop_answer": loop_answer}

# ---------------------------------------------------------------- configs and backends


@dataclass(frozen=True)
class Backend:
    name: str
    fields: tuple[str, ...]            # sampler fields this backend honours; others are dropped
    effort_transport: str              # kwargs: chat_template_kwargs.reasoning_effort; top_level: body.reasoning_effort
    context: int
    default_concurrency: int
    max_concurrency: int
    tool_mode: str                     # native (OpenAI tools, server tool parser) | text (tools in the prompt)
    caps_in_body: bool = False         # Tinker proxy: think_cap/answer_cap travel in the body
    ignored_header: str = ""           # response header naming dropped fields (nokeep: x-nokeep-ignored)
    note: str = ""


@dataclass(frozen=True)
class RunCfg:
    name: str
    sampler: tuple[tuple[str, Any], ...]   # fields actually sent
    dropped: tuple[str, ...]               # fields the config asked for that this backend cannot honour
    effort: float | str
    think_cap: int
    answer_cap: int

    def sampler_dict(self) -> dict[str, Any]:
        return dict(self.sampler)

    def key(self) -> tuple[Any, ...]:
        return (self.sampler, self.effort, self.think_cap, self.answer_cap)


def load_backends(spec: Rec) -> dict[str, Backend]:
    out = {}
    for name, b in spec["backends"].items():
        out[name] = Backend(name=name, fields=tuple(b["fields"]), effort_transport=b["effort_transport"],
                            context=int(b["context"]), default_concurrency=int(b["default_concurrency"]),
                            max_concurrency=int(b.get("max_concurrency", 10_000)), tool_mode=b["tool_mode"],
                            caps_in_body=bool(b.get("caps_in_body")), ignored_header=b.get("ignored_header", ""),
                            note=b.get("note", ""))
    return out


def resolve_configs(spec: Rec, backend: Backend, names: list[str] | None,
                    keep_duplicates: bool = False) -> tuple[list[RunCfg], list[str]]:
    """Named configs for one backend. Fields the backend cannot honour are dropped (and reported), never
    sent. A config that becomes identical to an earlier one after dropping is skipped unless asked."""
    defaults = spec.get("defaults", {})
    notes: list[str] = []
    out: list[RunCfg] = []
    seen: dict[tuple[Any, ...], str] = {}
    for name, c in spec["configs"].items():
        if name.startswith("_") or (names and name not in names):
            continue
        merged = {**defaults, **c}
        unknown = [k for k in merged if k not in SAMPLER_FIELDS + ("effort", "think_cap", "answer_cap", "note")]
        if unknown:
            raise SystemExit(f"config {name}: unknown fields {unknown}")
        asked = {k: merged[k] for k in SAMPLER_FIELDS if k in merged}
        sent = tuple(sorted((k, v) for k, v in asked.items() if k in backend.fields))
        dropped = tuple(sorted(k for k in asked if k not in backend.fields))
        rc = RunCfg(name=name, sampler=sent, dropped=dropped, effort=merged.get("effort", 0.9),
                    think_cap=int(merged.get("think_cap", 32000)), answer_cap=int(merged.get("answer_cap", 8192)))
        if dropped:
            notes.append(f"{name}: {backend.name} cannot honour {list(dropped)}; dropped, not sent")
        if rc.key() in seen and not keep_duplicates:
            notes.append(f"{name}: identical to {seen[rc.key()]} on {backend.name} after dropping; skipped")
            continue
        seen.setdefault(rc.key(), name)
        out.append(rc)
    if names:
        missing = [n for n in names if n not in spec["configs"]]
        if missing:
            raise SystemExit(f"unknown configs: {missing}")
    return out, notes


def effort_name(effort: float | str) -> str:
    """Top-level reasoning_effort wants a name (nokeep takes the model's own values, e.g. "high")."""
    if isinstance(effort, str):
        return effort
    exact = [k for k, v in tpl.EFFORT_MAP.items() if abs(v - float(effort)) < 1e-9 and k != "xhigh"]
    if not exact:
        raise SystemExit(f"effort {effort} has no named level; give the config a name such as \"high\"")
    return exact[0]


def effort_number(effort: float | str) -> float:
    return tpl.EFFORT_MAP[effort] if isinstance(effort, str) else float(effort)


def request_extras(backend: Backend, rc: RunCfg) -> dict[str, Any]:
    """Body fields beyond temperature/top_p: extra samplers, top-level effort, Tinker's caps."""
    extra = {k: v for k, v in rc.sampler if k not in ("temperature", "top_p")}
    if backend.effort_transport == "top_level":
        extra["reasoning_effort"] = effort_name(rc.effort)
    if backend.caps_in_body:
        extra["think_cap"], extra["answer_cap"] = rc.think_cap, rc.answer_cap
    return extra


def make_client(base_url: str, model: str, api_key: str, backend: Backend, rc: RunCfg,
                sem: threading.BoundedSemaphore, timeout: float = 1800.0) -> Client:
    s = rc.sampler_dict()
    cfg = ClientCfg(base_url=base_url, model=model, effort=effort_number(rc.effort),
                    temperature=float(s.get("temperature", 1.0)), top_p=float(s.get("top_p", 1.0)),
                    think_cap=rc.think_cap, answer_cap=rc.answer_cap,
                    effort_transport="kwargs" if backend.effort_transport == "kwargs" else "none",
                    force_mode="none", concurrency=1, api_key=api_key, timeout=timeout,
                    extra_body=request_extras(backend, rc))
    c = Client(cfg)
    c.sem = sem  # one in-flight limit shared by every config and job
    return c


def check_ignored_fields(client: Client, backend: Backend) -> list[str]:
    """One tiny request; returns the fields the backend says it ignored (empty if it has no such header)."""
    import http.client as hc

    if not backend.ignored_header:
        return []
    body = client.chat_body([{"role": "user", "content": "Say OK."}], seed=1)
    body.update({"stream": False, "max_tokens": 1})
    body.pop("stream_options", None)
    conn = client._conn()
    try:
        conn.request("POST", client._root + "/v1/chat/completions", json.dumps(body), client._headers())
        resp = conn.getresponse()
        resp.read()
        raw = resp.getheader(backend.ignored_header) or ""
        if resp.status >= 400:
            raise SystemExit(f"field check failed: HTTP {resp.status}")
    except (OSError, hc.HTTPException) as e:
        raise SystemExit(f"field check failed: {e}") from e
    finally:
        conn.close()
    return [f.strip() for f in raw.split(",") if f.strip()]

# ---------------------------------------------------------------- seeds, ids, output


def seed_for(base: int, item_id: str, sample: int) -> int:
    """Same seed for the same (item, sample) under every config, so configs are compared on paired draws."""
    return (base + 1_000_003 * sample + zlib.crc32(item_id.encode())) % 2**31


def stable_hash(text: str) -> float:
    return int(hashlib.sha256(text.encode()).hexdigest()[:15], 16) / 16**15


class JsonlSink:
    """Append-only, line-buffered and thread-safe; a killed run leaves at most one torn last line."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = threading.Lock()

    def write(self, rec: Rec) -> None:
        line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
        with self.lock, self.path.open("a") as f:
            f.write(line)


def read_jsonl(path: Path) -> list[Rec]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # torn last line of a killed run
    return out


def done_keys(rows: Iterable[Rec], fields: tuple[str, ...]) -> set[tuple[Any, ...]]:
    """Keys of finished records; errored ones are retried on resume."""
    return {tuple(r.get(f) for f in fields) for r in rows if not r.get("error")}

# ---------------------------------------------------------------- summaries


def rate_ci(flags: list[bool]) -> Rec:
    k, n = sum(bool(f) for f in flags), len(flags)
    lo, hi = M.wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "lo": round(lo, 4), "hi": round(hi, 4)}


def median(xs: list[float]) -> float | None:
    return float(statistics.median(xs)) if xs else None
