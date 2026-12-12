"""SIE Serverless calls with an on-disk cache and a per-case trace of every model call."""

from __future__ import annotations

import contextvars
import hashlib
import json
import threading
import time
from typing import Any

from sie_sdk import SIEClient
from sie_sdk.types import Item

from .config import CACHE, DATA, env

WAIT_S = 900
# Saved replies for the demo cases, shipped with the repo so a public demo costs no credits.
SEED_CACHE = DATA / "sie_cache"
USED: set[str] = set()  # cache keys touched in this process (scripts/build_demo_cache.py)
# Demo mode: live calls are allowed only with the passcode. BLOCKED collects calls refused during one case.
LIVE: contextvars.ContextVar[bool] = contextvars.ContextVar("live", default=True)
BLOCKED: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar("blocked", default=None)


class LiveCallBlocked(RuntimeError):
    pass


# Without the passcode, demo visitors share a small daily budget of live calls (e.g. a reply that quotes
# today's prices needs a fresh translation). Saved replies never count. DEMO_LIVE_CALLS_PER_DAY=0 turns it off.
_budget = {"day": "", "used": 0}


def _spend_budget() -> bool:
    limit = int(env("DEMO_LIVE_CALLS_PER_DAY") or 300)
    today = time.strftime("%Y-%m-%d")
    with _lock:
        if _budget["day"] != today:
            _budget.update(day=today, used=0)
        if _budget["used"] >= limit:
            return False
        _budget["used"] += 1
        return True
_client: SIEClient | None = None
_lock = threading.Lock()
_trace: contextvars.ContextVar[list[dict[str, Any]] | None] = contextvars.ContextVar("trace", default=None)


def client() -> SIEClient:
    global _client
    with _lock:
        if _client is None:
            key = env("SIE_API_KEY")
            if not key:
                raise RuntimeError("SIE_API_KEY is missing from .env")
            _client = SIEClient(api_key=key, base_url=env("SIE_BASE_URL") or "https://api.superlinked.com",
                                timeout_s=WAIT_S)
        return _client


def plain(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def start_trace() -> list[dict[str, Any]]:
    trace: list[dict[str, Any]] = []
    _trace.set(trace)
    return trace


def _record(entry: dict[str, Any]) -> None:
    trace = _trace.get()
    if trace is not None:
        trace.append(entry)


def _digest(parts: Any) -> str:
    def enc(obj: Any) -> Any:
        if isinstance(obj, bytes):
            return {"sha256": hashlib.sha256(obj).hexdigest()}
        if isinstance(obj, dict):
            return {k: enc(v) for k, v in sorted(obj.items())}
        if isinstance(obj, (list, tuple)):
            return [enc(v) for v in obj]
        return obj

    return hashlib.sha256(json.dumps(enc(parts), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _credits(reply: Any) -> float:
    try:
        replies = reply if isinstance(reply, list) else [reply]
        return sum(float((r.get("request") or {}).get("credits_debited_decimal") or 0) for r in replies)
    except (AttributeError, TypeError, ValueError):
        return 0.0


def cached_call(kind: str, model: str, purpose: str, args: dict[str, Any], work) -> Any:
    """Run one SIE call, or return its cached reply. Every call is recorded in the case trace."""
    key = _digest({"kind": kind, "model": model, "args": args})
    path = CACHE / "sie" / f"{key}.json"
    started = time.time()
    USED.add(key)
    for saved in (path, SEED_CACHE / f"{key}.json"):
        if saved.exists():
            reply = json.loads(saved.read_text(encoding="utf-8"))
            _record({"model": model, "kind": kind, "purpose": purpose, "secs": 0.0, "cached": True, "credits": 0})
            return reply
    if not LIVE.get() and not _spend_budget():
        blocked = BLOCKED.get()
        if blocked is not None:
            blocked.append(model)
        _record({"model": model, "kind": kind, "purpose": purpose, "secs": 0.0, "cached": False,
                 "error": "live model calls need the demo passcode"})
        raise LiveCallBlocked(f"{model} has no saved reply for this input; live calls need the demo passcode")
    try:
        reply = plain(work())
    except Exception as error:
        _record({"model": model, "kind": kind, "purpose": purpose, "secs": round(time.time() - started, 2),
                 "cached": False, "error": f"{type(error).__name__}: {str(error)[:200]}"})
        raise
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reply, ensure_ascii=False), encoding="utf-8")
    _record({"model": model, "kind": kind, "purpose": purpose, "secs": round(time.time() - started, 2),
             "cached": False, "credits": _credits(reply)})
    return reply


def extract(model: str, purpose: str, *, text: str | None = None, images: list[bytes] | None = None,
            audio: dict[str, Any] | None = None, output_schema: dict[str, Any] | None = None,
            options: dict[str, Any] | None = None, source: bytes | None = None) -> dict[str, Any]:
    """source: the original file's bytes. When given, the saved reply is keyed on it rather than on the converted
    image or audio, which differs by ffmpeg and Pillow version (the hosted demo must find the shipped replies)."""
    media = {"source": source} if source is not None else {"images": images, "audio": audio}
    args = {"text": text, **media, "schema": output_schema, "options": options}

    def work() -> Any:
        # audio may be a function, so a slow conversion (ffmpeg) only runs when there is no saved reply
        clip = audio() if callable(audio) else audio
        item = Item(text=text) if text is not None else Item(images=images) if images else Item(audio=clip)
        return client().extract(model, item, output_schema=output_schema, options=options,
                                provision_timeout_s=WAIT_S)

    return cached_call("extract", model, purpose, args, work)


def score(model: str, purpose: str, query: str, docs: list[str], instruction: str | None = None) -> list[float]:
    reply = cached_call("score", model, purpose, {"q": query, "docs": docs, "inst": instruction},
                        lambda: client().score(model, Item(text=query), [Item(text=d) for d in docs],
                                               instruction=instruction, provision_timeout_s=WAIT_S))
    by_id = {s["item_id"]: float(s["score"]) for s in reply["scores"]}
    return [by_id.get(f"item-{i}", 0.0) for i in range(len(docs))]


def encode(model: str, purpose: str, texts: list[str]) -> list[list[float]]:
    reply = cached_call("encode", model, purpose, {"texts": texts},
                        lambda: client().encode(model, [Item(text=t) for t in texts], provision_timeout_s=WAIT_S))
    return [r["dense"] for r in reply]


def generate(model: str, purpose: str, prompt: str, max_new_tokens: int = 300) -> str:
    reply = cached_call("generate", model, purpose, {"prompt": prompt, "max": max_new_tokens},
                        lambda: client().generate(model, prompt, max_new_tokens=max_new_tokens, temperature=0.0,
                                                  provision_timeout_s=WAIT_S))
    return str(reply.get("text") or "").strip()


def chat(model: str, purpose: str, messages: list[dict[str, Any]], max_tokens: int = 600,
         response_format: dict[str, Any] | None = None) -> str:
    args = {"messages": messages, "max": max_tokens, "rf": response_format}
    reply = cached_call("chat", model, purpose, args, lambda: client().chat_completions(
        model, messages, max_completion_tokens=max_tokens, temperature=0.0, response_format=response_format,
        provision_timeout_s=WAIT_S))
    return str(reply["choices"][0]["message"]["content"] or "").strip()
