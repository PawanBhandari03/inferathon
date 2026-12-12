"""Hisaab-AI web app: inbox → cases → approvals, over the pipeline. Run: python -m hisaab.app"""

from __future__ import annotations

import hmac
import re
import threading
import uuid
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import ingest, ledger, pipeline, sie
from .config import INBOX, ROOT, RUNTIME, env, model, rules
from .prices import reference_price, start_background_refresh

WEB = ROOT / "web"
UPLOADS = RUNTIME / "uploads"
MAX_UPLOAD = 20 * 1024 * 1024
_work = threading.Lock()  # one case at a time keeps the books consistent

DEMO = env("DEMO_MODE") == "1"
PASSCODE = env("DEMO_PASSCODE")
SESSION_RE = re.compile(r"[0-9a-f]{32}")


class DemoMode:
    """Public demo: each visitor gets their own books (cookie), and live SIE calls need the passcode."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http" or not DEMO:
            return await self.inner(scope, receive, send)
        headers = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
        jar = SimpleCookie(headers.get("cookie", ""))
        cookies = {k: m.value for k, m in jar.items()}
        session = cookies.get("hisaab_session", "")
        fresh = not SESSION_RE.fullmatch(session)
        if fresh:
            session = uuid.uuid4().hex
        given = unquote(headers.get("x-passcode") or cookies.get("hisaab_pass", ""))
        ledger.SESSION.set(session)
        sie.LIVE.set(bool(PASSCODE) and hmac.compare_digest(given.encode(), PASSCODE.encode()))

        async def send_with_cookie(message: dict) -> None:
            if fresh and message["type"] == "http.response.start":
                message.setdefault("headers", []).append(
                    (b"set-cookie", f"hisaab_session={session}; Path=/; Max-Age=604800; SameSite=Lax; HttpOnly".encode()))
            await send(message)

        await self.inner(scope, receive, send_with_cookie)


def _need_live() -> None:
    if not sie.LIVE.get():
        raise HTTPException(401, "passcode: this needs live AI models. Enter the demo passcode to continue.")


app = FastAPI(title="Hisaab-AI")
app.add_middleware(DemoMode)
app.mount("/static", StaticFiles(directory=WEB), name="static")


PAGES = {"/": "index.html", "/app": "app.html", "/approvals": "approvals.html", "/ledger": "ledger.html",
         "/prices": "prices.html", "/activity": "activity.html"}


def _page(name: str):
    return lambda: FileResponse(WEB / name)


for _route, _name in PAGES.items():
    app.add_api_route(_route, _page(_name), methods=["GET"], include_in_schema=False)


@app.get("/media/{name}")
def media(name: str) -> FileResponse:
    for folder in (INBOX, UPLOADS):
        path = (folder / name).resolve()
        if path.parent == folder.resolve() and path.is_file():
            return FileResponse(path)
    raise HTTPException(404, "no such file")


def _summary(state: dict[str, Any]) -> dict[str, Any]:
    cases = state["cases"]
    messages = []
    for msg in state["messages"]:
        case = cases.get(f"C-{msg['id']}")
        status = case["decision"]["status"] if case else "new"
        if case and case["approval"]["state"] != "pending":
            status = case["approval"]["state"]
        messages.append(msg | {"case_status": status, "case_id": case["id"] if case else None,
                               "summary": case["decision"]["summary"] if case else ""})
    pending = [c for c in cases.values() if c["approval"]["state"] == "pending" and c["decision"]["status"] == "ready"]
    return {"messages": messages, "lots": state["lots"], "farmers": state["farmers"], "buyers": state["buyers"],
            "commodities": state["commodities"],
            "outbox": state["outbox"][::-1], "audit": state["audit"][::-1][:200],
            "queue": [{"id": c["id"], "summary": c["decision"]["summary"], "action": c["decision"]["action"],
                       "money": bool(c.get("reply") and c["reply"].get("money")) or c["decision"]["action"] in
                       ("payout", "record_sale", "apply_payments")} for c in pending],
            "agent": rules()["agent"], "mode": {"demo": DEMO, "live": sie.LIVE.get()}}


@app.get("/api/state")
def get_state() -> dict[str, Any]:
    return _summary(ledger.load())


@app.get("/api/cases/{case_id}")
def get_case(case_id: str) -> dict[str, Any]:
    case = ledger.load()["cases"].get(case_id)
    if not case:
        raise HTTPException(404, "no such case")
    return case


def _process(message_id: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    with _work:
        state = ledger.load()
        message = next((m for m in state["messages"] if m["id"] == message_id), None)
        if not message:
            raise HTTPException(404, "no such message")
        old = state["cases"].get(f"C-{message_id}")
        if old and old["approval"]["state"] == "approved":
            raise HTTPException(409, "this case is already approved")
        blocked: list[str] = []
        token = sie.BLOCKED.set(blocked)
        try:
            case = pipeline.process(state, message, overrides)
        finally:
            sie.BLOCKED.reset(token)
        if blocked:  # don't keep a case built from refused calls; ask for the passcode instead
            raise HTTPException(401, "passcode: this message needs live AI models (no saved result for it). "
                                     "Enter the demo passcode to run them.")
        case["id"] = f"C-{message_id}"
        state["cases"][case["id"]] = case
        ledger.audit(state, "agent", "processed", f"{message_id} → {case['decision']['status']}: "
                     f"{case['decision']['summary']}", case["id"])
        ledger.save(state)
        return case


@app.post("/api/messages/{message_id}/process")
def process_message(message_id: str) -> dict[str, Any]:
    return _process(message_id)


@app.post("/api/cases/{case_id}/resolve")
def resolve(case_id: str, farmer_id: str = Form(...)) -> dict[str, Any]:
    state = ledger.load()
    if farmer_id not in state["farmers"]:
        raise HTTPException(400, "unknown farmer")
    ledger.audit(state, "person", "chose farmer", f"{case_id}: {farmer_id}", case_id)
    ledger.save(state)
    return _process(case_id.removeprefix("C-"), {"farmer_id": farmer_id})


@app.post("/api/cases/{case_id}/approve")
def approve(case_id: str, by: str = Form("agent")) -> dict[str, Any]:
    with _work:
        state = ledger.load()
        case = state["cases"].get(case_id)
        if not case:
            raise HTTPException(404, "no such case")
        if case["approval"]["state"] != "pending":
            raise HTTPException(409, f"case is already {case['approval']['state']}")
        if case["decision"]["status"] not in ("ready", "question") or (case["decision"]["status"] == "question"
                                                                        and case["changes"]):
            raise HTTPException(409, f"a {case['decision']['status']} case can't be approved")
        done = pipeline.apply(state, case)
        case["approval"] = {"state": "approved", "by": by, "at": ledger.now(), "done": done}
        ledger.audit(state, by, "approved", "; ".join(done) or "reply sent", case_id)
        ledger.save(state)
        return case


@app.post("/api/cases/{case_id}/reject")
def reject(case_id: str, note: str = Form(""), by: str = Form("agent")) -> dict[str, Any]:
    with _work:
        state = ledger.load()
        case = state["cases"].get(case_id)
        if not case or case["approval"]["state"] != "pending":
            raise HTTPException(409, "nothing to reject")
        case["approval"] = {"state": "rejected", "by": by, "at": ledger.now(), "note": note}
        ledger.audit(state, by, "rejected", note or "rejected", case_id)
        ledger.save(state)
        return case


@app.post("/api/messages")
async def new_message(text: str = Form(""), from_name: str = Form("Unknown sender"), from_phone: str = Form(""),
                      file: UploadFile | None = File(None)) -> dict[str, Any]:
    _need_live()
    name = None
    if file and file.filename:
        suffix = Path(file.filename).suffix.lower()
        try:
            ingest.channel_for(Path(file.filename), text)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        data = await file.read()
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "file too large (20 MB max)")
        UPLOADS.mkdir(parents=True, exist_ok=True)
        name = f"{uuid.uuid4().hex[:12]}{suffix}"
        (UPLOADS / name).write_bytes(data)
    if not name and not text.strip():
        raise HTTPException(400, "send some text or a file")
    with _work:
        state = ledger.load()
        message = {"id": f"M-{len(state['messages']) + 1:02d}", "from_name": from_name.strip() or "Unknown sender",
                   "from_phone": from_phone.strip(), "sent_at": ledger.now(), "text": text.strip(),
                   "channel": ingest.channel_for(Path(name) if name else None, text),
                   **({"file": str(UPLOADS / name)} if name else {})}
        state["messages"].append(message)
        ledger.audit(state, "whatsapp", "received", f"{message['id']} from {message['from_name']}")
        ledger.save(state)
        return message


MAX_BOOK_ROWS = 300


def _next_id(prefix: str, ids: Any, start: int) -> str:
    numbers = [int(i.split("-")[1]) for i in ids if i.split("-")[1].isdigit()]
    return f"{prefix}-{max(numbers, default=start) + 1}"


def _clean(value: str, limit: int = 80) -> str:
    return " ".join(value.split())[:limit]


@app.post("/api/books/farmer")
def add_farmer(name: str = Form(...), father_name: str = Form(""), village: str = Form(...), phone: str = Form(""),
               language: str = Form("hi"), nicknames: str = Form(""), advance: float = Form(0),
               name_local: str = Form(""), village_local: str = Form(""), father_local: str = Form("")) -> dict[str, Any]:
    """Judges and agents can add their own farmers; the agent matches messages against them straight away."""
    with _work:
        state = ledger.load()
        if len(state["farmers"]) >= MAX_BOOK_ROWS:
            raise HTTPException(400, "the books are full for this demo")
        name, village = _clean(name), _clean(village)
        if not name or not village:
            raise HTTPException(400, "a farmer needs a name and a village")
        fid = _next_id("F", state["farmers"], 100)
        state["farmers"][fid] = {
            "farmer_id": fid, "name": name, "name_local": _clean(name_local) or name, "father_name": _clean(father_name),
            "father_local": _clean(father_local) or _clean(father_name), "nicknames": [n.strip() for n in nicknames.split(",") if n.strip()][:6],
            "village": village, "village_local": _clean(village_local) or village, "phone": _clean(phone, 20),
            "language": language if language in ("hi", "mr", "en", "hinglish") else "hi", "advance_outstanding": max(0.0, advance)}
        ledger.audit(state, "person", "added farmer", f"{fid} {name}, {village}")
        ledger.save(state)
        return state["farmers"][fid]


@app.post("/api/books/buyer")
def add_buyer(name: str = Form(...), city: str = Form(""), aliases: str = Form(""), phone: str = Form(""),
              language: str = Form("en"), credit_limit: float = Form(200000), outstanding: float = Form(0)) -> dict[str, Any]:
    with _work:
        state = ledger.load()
        if len(state["buyers"]) >= MAX_BOOK_ROWS:
            raise HTTPException(400, "the books are full for this demo")
        name = _clean(name)
        if not name:
            raise HTTPException(400, "a buyer needs a name")
        bid = _next_id("B", state["buyers"], 200)
        state["buyers"][bid] = {"buyer_id": bid, "name": name, "city": _clean(city), "phone": _clean(phone, 20),
                                "aliases": [a.strip() for a in (aliases or name).split(",") if a.strip()][:8],
                                "language": language if language in ("hi", "mr", "en", "hinglish") else "en",
                                "credit_limit": max(1.0, credit_limit), "outstanding": max(0.0, outstanding)}
        ledger.audit(state, "person", "added buyer", f"{bid} {name}")
        ledger.save(state)
        return state["buyers"][bid]


@app.post("/api/books/lot")
def add_lot(farmer_id: str = Form(...), commodity: str = Form(...), bags: int = Form(...), vehicle: str = Form(""),
            net_kg: float = Form(0), buyer_id: str = Form(""), rate_per_quintal: float = Form(0)) -> dict[str, Any]:
    with _work:
        state = ledger.load()
        if farmer_id not in state["farmers"]:
            raise HTTPException(400, "unknown farmer")
        if commodity not in state["commodities"]:
            raise HTTPException(400, "unknown crop")
        if buyer_id and buyer_id not in state["buyers"]:
            raise HTTPException(400, "unknown buyer")
        if len(state["lots"]) >= MAX_BOOK_ROWS or not 1 <= bags <= 10000:
            raise HTTPException(400, "check the number of bags")
        lot_id = ledger.next_lot_id(state)
        sold = bool(buyer_id and net_kg > 0 and rate_per_quintal > 0)
        state["lots"][lot_id] = {"lot_id": lot_id, "farmer_id": farmer_id, "commodity": commodity, "bags": bags,
                                 "vehicle": _clean(vehicle, 20), "arrival_date": ledger.now()[:10],
                                 "net_kg": net_kg or None, "buyer_id": buyer_id or None,
                                 "rate_per_quintal": rate_per_quintal or None,
                                 "status": "sold" if sold else ("weighed" if net_kg > 0 else "arrived")}
        ledger.audit(state, "person", "added lot", f"{lot_id} for {farmer_id}")
        ledger.save(state)
        return state["lots"][lot_id]


@app.api_route("/api/demo", methods=["GET", "HEAD"])  # HEAD too: uptime monitors ping with HEAD
def demo_info() -> dict[str, Any]:
    """The demo passcode is shown on purpose: judges are meant to try their own data."""
    return {"demo": DEMO, "passcode": PASSCODE if DEMO else None}


@app.post("/api/reset")
def reset() -> dict[str, Any]:
    with _work:
        return _summary(ledger.reset())


@app.get("/api/prices/{commodity}")
def prices(commodity: str) -> dict[str, Any]:
    return reference_price(commodity)


_warm: dict[str, Any] = {"running": False, "done": []}


def _start_warm() -> dict[str, Any]:
    """Touch every model that a case uses, all at once, so cold ones start in parallel."""
    if _warm["running"]:
        return _warm
    _warm.update(running=True, done=[])
    jobs = [("translate_fast", lambda: sie.client().generate(model("translate_fast"), "<2mr> warm up",
                                                              max_new_tokens=8)),
            ("translate_good", lambda: sie.client().chat_completions(model("translate_good"), [
                {"role": "user", "content": "Translate into Marathi: hello"}], max_completion_tokens=16)),
            ("llm", lambda: sie.client().chat_completions(model("llm"), [{"role": "user", "content": "hi"}],
                                                          max_completion_tokens=4)),
            ("guard", lambda: sie.client().chat_completions(model("guard"), [{"role": "user", "content": "hi"}],
                                                            max_completion_tokens=8))]
    pending = [len(jobs)]
    lock = threading.Lock()

    def run(role: str, job: Any) -> None:
        try:
            job()
            note = model(role)
        except Exception as error:  # report and keep warming the others
            note = f"{model(role)} failed: {str(error)[:80]}"
        with lock:
            _warm["done"].append(note)
            pending[0] -= 1
            if pending[0] == 0:
                _warm["running"] = False

    for role, job in jobs:
        threading.Thread(target=run, args=(role, job), daemon=True).start()
    return {"running": True, "done": []}


@app.post("/api/warmup")
def warmup() -> dict[str, Any]:
    """Cold SIE models can take a minute to start; touch each one before a demo."""
    _need_live()
    return _start_warm()


@app.on_event("startup")
def _warm_on_start() -> None:
    if env("DATA_GOV_IN_KEY"):
        start_background_refresh()
    if not DEMO and env("SIE_API_KEY"):
        _start_warm()


@app.get("/api/warmup")
def warmup_status() -> dict[str, Any]:
    return _warm


@app.exception_handler(Exception)
def on_error(_, error: Exception) -> JSONResponse:
    return JSONResponse({"detail": f"{type(error).__name__}: {str(error)[:300]}"}, status_code=500)


if __name__ == "__main__":
    import uvicorn

    # Hosts like Railway and Render pass PORT and need 0.0.0.0; locally it stays on 127.0.0.1:8000.
    uvicorn.run(app, host=env("HOST") or "127.0.0.1", port=int(env("PORT") or 8000), proxy_headers=True,
                forwarded_allow_ips="*")
