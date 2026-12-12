"""Today's mandi prices from Agmarknet (data.gov.in), cached with the time they were fetched."""

from __future__ import annotations

import json
import statistics
import threading
import time
from datetime import datetime
from typing import Any

import requests

from .config import CACHE, DATA, env, rules

RESOURCE = "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070"
MAX_AGE_S = 3 * 3600
REFRESH_EVERY_S = 2 * 3600  # the background refresher renews every crop well before MAX_AGE_S
PRICE_CROPS = ("Onion", "Potato", "Tomato", "Garlic", "Soyabean")
FETCH_TIMEOUT_S = 20
RETRY_AFTER_FAIL_S = 600  # after a failed live fetch, use the snapshot for a while instead of waiting again
_failed_at: dict[str, float] = {}
SNAPSHOT = DATA / "price_snapshot.json"


def _fetch(commodity: str, state: str) -> list[dict[str, Any]]:
    key = env("DATA_GOV_IN_KEY")
    if not key:
        raise ValueError("DATA_GOV_IN_KEY is not set")
    params = {"api-key": key, "format": "json", "limit": 200,
              "filters[state.keyword]": state, "filters[commodity]": commodity}
    # data.gov.in stalls requests sent with python-requests' default User-Agent.
    response = requests.get(RESOURCE, params=params, timeout=FETCH_TIMEOUT_S, headers={"User-Agent": "hisaab-ai/0.1"})
    response.raise_for_status()
    return response.json().get("records", [])


def _fetch_and_save(commodity: str, state: str, path: Any) -> dict[str, Any]:
    records = _fetch(commodity, state)
    payload = {"commodity": commodity, "state": state, "source": "live", "fetched_at":
               datetime.now().astimezone().isoformat(timespec="seconds"), "records": records}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def market_prices(commodity: str) -> dict[str, Any]:
    """Records for the commodity in the agent's state: the saved copy when there is one (renewed in the
    background, so a visitor never waits on data.gov.in), else a live fetch, else the snapshot."""
    state = rules()["agent"]["state"]
    path = CACHE / "prices" / f"{state}_{commodity}.json".replace(" ", "_")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if time.time() - _failed_at.get(commodity, 0.0) < RETRY_AFTER_FAIL_S:
        error: Exception = requests.ConnectionError("recent live fetch failed")
    else:
        try:
            return _fetch_and_save(commodity, state, path)
        except (requests.RequestException, ValueError) as caught:
            _failed_at[commodity] = time.time()
            error = caught
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8")).get(commodity, {"records": []})
    return {"commodity": commodity, "state": state, "source": f"snapshot (live fetch failed: {type(error).__name__})",
            "fetched_at": snapshot.get("fetched_at"), "records": snapshot.get("records", [])}


def refresh_all() -> None:
    """Renew every crop's saved prices from data.gov.in; a failure keeps the previous copy."""
    state = rules()["agent"]["state"]
    for crop in PRICE_CROPS:
        path = CACHE / "prices" / f"{state}_{crop}.json".replace(" ", "_")
        if path.exists() and time.time() - path.stat().st_mtime < MAX_AGE_S / 2:
            continue
        try:
            _fetch_and_save(crop, state, path)
        except (requests.RequestException, ValueError):
            pass


def start_background_refresh() -> None:
    """Keep prices fresh in a background thread, so no request ever waits for a live fetch."""
    def loop() -> None:
        while True:
            try:
                refresh_all()
            except Exception:  # never let the refresher die
                pass
            time.sleep(REFRESH_EVERY_S)

    threading.Thread(target=loop, daemon=True).start()


def reference_price(commodity: str) -> dict[str, Any]:
    """Median modal price (Rs/quintal) across the configured districts on the latest day reported."""
    payload = market_prices(commodity)
    districts = set(rules()["price_check"]["districts"])
    records = [r for r in payload["records"] if r.get("district") in districts] or payload["records"]
    if not records:
        return {"available": False, "source": payload["source"]}

    def day(r: dict[str, Any]) -> datetime:
        return datetime.strptime(r["arrival_date"], "%d/%m/%Y")

    latest = max(day(r) for r in records)
    today = [r for r in records if day(r) == latest]
    modals = [float(r["modal_price"]) for r in today if r.get("modal_price") not in (None, "", "0")]
    markets = sorted(({"market": r["market"].strip(), "district": r["district"], "min": float(r["min_price"]),
                       "modal": float(r["modal_price"]), "max": float(r["max_price"])} for r in today),
                     key=lambda m: -m["modal"])
    # Some markets report obvious errors (an onion modal of ₹10/q), so the range shown is the middle 80%.
    ordered = sorted(modals)
    def pct(p: float) -> float | None:
        return round(ordered[min(len(ordered) - 1, int(p * (len(ordered) - 1) + 0.5))]) if ordered else None

    return {"available": bool(modals), "commodity": commodity, "date": latest.strftime("%d %b %Y"),
            "median_modal": statistics.median(modals) if modals else None, "markets": markets,
            "p10_modal": pct(0.10), "p90_modal": pct(0.90),
            "source": payload["source"], "fetched_at": payload.get("fetched_at")}
