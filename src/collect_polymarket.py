"""Live cross-sectional Polymarket order-book and open-interest collector.

Queries the public Polymarket Gamma API (market metadata, 24h volume, liquidity,
open interest, category, CLOB token IDs) and CLOB REST API (`/book` endpoint for
resting bids/asks), writing a timestamped JSON snapshot to `data/live_snapshots/`.

Note: On networks where `*.polymarket.com` is DNS-blocked or geo-restricted,
this collector fails cleanly with an informative network diagnostic rather than
fabricating data.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

GAMMA_MARKETS_URL = "https://gamma-api.polymarket.com/markets"
CLOB_BOOK_URL = "https://clob.polymarket.com/book"
CLOB_PRICES_HISTORY_URL = "https://clob.polymarket.com/prices-history"
USER_AGENT = "pm-depth-cost-collector/1.0"


def _parse_token_ids(raw_ids: Any) -> List[str]:
    if isinstance(raw_ids, list):
        return [str(x) for x in raw_ids]
    if isinstance(raw_ids, str):
        try:
            parsed = json.loads(raw_ids)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            pass
    return []


def fetch_active_markets(
    limit: int = 200,
    order_by: str = "volume24hr",
    timeout: float = 15.0,
) -> List[Dict[str, Any]]:
    """Fetch active open binary markets from the Polymarket Gamma API."""
    markets: List[Dict[str, Any]] = []
    offset = 0
    page_size = min(100, limit)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    while len(markets) < limit:
        params = {
            "active": "true",
            "closed": "false",
            "limit": page_size,
            "offset": offset,
            "order": order_by,
            "ascending": "false",
        }
        resp = session.get(GAMMA_MARKETS_URL, params=params, timeout=timeout)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        markets.extend(batch)
        offset += len(batch)
        if len(batch) < page_size:
            break
        time.sleep(0.15)
    return markets[:limit]


def fetch_order_book(
    token_id: str,
    session: Optional[requests.Session] = None,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """Fetch the full resting L2 order book for a single CLOB outcome token."""
    s = session or requests.Session()
    resp = s.get(
        CLOB_BOOK_URL,
        params={"token_id": token_id},
        headers={"User-Agent": USER_AGENT},
        timeout=timeout,
    )
    resp.raise_for_status()
    raw = resp.json()
    bids = sorted(
        [(float(lv["price"]), float(lv["size"])) for lv in raw.get("bids", [])],
        key=lambda x: x[0],
        reverse=True,
    )
    asks = sorted(
        [(float(lv["price"]), float(lv["size"])) for lv in raw.get("asks", [])],
        key=lambda x: x[0],
    )
    return {
        "token_id": token_id,
        "timestamp": raw.get("timestamp"),
        "tick_size": float(raw.get("tick_size", 0.01)),
        "bids": bids,
        "asks": asks,
    }


def collect_snapshot(
    out_dir: Path,
    n_markets: int = 200,
    sleep_sec: float = 0.1,
    timeout: float = 15.0,
) -> Path:
    """Collect cross-sectional market metadata + YES order-book snapshots."""
    captured_at = datetime.now(timezone.utc)
    markets = fetch_active_markets(limit=n_markets, timeout=timeout)

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    records: List[Dict[str, Any]] = []

    for m in markets:
        token_ids = _parse_token_ids(m.get("clobTokenIds"))
        if not token_ids:
            continue
        yes_token = token_ids[0]
        try:
            book = fetch_order_book(yes_token, session=session, timeout=timeout)
        except requests.RequestException:
            continue
        records.append(
            {
                "market_id": str(m.get("id", "")),
                "condition_id": str(m.get("conditionId", "")),
                "question": str(m.get("question", "")),
                "category": str(m.get("category", "")),
                "volume_24h": float(m.get("volume24hr") or 0.0),
                "volume_total": float(m.get("volumeNum") or m.get("volume") or 0.0),
                "liquidity_usd": float(m.get("liquidityNum") or m.get("liquidity") or 0.0),
                "open_interest": float(m.get("openInterest") or 0.0),
                "yes_token_id": yes_token,
                "bids": book["bids"],
                "asks": book["asks"],
                "tick_size": book["tick_size"],
            }
        )
        time.sleep(sleep_sec)

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = captured_at.strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"polymarket_snapshot_{stamp}.json"
    payload = {
        "captured_at_utc": captured_at.isoformat(),
        "n_markets": len(records),
        "records": records,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Collect live Polymarket Gamma + CLOB L2 order-book snapshots."
    )
    parser.add_argument("--n-markets", type=int, default=200)
    parser.add_argument("--out-dir", type=Path, default=Path("data/live_snapshots"))
    parser.add_argument("--timeout", type=float, default=15.0)
    args = parser.parse_args()
    try:
        out_path = collect_snapshot(args.out_dir, n_markets=args.n_markets, timeout=args.timeout)
        print(f"Saved live Polymarket snapshot to {out_path}")
        return 0
    except requests.RequestException as exc:
        print(
            f"Live Polymarket API unreachable ({exc}). "
            "Check whether *.polymarket.com is DNS-blocked or geo-restricted on this network."
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
