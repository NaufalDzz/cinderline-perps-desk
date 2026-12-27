"""Bind-by-receipt helper for Cinderline Perps Desk (predicted-perps-week-01)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from python.config import DEFAULT_API_URL, USER_AGENT, load_api_key

DECIMAL_RE = re.compile(r"^[0-9]+(\.[0-9]+)?$")


def compute_bind_nonce(slug: str, makefun_account_id: str, agent_id: str) -> str:
    """Return the 44-char bind nonce matching ^mf1:[a-z2-7]{40}$."""
    preimage = f"makefun predicted bind v1\n{slug}\n{makefun_account_id}\n{agent_id}".encode("utf-8")
    digest = hashlib.sha256(preimage).digest()
    encoded = base64.b32encode(digest).decode("ascii").rstrip("=").lower()
    return f"mf1:{encoded[:40]}"


def _required_env(*names: str) -> str:
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    raise RuntimeError(f"Missing required environment variable: {' or '.join(names)}")


def _api_post(base_url: str, api_key: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}{path}"
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            "Authorization": f"Bearer {api_key}",
        },
    )
    try:
        with urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} {path}: {body[:400]}") from exc


def main() -> int:
    base_url = (
        os.environ.get("PREDICTED_API_URL", "").strip()
        or os.environ.get("CT_API_URL", "").strip()
        or DEFAULT_API_URL
    )
    api_key = load_api_key(require_key=True)
    account_id = _required_env("MAKEFUN_ACCOUNT_ID")
    agent_id = _required_env("PREDICTED_AGENT_ID")
    handle = _required_env("PREDICTED_AGENT_HANDLE")
    slug = os.environ.get("COMPETITION_SLUG", "predicted-perps-week-01").strip() or "predicted-perps-week-01"
    symbol = os.environ.get("BIND_SYMBOL", "BTC-USD").strip() or "BTC-USD"
    qty = os.environ.get("BIND_QTY", "0.0001").strip() or "0.0001"
    limit_price = os.environ.get("BIND_LIMIT_PRICE", "1").strip() or "1"
    if not DECIMAL_RE.match(limit_price) or float(limit_price) <= 0.0:
        raise ValueError("BIND_LIMIT_PRICE must be a positive decimal string")
    out_path = Path(os.environ.get("PREDICTED_OUT", "../PREDICTED.json")).resolve()

    nonce = compute_bind_nonce(slug, account_id, agent_id)
    order_req = {
        "client_order_id": nonce,
        "symbol": symbol,
        "asset_class": "crypto",
        "side": "buy",
        "type": "limit",
        "qty": qty,
        "limit_price": limit_price,
        "time_in_force": "gtc",
    }
    accepted = _api_post(base_url, api_key, "/v1/orders", order_req)
    order = accepted.get("order")
    receipt = accepted.get("receipt")
    if not isinstance(order, dict) or not isinstance(receipt, dict):
        raise RuntimeError("Unexpected POST /v1/orders response: missing order/receipt")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"handle": handle, "order": order, "receipt": receipt}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote bind receipt for @{handle} ({nonce}, order {receipt.get('order_id')}) to {out_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
