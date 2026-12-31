"""Private owner dashboard: a tiny read-only web server inside the bot process (stdlib asyncio, no
framework). It listens on 127.0.0.1 only, so it is unreachable from the internet; the owner opens it
through an SSH tunnel:

    gcloud compute ssh <vm> -- -L 8080:localhost:8080      then open http://localhost:8080

Routes: /  -> web/dashboard.html,  /api/data?days=N  -> analytics.dashboard_data(N) as JSON,
/accuracy -> web/accuracy.html,  /api/accuracy?days=N -> export_dataset.accuracy_data(N) (profiles + posts + verdicts).
DASHBOARD_PORT (env, default 8080; 0 = off). Requests whose Host isn't localhost are refused (a web
page elsewhere can't read it through DNS rebinding).
"""
import asyncio
import json
import logging
import os
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import analytics

logger = logging.getLogger(__name__)

WEB = Path(__file__).resolve().parent / "web"
PAGE = WEB / "dashboard.html"
ACCURACY_PAGE = WEB / "accuracy.html"
ALLOWED_DAYS = (7, 14, 30, 90)
LOCAL_HOSTS = ("localhost", "127.0.0.1")


def port() -> int:
    value = os.environ.get("DASHBOARD_PORT", "8080").strip()
    return int(value) if value.isdigit() else 0


def _response(status: str, body: bytes, content_type: str) -> bytes:
    head = (f"HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {len(body)}\r\n"
            "Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\n"
            "Connection: close\r\n\r\n")
    return head.encode() + body


async def handle_request(raw: bytes) -> bytes:
    """One HTTP request (head only) -> the full response bytes. Separate from the socket for tests."""
    try:
        lines = raw.decode("latin-1").split("\r\n")
        method, target, _ = lines[0].split(" ", 2)
        headers = {k.strip().lower(): v.strip() for k, _, v in (line.partition(":") for line in lines[1:] if line)}
    except ValueError:
        return _response("400 Bad Request", b"bad request", "text/plain")
    host = headers.get("host", "").rsplit(":", 1)[0].strip("[]")
    if host not in LOCAL_HOSTS:
        return _response("403 Forbidden", b"open it through the SSH tunnel: http://localhost:<port>", "text/plain")
    if method != "GET":
        return _response("405 Method Not Allowed", b"read-only", "text/plain")
    url = urlsplit(target)
    if url.path == "/":
        return _response("200 OK", PAGE.read_bytes(), "text/html; charset=utf-8")
    if url.path == "/accuracy":
        return _response("200 OK", ACCURACY_PAGE.read_bytes(), "text/html; charset=utf-8")
    if url.path == "/api/accuracy":
        import export_dataset
        try:
            days = int(parse_qs(url.query).get("days", ["90"])[0])
        except ValueError:
            days = 90
        days = days if days in ALLOWED_DAYS else 90
        try:
            data = await export_dataset.accuracy_data(days)
        except Exception:
            logger.exception("Accuracy data failed")
            return _response("500 Internal Server Error", b'{"error": "see the bot log"}', "application/json")
        return _response("200 OK", json.dumps(data, ensure_ascii=False, default=str).encode(), "application/json")
    if url.path == "/api/data":
        try:
            days = int(parse_qs(url.query).get("days", ["30"])[0])
        except ValueError:
            days = 30
        days = days if days in ALLOWED_DAYS else 30
        try:
            data = await analytics.dashboard_data(days)
        except Exception:
            logger.exception("Dashboard data failed")
            return _response("500 Internal Server Error", b'{"error": "see the bot log"}', "application/json")
        return _response("200 OK", json.dumps(data, ensure_ascii=False, default=str).encode(), "application/json")
    return _response("404 Not Found", b"not found", "text/plain")


async def _serve_one(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        raw = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10)
        writer.write(await handle_request(raw))
        await writer.drain()
    except (asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError):
        pass
    finally:
        writer.close()


async def start() -> asyncio.AbstractServer | None:
    """Started by main.py. None if DASHBOARD_PORT=0 or the port is taken (the bot keeps running)."""
    if not (p := port()):
        return None
    try:
        server = await asyncio.start_server(_serve_one, "127.0.0.1", p)
    except OSError as exc:
        logger.warning("Dashboard not started on port %s: %s", p, exc)
        return None
    logger.info("Dashboard on http://127.0.0.1:%s (open it through an SSH tunnel)", p)
    return server
