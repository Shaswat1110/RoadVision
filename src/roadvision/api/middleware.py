"""Request IDs, access logs, body-size limits and a cross-site write check.

Written as plain ASGI because the size limit has to act while the body is still arriving. By the
time a FastAPI handler runs, the whole upload has already been written to a temporary file.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from urllib.parse import urlsplit

from roadvision.api.errors import error_body
from roadvision.api.logs import event, request_id

log = logging.getLogger("roadvision.access")
MB = 1024 * 1024


class _TooLarge(Exception):
    """Stops whoever is reading the body. FastAPI turns it into a 400, which is replaced below."""


class RequestMiddleware:
    def __init__(self, app, limits_mb: dict[str, int], default_mb: int = 1):
        self.app, self.limits, self.default = app, limits_mb, default_mb

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        rid = uuid.uuid4().hex[:12]
        token = request_id.set(rid)
        started, status, sent = time.perf_counter(), 500, False
        headers = {k.decode().lower(): v.decode("latin-1") for k, v in scope["headers"]}
        limit = self.limits.get(scope["path"], self.default)
        received, over = 0, False

        async def counted():
            nonlocal received, over
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit * MB:
                over = True
                raise _TooLarge
            return message

        async def tagged(message):
            nonlocal status, sent
            if over and not refusing:
                return
            if message["type"] == "http.response.start":
                status, sent = message["status"], True
                message["headers"] = [
                    *message["headers"],
                    (b"x-request-id", rid.encode()),
                    (b"x-content-type-options", b"nosniff"),
                ]
            await send(message)

        refusing = False

        async def refuse(code: int, name: str, text: str):
            nonlocal refusing
            refusing = True
            body = json.dumps(error_body(name, text)).encode()
            head = [(b"content-type", b"application/json"), (b"connection", b"close")]
            await tagged({"type": "http.response.start", "status": code, "headers": head})
            await tagged({"type": "http.response.body", "body": body})

        try:
            if scope["method"] not in ("GET", "HEAD", "OPTIONS") and _cross_site(headers):
                await refuse(403, "cross_site_request", "Requests from other sites are refused.")
            elif _declared_length(headers) > limit * MB:
                await refuse(413, "too_large", f"The upload is larger than the {limit} MB limit.")
            else:
                try:
                    await self.app(scope, counted, tagged)
                except _TooLarge:
                    pass
                if over and not sent:
                    await refuse(413, "too_large", f"The upload is over the {limit} MB limit.")
        finally:
            event(
                log,
                "request",
                method=scope["method"],
                path=scope["path"],
                status=status,
                ms=round((time.perf_counter() - started) * 1e3, 1),
            )
            request_id.reset(token)


def _declared_length(headers: dict[str, str]) -> int:
    value = headers.get("content-length", "0")
    return int(value) if value.isdigit() else 0


def _cross_site(headers: dict[str, str]) -> bool:
    """Binding to localhost does not stop another website's page from posting to it."""
    origin = headers.get("origin")
    if origin is None:
        return False  # not a browser form or fetch, e.g. curl
    return urlsplit(origin).netloc != headers.get("host")
