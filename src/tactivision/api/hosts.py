"""Refuse requests whose ``Host`` header is not one this server is meant to be reached by.

A web page on another site can point its own domain name at 127.0.0.1 (DNS rebinding). The
browser then lets that page read this server's responses, but it still sends the page's domain
as ``Host``. This is not authentication: any program that can connect may send any ``Host``.
"""

from __future__ import annotations

import os
import re

from starlette.responses import JSONResponse

# Accepted only with the port the server is actually listening on.
LOOPBACK = frozenset({"127.0.0.1", "localhost", "[::1]"})

_HOST = re.compile(r"(\[[0-9a-f:.]+\]|[a-z0-9.-]+)(?::([0-9]{1,5}))?")


def _configured() -> list[str]:
    """Extra names: ``TACTIVISION_ALLOWED_HOSTS``, and the public name Render provides."""
    values = os.environ.get("TACTIVISION_ALLOWED_HOSTS", "").split(",")
    values.append(os.environ.get("RENDER_EXTERNAL_HOSTNAME", ""))
    return [v.strip().lower() for v in values if v.strip()]


def allowed(host: str, listening_port: int | None, scheme: str = "http") -> bool:
    """A loopback name needs the listening port. A configured ``name`` accepts any port (a
    proxy may change it); a configured ``name:port`` only that one."""
    host = host.lower()
    match = _HOST.fullmatch(host)
    if not match:
        return False
    name, port = match.group(1), match.group(2)
    number = int(port) if port else 443 if scheme in ("https", "wss") else 80
    if name in LOOPBACK and number == listening_port:
        return True
    return host in _configured() or name in _configured()


class HostCheck:
    """ASGI middleware covering every route, including the static pages."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        hosts = [v.decode("latin-1") for k, v in scope["headers"] if k == b"host"]
        server = scope.get("server")
        if len(hosts) == 1 and allowed(hosts[0], server[1] if server else None, scope["scheme"]):
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            return await send({"type": "websocket.close", "code": 1008})
        response = JSONResponse({"detail": "Unrecognised Host header."}, status_code=400)
        return await response(scope, receive, send)
