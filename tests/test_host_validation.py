"""Only the intended Host values reach the application."""

from __future__ import annotations

import asyncio
import importlib

import pytest
from fastapi.testclient import TestClient

from tactivision.api.hosts import HostCheck
from tactivision.video_analysis.jobs import JobStore

app = importlib.import_module("tactivision.api.app").app

ROUTES = ["/api/health", "/api/video/jobs", "/video/", "/video/video.js"]


@pytest.fixture
def client(tmp_path, monkeypatch) -> TestClient:
    monkeypatch.setenv("TACTIVISION_VIDEO_DIR", str(tmp_path / "video"))
    monkeypatch.delenv("TACTIVISION_ALLOWED_HOSTS")  # the defaults, as a user runs it
    return TestClient(app, base_url="http://127.0.0.1:8000")


@pytest.mark.parametrize("host", ["127.0.0.1:8000", "localhost:8000", "LocalHost:8000",
                                  "[::1]:8000"])
def test_local_addresses_are_served(client, host):
    for route in ROUTES:
        assert client.get(route, headers={"Host": host}).status_code == 200, route


@pytest.mark.parametrize(
    "host",
    [
        "evil.example", "evil.example:8000", "testserver",
        "127.0.0.1.evil.example:8000", "localhost.evil.example:8000", "localhost.:8000",
        "evil.example@127.0.0.1:8000", "127.0.0.1:8000.evil.example",
        "127.0.0.1:8000, evil.example", "127.0.0.2:8000", "0.0.0.0:8000", "192.168.1.5:8000",
        "127.0.0.1:9999", "localhost", "::1", "",
    ],
)
def test_other_hosts_are_refused_on_every_route(client, host):
    for route in ROUTES:
        response = client.get(route, headers={"Host": host})
        assert response.status_code == 400, route
        assert response.json() == {"detail": "Unrecognised Host header."}


def test_a_rebound_domain_cannot_read_or_create_anything(client):
    # After rebinding, the page's Origin and Host agree, so the same-origin check passes it.
    headers = {"Host": "evil.example:8000", "Origin": "http://evil.example:8000",
               "Content-Type": "application/octet-stream"}
    upload = client.post("/api/video/jobs", params={"filename": "a.mp4", "x": 0.5, "y": 0.5,
                                                    "t": 0}, content=b"x", headers=headers)
    assert upload.status_code == 400 and "Host" in upload.json()["detail"]
    job = "0" * 32
    for method, path in [
        ("GET", "/api/video/jobs"), ("GET", f"/api/video/jobs/{job}"),
        ("GET", f"/api/video/jobs/{job}/artifacts/summary.json"),
        ("POST", f"/api/video/jobs/{job}/retry"), ("GET", "/api/matches"),
        ("POST", "/api/matches/x/ask"),
    ]:
        assert client.request(method, path, headers=headers).status_code == 400, path
    assert JobStore().list() == []


def test_configured_names(client, monkeypatch):
    def status(host):
        return client.get("/api/health", headers={"Host": host}).status_code

    monkeypatch.setenv("TACTIVISION_ALLOWED_HOSTS", " box.lan , localhost:9000 ")
    assert status("box.lan") == status("box.lan:1234") == status("localhost:9000") == 200
    assert status("localhost:9001") == status("other.lan") == status("a.box.lan") == 400


def test_the_public_name_render_provides_is_accepted(client, monkeypatch):
    monkeypatch.setenv("RENDER_EXTERNAL_HOSTNAME", "demo.onrender.com")
    assert client.get("/api/health", headers={"Host": "demo.onrender.com"}).status_code == 200
    assert client.get("/api/health", headers={"Host": "x.onrender.com"}).status_code == 400


@pytest.mark.parametrize("hosts", [[], [b"127.0.0.1:8000", b"evil.example"],
                                   [b"127.0.0.1:8000", b"127.0.0.1:8000"]])
def test_a_missing_or_repeated_host_header_is_refused(hosts):
    reached, sent = [], []

    async def inner(scope, receive, send):
        reached.append(1)

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "scheme": "http", "server": ("127.0.0.1", 8000),
             "headers": [(b"host", value) for value in hosts]}
    asyncio.run(HostCheck(inner)(scope, None, send))
    assert not reached and sent[0]["status"] == 400
