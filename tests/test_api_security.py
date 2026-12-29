"""The dashboard API must serve files only from inside the requested run folder."""

from __future__ import annotations

import importlib
import json

import pytest
from fastapi.testclient import TestClient

api = importlib.import_module("tactivision.api.app")


@pytest.fixture
def client(tmp_path, monkeypatch) -> TestClient:
    data = tmp_path / "data"
    for folder, name in (
        ("processed/run_a", "ok.json"),
        ("processed/run_a_secret", "secret.json"),
        ("private", "secret.json"),
    ):
        (data / folder).mkdir(parents=True)
        (data / folder / name).write_text(json.dumps({"where": folder}))
    # Files that would be served if the run id could point at data/ itself.
    (data / "match_bundle.json").write_text("{}")
    monkeypatch.setattr(api, "PROCESSED", data / "processed")
    return TestClient(api.app)


def test_a_file_inside_the_run_is_served(client):
    assert client.get("/api/matches/run_a/file?path=ok.json").json() == {"where": "processed/run_a"}


@pytest.mark.parametrize(
    "url",
    [
        "/api/matches/%2E%2E/file?path=private/secret.json",
        "/api/matches/%2E/file?path=run_a/ok.json",
        "/api/matches/%2E%2E",
        "/api/matches/%2E%2E/events",
        "/api/matches/%2E%2E/viz",
        "/api/matches/..%5Cprivate/file?path=secret.json",
        "/api/matches/run_a%20/file?path=ok.json",
        "/api/matches/run_a/file?path=../run_a_secret/secret.json",
        "/api/matches/run_a/file?path=../../private/secret.json",
        "/api/matches/run_a/file?path=..%5C..%5Cprivate%5Csecret.json",
        "/api/matches/run_a/file?path=%00",
    ],
)
def test_nothing_outside_the_run_is_reachable(client, url):
    assert client.get(url).status_code == 404


def test_absolute_paths_are_refused(client, tmp_path):
    target = tmp_path / "data" / "private" / "secret.json"
    response = client.get("/api/matches/run_a/file", params={"path": str(target)})
    assert response.status_code == 404


def test_other_origins_get_no_cors_permission(client):
    response = client.options(
        "/api/health",
        headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"},
    )
    assert "access-control-allow-origin" not in response.headers
    response = client.get("/api/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in response.headers


def test_football_upload_endpoint_is_gone(client):
    assert client.post("/api/runs").status_code in {404, 405}
