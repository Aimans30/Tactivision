import pytest


@pytest.fixture(autouse=True)
def _allow_the_test_client(monkeypatch):
    """Starlette's TestClient sends ``Host: testserver``, which the app would refuse."""
    monkeypatch.setenv("TACTIVISION_ALLOWED_HOSTS", "testserver")
    monkeypatch.delenv("RENDER_EXTERNAL_HOSTNAME", raising=False)
