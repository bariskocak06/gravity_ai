"""Health endpoint tests."""
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    """Fixture: FastAPI test client."""
    return TestClient(app)


def test_health_ok(client):
    """Test health check returns 200 with correct schema."""
    response = client.get("/healthz")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ("ok", "loading")
    assert isinstance(data["pipelineReady"], bool)
    assert data["modelId"] == "black-forest-labs/FLUX.1-schnell"
    assert data["device"] in ("cuda", "cpu", "mps")


def test_health_no_auth_required(client):
    """Test health check does not require authentication."""
    response = client.get("/healthz")
    assert response.status_code == 200
