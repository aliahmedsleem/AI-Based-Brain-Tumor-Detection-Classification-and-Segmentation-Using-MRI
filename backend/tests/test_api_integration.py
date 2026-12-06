from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_without_checkpoints(monkeypatch):
    monkeypatch.delenv("NEUROSCOPE_MODEL_PATH", raising=False)
    monkeypatch.delenv("NEUROSCOPE_CLASSIFIER_PATH", raising=False)
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["model_configured"] is False
    assert response.json()["classifier_checkpoint_present"] is False


def test_registry_reports_presence_not_validation(monkeypatch, tmp_path):
    checkpoint = tmp_path / "dummy.pt"
    checkpoint.write_bytes(b"not a real model")
    monkeypatch.setenv("NEUROSCOPE_MODEL_PATH", str(checkpoint))
    monkeypatch.delenv("NEUROSCOPE_CLASSIFIER_PATH", raising=False)
    response = client.get("/api/ai/models")
    assert response.status_code == 200
    models = {m["id"]: m for m in response.json()["models"]}
    assert models["segmentation"]["status"] == "checkpoint_present_unverified"
    assert models["classification"]["status"] == "checkpoint_missing"
    assert all(m["clinical_validated"] is False for m in models.values())


def test_missing_study_report():
    assert client.get("/api/studies/nonexistent/ai/report").status_code == 404


def test_api_contract():
    paths = client.get("/openapi.json").json()["paths"]
    for path in ("/api/ai/models", "/api/ai/classifier-performance", "/api/ai/classify-image", "/api/studies/{study_id}/ai/classify-slice", "/api/studies/{study_id}/ai/report"):
        assert path in paths
