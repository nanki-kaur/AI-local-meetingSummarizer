import json
import runpy
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def api_client(monkeypatch, tmp_path):
    """Test API without loading expensive AI models."""

    pipeline = MagicMock()

    monkeypatch.setitem(sys.modules, "transformers", MagicMock())
    monkeypatch.setitem(sys.modules, "src.pipeline", pipeline)

    main_path = Path(__file__).resolve().parents[1] / "main.py"
    monkeypatch.chdir(tmp_path)

    app = runpy.run_path(str(main_path))["app"]

    engine = pipeline.MeetingSummarizerPipeline.return_value

    with TestClient(app) as client:
        yield client, engine


def test_health_check(api_client):
    client, _ = api_client

    response = client.get("/")

    assert response.status_code == 200
    assert "status" in response.json()


def test_valid_summary_response(api_client):
    client, engine = api_client

    summary = {
        "executive_summary": "Project approved",
        "key_points": ["Testing completed"],
        "decisions": ["Release approved"],
        "action_items": []
    }

    engine.process.return_value = json.dumps(summary)

    response = client.post(
        "/summarize",
        files={"file": ("meeting.wav", b"audio", "audio/wav")}
    )

    assert response.status_code == 200
    assert response.json() == summary
    engine.process.assert_called_once()


def test_invalid_model_output(api_client):
    client, engine = api_client

    engine.process.return_value = "invalid JSON"

    response = client.post(
        "/summarize",
        files={"file": ("meeting.wav", b"audio", "audio/wav")}
    )

    assert response.status_code == 500
    assert "validation" in response.json()["detail"].lower()


def test_missing_file(api_client):
    client, _ = api_client

    response = client.post("/summarize")

    assert response.status_code == 422


def test_pipeline_failure(api_client):
    client, engine = api_client

    engine.process.side_effect = RuntimeError("Model failure")

    response = client.post(
        "/summarize",
        files={"file": ("meeting.wav", b"audio", "audio/wav")}
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Meeting processing failed."