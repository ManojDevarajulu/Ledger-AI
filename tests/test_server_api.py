import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient

from src.llm_client import LLMError
from web import server

client = TestClient(server.app)


def ask(monkeypatch, outcome):
    def synthesize(**_):
        if isinstance(outcome, Exception):
            raise outcome
        return server.FinancialSynthesis(**outcome)

    monkeypatch.setattr(server.llm_agent, "api_key", "test-key")
    monkeypatch.setattr(server.llm_agent, "synthesize", synthesize)
    return client.post("/api/query", json={"case_id": "fb_msft_01"}).json()


def test_answer_is_computed_from_the_models_formula(monkeypatch):
    data = ask(monkeypatch, {"narrative": "n", "formula": "(2 - 1) / 1 * 100"})
    assert data["status"] == "CALCULATED"
    assert data["numeric_result"] == "100.00"


def test_model_failure_is_shown_as_an_error(monkeypatch):
    data = ask(monkeypatch, LLMError("quota"))
    assert data["status"] == "ERROR"
    assert data["numeric_result"] is None


def test_without_a_model_nothing_is_marked_calculated(monkeypatch):
    monkeypatch.setattr(server.llm_agent, "api_key", "")
    data = client.post("/api/query", json={"case_id": "fb_msft_01"}).json()
    assert data["status"] == "UNVERIFIED"
    assert data["numeric_result"] is None


def test_benchmark_endpoint_returns_the_saved_file(monkeypatch, tmp_path):
    saved = tmp_path / "summary.json"
    saved.write_text(json.dumps({"model": "m", "conditions": {}}), encoding="utf-8")
    monkeypatch.setattr(server, "RESULTS_PATH", saved)
    assert client.get("/api/benchmark").json() == {"model": "m", "conditions": {}}


def test_pages_and_filings_load():
    assert len(client.get("/api/filings").json()["filings"]) == 20
    assert client.get("/api/health").json()["status"] == "HEALTHY"
    assert "LEDGER" in client.get("/").text
