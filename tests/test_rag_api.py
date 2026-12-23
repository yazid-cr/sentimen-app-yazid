import sys
from types import ModuleType, SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.rag_router import router
from rag.errors import RagGenerationError


class FakeCollection:
    name = "cours"

    def __init__(self) -> None:
        self.ids = [f"existing-{n}" for n in range(139)]
        self.deleted: list[str] = []

    def count(self) -> int:
        return len(self.ids)

    def get(self) -> dict[str, list[str]]:
        return {"ids": self.ids.copy()}

    def delete(self, *, ids: list[str]) -> None:
        self.deleted.extend(ids)
        self.ids = [item for item in self.ids if item not in ids]


class FakeRag:
    def __init__(self) -> None:
        self.retriever = SimpleNamespace(col=FakeCollection(), emb=object())
        self.llm = SimpleNamespace(
            config=SimpleNamespace(model="faux", is_local=True)
        )

    def ask(self, question: str, *, k: int, tp: str | None) -> dict:
        if question == "panne du modèle":
            raise RagGenerationError("Le modèle est indisponible.")
        return {
            "answer": {
                "reponse": "Le cours recommande cette commande.",
                "citations": [
                    {
                        "source": "TP7_prerequis.md",
                        "section": "Installer Ollama",
                        "extrait": "ollama pull qwen2.5:3b",
                    }
                ],
                "confiance": 0.9,
                "hors_corpus": False,
            },
            "hits": [
                {
                    "source": "TP7_prerequis.md",
                    "section": "Installer Ollama",
                    "score": 0.8123,
                }
            ],
            "llm_appele": True,
            "citations_rejetees": 0,
            "latence_s": 1.2,
        }


def create_client() -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.state.rag = FakeRag()
    return TestClient(app)


def test_ask_returns_verified_answer_and_sources():
    with create_client() as client:
        response = client.post(
            "/v1/rag/ask",
            json={"question": "Comment installer Ollama ?"},
        )

    assert response.status_code == 200
    assert response.json()["answer"]["citations"][0]["source"] == "TP7_prerequis.md"
    assert response.json()["sources"][0]["score"] == 0.81


def test_ask_rejects_short_questions_and_invalid_tp():
    with create_client() as client:
        short = client.post("/v1/rag/ask", json={"question": "ok"})
        invalid_tp = client.post(
            "/v1/rag/ask",
            json={"question": "question valide", "tp": "sept"},
        )

    assert short.status_code == 422
    assert invalid_tp.status_code == 422


def test_model_errors_are_reported_as_bad_gateway():
    with create_client() as client:
        response = client.post(
            "/v1/rag/ask",
            json={"question": "panne du modèle"},
        )

    assert response.status_code == 502
    assert response.json()["detail"] == "Le modèle est indisponible."


def test_missing_optional_dependencies_return_setup_instructions(monkeypatch):
    app = FastAPI()
    app.include_router(router)
    app.state.rag = None
    monkeypatch.setitem(sys.modules, "rag.generate", None)

    with TestClient(app) as client:
        response = client.get("/v1/rag/stats")

    assert response.status_code == 503
    assert "requirements-rag.txt" in response.json()["detail"]


def test_stats_reports_local_index():
    with create_client() as client:
        response = client.get("/v1/rag/stats")

    assert response.status_code == 200
    assert response.json() == {
        "collection": "cours",
        "chunks": 139,
        "modele_llm": "faux",
        "local": True,
    }


def test_ingest_route_reports_index_counts(monkeypatch):
    module = ModuleType("rag.ingest")
    module.ingerer = lambda **_: {"TP7.md": {"chunks": 2, "tronques": 0}}
    monkeypatch.setitem(sys.modules, "rag.ingest", module)

    with create_client() as client:
        response = client.post("/v1/rag/ingest")

    assert response.status_code == 200
    assert response.json() == {
        "fichiers": {"TP7.md": {"chunks": 2, "tronques": 0}},
        "total": 139,
    }


def test_ingest_route_can_clear_the_index_before_rebuilding(monkeypatch):
    collection = FakeCollection()
    rag = FakeRag()
    rag.retriever.col = collection
    module = ModuleType("rag.ingest")
    module.ingerer = lambda **_: {"TP7.md": {"chunks": 2, "tronques": 0}}
    monkeypatch.setitem(sys.modules, "rag.ingest", module)
    app = FastAPI()
    app.include_router(router)
    app.state.rag = rag

    with TestClient(app) as client:
        response = client.post("/v1/rag/ingest", json={"vider": True})

    assert response.status_code == 200
    assert len(collection.deleted) == 139
    assert response.json()["total"] == 0


def test_rag_is_initialized_lazily(monkeypatch):
    module = ModuleType("rag.generate")
    module.RagPipeline = FakeRag
    monkeypatch.setitem(sys.modules, "rag.generate", module)
    app = FastAPI()
    app.include_router(router)
    app.state.rag = None

    with TestClient(app) as client:
        response = client.get("/v1/rag/stats")

    assert response.status_code == 200
    assert app.state.rag is not None


def test_missing_embedding_model_returns_setup_error(monkeypatch):
    class BrokenPipeline:
        def __init__(self) -> None:
            raise OSError("embedding unavailable")

    module = ModuleType("rag.generate")
    module.RagPipeline = BrokenPipeline
    monkeypatch.setitem(sys.modules, "rag.generate", module)
    app = FastAPI()
    app.include_router(router)
    app.state.rag = None

    with TestClient(app) as client:
        response = client.get("/v1/rag/stats")

    assert response.status_code == 503
    assert "Modèle d'embedding indisponible" in response.json()["detail"]


def test_standalone_rag_application_lifespan(monkeypatch):
    module = ModuleType("rag.generate")
    module.RagPipeline = FakeRag
    monkeypatch.setitem(sys.modules, "rag.generate", module)
    from api import rag_main

    monkeypatch.setattr(rag_main, "RagPipeline", FakeRag)

    with TestClient(rag_main.app) as client:
        response = client.get("/health")
        stats = client.get("/v1/rag/stats")

    assert response.json() == {"status": "ok", "rag": True}
    assert stats.json()["chunks"] == 139
