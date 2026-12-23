"""Routes /v1/rag : poser une question, réingérer, consulter l'état de l'index."""
from __future__ import annotations

from threading import Lock
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from rag.errors import RagGenerationError
from rag.schemas import RagAnswer

router = APIRouter(prefix="/v1/rag", tags=["rag"])
_RAG_LOCK = Lock()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=4, ge=1, le=10)
    tp: str | None = Field(default=None, pattern=r"^TP\d+$")


class AskResponse(BaseModel):
    answer: RagAnswer
    sources: list[dict[str, str | float]]
    llm_appele: bool
    citations_rejetees: int = 0
    latence_s: float | None = None


class IngestRequest(BaseModel):
    vider: bool = False


def get_rag(request: Request) -> Any:
    rag = getattr(request.app.state, "rag", None)
    if rag is not None:
        return rag

    try:
        from rag.generate import RagPipeline
    except ModuleNotFoundError as err:
        raise HTTPException(
            status_code=503,
            detail="Installez les dépendances TP7 avec pip install -r requirements-rag.txt.",
        ) from err

    with _RAG_LOCK:
        rag = getattr(request.app.state, "rag", None)
        if rag is None:
            try:
                rag = RagPipeline()
            except OSError as err:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "Modèle d'embedding indisponible. Téléchargez-le avec "
                        "sentence-transformers avant d'interroger le RAG."
                    ),
                ) from err
            request.app.state.rag = rag
    return rag


@router.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, request: Request) -> AskResponse:
    rag = get_rag(request)
    try:
        r = rag.ask(req.question, k=req.k, tp=req.tp)
    except RagGenerationError as err:
        raise HTTPException(status_code=502, detail=str(err)) from err
    sources = [
        {
            "source": hit["source"],
            "section": hit["section"],
            "score": round(hit["score"], 2),
        }
        for hit in r["hits"]
    ]
    return AskResponse(
        answer=r["answer"],
        sources=sources,
        llm_appele=r["llm_appele"],
        citations_rejetees=r.get("citations_rejetees", 0),
        latence_s=r.get("latence_s"),
    )


@router.post("/ingest")
def ingest(
    request: Request,
    body: IngestRequest | None = None,
) -> dict[str, Any]:
    from rag.ingest import ingerer

    rag = get_rag(request)
    collection = rag.retriever.col
    if body is not None and body.vider:
        ids = collection.get()["ids"]
        if ids:
            collection.delete(ids=ids)
    bilan = ingerer(col=collection, emb=rag.retriever.emb)
    return {"fichiers": bilan, "total": collection.count()}


@router.get("/stats")
def stats(request: Request) -> dict[str, str | int | bool]:
    rag = get_rag(request)
    col = rag.retriever.col
    return {
        "collection": col.name,
        "chunks": col.count(),
        "modele_llm": rag.llm.config.model,
        "local": rag.llm.config.is_local,
    }
