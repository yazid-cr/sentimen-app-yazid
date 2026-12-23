"""Points d'entrée HTTP du service de prédiction."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import AsyncIterator
from urllib.error import URLError
from urllib.request import urlopen

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from api.model import SentimentClassifier, load_classifier
from api.rag_router import router as rag_router
from api.schemas import HealthResponse, PredictionRequest, PredictionResponse


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    try:
        application.state.classifier = load_classifier()
    except FileNotFoundError:
        application.state.classifier = None
    application.state.rag = None
    yield


app = FastAPI(
    title="API d'analyse de sentiment",
    description="Classification des avis clients avec abstention sous le seuil.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(rag_router)


def get_classifier(request: Request) -> SentimentClassifier:
    classifier = getattr(request.app.state, "classifier", None)
    if not isinstance(classifier, SentimentClassifier):
        raise HTTPException(
            status_code=503,
            detail="Modèle non chargé : lancez python src/train.py.",
        )
    return classifier


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    get_classifier(request)
    return HealthResponse(
        status="ok",
        model="tfidf-logreg",
        artifact="models/sentiment.joblib",
    )


@app.get("/health/mlflow")
def mlflow_health() -> dict[str, str]:
    url = os.getenv("MLFLOW_HEALTH_URL", "http://127.0.0.1:5000/health")
    try:
        with urlopen(url, timeout=3) as response:
            if response.status != 200:
                raise HTTPException(status_code=503, detail="MLflow indisponible.")
    except (OSError, URLError) as error:
        raise HTTPException(status_code=503, detail="MLflow indisponible.") from error
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(
    payload: PredictionRequest,
    request: Request,
) -> PredictionResponse:
    classifier = get_classifier(request)
    try:
        result = classifier.predict(payload.text)
    except ValueError:
        raise HTTPException(
            status_code=500,
            detail="Erreur interne de l'API.",
        ) from None
    return PredictionResponse(**result)
