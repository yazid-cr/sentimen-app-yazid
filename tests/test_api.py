"""Tests du contrat HTTP, des limites et de l'abstention."""
from __future__ import annotations

from unittest.mock import MagicMock
from urllib.error import URLError

import pytest
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import strategies as st

from api.main import app
from api.model import SentimentClassifier
from sentiment_app.predict import Prediction


def predictor_positive(_: str) -> Prediction:
    return {"label": "positive", "score": 0.95}


def test_health_reports_the_model():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model": "tfidf-logreg",
        "artifact": "models/sentiment.joblib",
    }


def test_mlflow_health_reports_ready(monkeypatch):
    response = MagicMock()
    response.status = 200
    response.__enter__.return_value = response
    monkeypatch.setattr("api.main.urlopen", lambda *_args, **_kwargs: response)

    with TestClient(app) as client:
        result = client.get("/health/mlflow")

    assert result.status_code == 200
    assert result.json() == {"status": "ok"}


def test_mlflow_health_reports_unavailable(monkeypatch):
    def raise_unreachable(*_args, **_kwargs):
        raise URLError("unreachable")

    monkeypatch.setattr("api.main.urlopen", raise_unreachable)

    with TestClient(app) as client:
        result = client.get("/health/mlflow")

    assert result.status_code == 503
    assert result.json() == {"detail": "MLflow indisponible."}


def test_prediction_returns_label_and_score():
    with TestClient(app) as client:
        client.app.state.classifier = SentimentClassifier(predictor_positive)
        response = client.post("/predict", json={"text": "avis positif"})
    assert response.status_code == 200
    assert response.json() == {"label": "POSITIVE", "score": 0.95}


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        ({"text": ""}, 422),
        ({"text": "   "}, 422),
        ({"text": "a"}, 200),
        ({"text": "a" * 2000}, 200),
        ({"text": "a" * 2001}, 422),
        ({}, 422),
        ({"text": 42}, 422),
        ({"text": "avis", "extra": True}, 422),
    ],
)
def test_prediction_input_boundaries(payload: object, status: int):
    with TestClient(app) as client:
        client.app.state.classifier = SentimentClassifier(predictor_positive)
        response = client.post("/predict", json=payload)
    assert response.status_code == status
    if status == 422:
        errors = response.json()["detail"]
        assert isinstance(errors, list)
        assert all("loc" in error and "msg" in error and "type" in error for error in errors)


def test_non_json_body_returns_structured_validation_error():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            content=b"{",
            headers={"Content-Type": "application/json"},
        )
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)


@given(st.text(alphabet=st.sampled_from([" ", "\t", "\n", "\r", "\x85"]), max_size=50))
def test_all_whitespace_text_is_rejected(text: str):
    with TestClient(app) as client:
        response = client.post("/predict", json={"text": text})
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)


@given(st.text(min_size=1, max_size=64).filter(lambda value: bool(value.strip())))
def test_nonblank_text_within_limit_is_accepted(text: str):
    with TestClient(app) as client:
        client.app.state.classifier = SentimentClassifier(predictor_positive)
        response = client.post("/predict", json={"text": text})
    assert response.status_code == 200


def test_classifier_abstains_below_threshold():
    classifier = SentimentClassifier(
        lambda _: {"label": "negative", "score": 0.55}
    )
    assert classifier.predict("avis ambigu") == {
        "label": "INDETERMINE",
        "score": 0.55,
    }


def test_classifier_keeps_label_at_threshold():
    classifier = SentimentClassifier(
        lambda _: {"label": "positive", "score": 0.60}
    )
    assert classifier.predict("avis clair") == {
        "label": "POSITIVE",
        "score": 0.60,
    }


def test_classifier_rejects_unknown_model_label():
    classifier = SentimentClassifier(
        lambda _: {"label": "other", "score": 0.90}  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="étiquette inconnue"):
        classifier.predict("avis")


def test_classifier_rejects_invalid_abstention_threshold():
    with pytest.raises(ValueError, match="seuil"):
        SentimentClassifier(abstention_threshold=1.1)
