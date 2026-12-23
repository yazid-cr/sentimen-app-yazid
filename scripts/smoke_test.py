"""Vérifie les services locaux après le démarrage de Docker Compose."""
from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Callable

import httpx


def verifier(nom: str, controle: Callable[[], str]) -> bool:
    try:
        detail = controle()
    except (httpx.HTTPError, AssertionError, KeyError, TypeError, ValueError) as error:
        print(f"  [ÉCHEC] {nom} : {error}")
        return False
    print(f"  [OK] {nom}" + (f" : {detail}" if detail else ""))
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Teste l'API et l'interface Streamlit du TP6."
    )
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--ui", default="http://127.0.0.1:8501")
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args()
    api = args.api.rstrip("/")
    ui = args.ui.rstrip("/")
    successes = 0

    def api_health_reachable() -> str:
        response = httpx.get(f"{api}/health", timeout=args.timeout)
        if response.status_code != 200:
            raise AssertionError(f"HTTP {response.status_code}")
        return "HTTP 200"

    def api_health_contract() -> str:
        response = httpx.get(f"{api}/health", timeout=args.timeout)
        response.raise_for_status()
        body = response.json()
        if body.get("status") != "ok" or body.get("model") != "tfidf-logreg":
            raise AssertionError(f"contrat inattendu : {body}")
        return body["model"]

    def model_artifact_reported() -> str:
        response = httpx.get(f"{api}/health", timeout=args.timeout)
        response.raise_for_status()
        artifact = response.json().get("artifact")
        if artifact != "models/sentiment.joblib":
            raise AssertionError(f"artifact inattendu : {artifact}")
        return artifact

    def valid_prediction_status() -> str:
        response = httpx.post(
            f"{api}/predict",
            json={"text": "Livraison rapide et produit excellent."},
            timeout=args.timeout,
        )
        if response.status_code != 200:
            raise AssertionError(f"HTTP {response.status_code}: {response.text[:200]}")
        return "HTTP 200"

    def valid_prediction_contract() -> str:
        response = httpx.post(
            f"{api}/predict",
            json={"text": "Livraison rapide et produit excellent."},
            timeout=args.timeout,
        )
        response.raise_for_status()
        body = response.json()
        if body.get("label") not in {"POSITIVE", "NEGATIVE", "INDETERMINE"}:
            raise AssertionError(f"etiquette inattendue : {body.get('label')}")
        score = body.get("score")
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            raise AssertionError(f"score invalide : {score}")
        if not 0.0 <= score <= 1.0:
            raise AssertionError(f"score hors intervalle : {score}")
        return f"{body['label']}, confiance {score:.0%}"

    def empty_prediction_rejected() -> str:
        response = httpx.post(
            f"{api}/predict",
            json={"text": "   "},
            timeout=args.timeout,
        )
        if response.status_code != 422:
            raise AssertionError(f"HTTP {response.status_code}, attendu 422")
        return "HTTP 422"

    def oversized_prediction_rejected() -> str:
        response = httpx.post(
            f"{api}/predict",
            json={"text": "x" * 2001},
            timeout=args.timeout,
        )
        if response.status_code != 422:
            raise AssertionError(f"HTTP {response.status_code}, attendu 422")
        return "HTTP 422"

    def ui_health() -> str:
        response = httpx.get(f"{ui}/_stcore/health", timeout=args.timeout)
        if response.status_code != 200:
            raise AssertionError(f"HTTP {response.status_code}")
        return "HTTP 200"

    def ui_page() -> str:
        response = httpx.get(ui, timeout=args.timeout)
        if response.status_code != 200:
            raise AssertionError(f"HTTP {response.status_code}")
        if "streamlit" not in response.text.lower():
            raise AssertionError("la page ne ressemble pas à l'interface Streamlit")
        return "HTTP 200"

    controls = [
        ("API accessible", api_health_reachable),
        ("Contrat /health", api_health_contract),
        ("Chemin du modèle configuré", model_artifact_reported),
        ("POST /predict accepte un avis", valid_prediction_status),
        ("Réponse de prédiction conforme", valid_prediction_contract),
        ("Avis vide refusé", empty_prediction_rejected),
        ("Avis trop long refusé", oversized_prediction_rejected),
        ("Interface Streamlit saine", ui_health),
        ("Page Streamlit servie", ui_page),
    ]

    print(f"Test de réception : API {api} ; interface {ui}")
    for nom, controle in controls:
        successes += verifier(nom, controle)

    print(f"\nRésultat : {successes}/{len(controls)} vérifications réussies")
    return 0 if successes == len(controls) else 1


if __name__ == "__main__":
    sys.exit(main())
