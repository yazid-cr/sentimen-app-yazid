"""Teste l'interface Streamlit du RAG contre une API locale."""
from __future__ import annotations

import argparse
import ipaddress
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "ui" / "rag_app.py"
CORPUS = ROOT / "data" / "corpus"
NOM_TEST = f"TP99_test_interface_{uuid4().hex}.md"
CODE_TEST = f"RAG-TEST-{uuid4().hex}"
CONTENU_TEST = f"""# TP99 : test d'interface

## Code de vérification

Le code temporaire de vérification est {CODE_TEST}.
"""
TIMEOUT_S = 900
RESULTATS: list[tuple[str, bool]] = []


def etape(titre: str) -> None:
    print(f"\n== {titre} ==")


def verifier(nom: str, condition: object, detail: str = "") -> bool:
    ok = bool(condition)
    RESULTATS.append((nom, ok))
    etat = "OK" if ok else "ÉCHEC"
    print(f"  [{etat}] {nom}" + (f" : {detail}" if detail else ""))
    return ok


def valeurs(elements) -> list[str]:
    return [str(element.value) for element in elements]


def contient(elements, fragment: str) -> bool:
    return any(fragment in valeur for valeur in valeurs(elements))


def bouton(at: AppTest, libelle: str):
    for element in at.button:
        if element.label == libelle:
            return element
    raise LookupError(f"Bouton « {libelle} » introuvable.")


def tableau(at: AppTest, colonne: str):
    for element in at.dataframe:
        if colonne in element.value.columns:
            return element.value
    return None


def documents(at: AppTest) -> list[str]:
    frame = tableau(at, "fichier")
    return [] if frame is None else list(frame["fichier"])


def chunks(at: AppTest) -> int | None:
    for metric in at.sidebar.metric:
        if metric.label.startswith("Chunks"):
            try:
                return int(metric.value)
            except (TypeError, ValueError):
                return None
    return None


def sans_exception(at: AppTest, nom: str) -> bool:
    detail = str(at.exception[0].message)[:200] if at.exception else ""
    return verifier(f"{nom} sans exception", not at.exception, detail)


def url_locale(url: str) -> bool:
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return False
    if host is None:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def reconstruire_index(api: str) -> None:
    fichier = CORPUS / NOM_TEST
    if not fichier.is_file():
        return
    fichier.unlink()
    print(f"\n  [INFO] {NOM_TEST} retiré ; reconstruction de l'index.")
    try:
        response = httpx.post(
            f"{api}/v1/rag/ingest",
            json={"vider": True},
            timeout=TIMEOUT_S,
        )
        response.raise_for_status()
    except httpx.HTTPError as error:
        print(f"  [ATTENTION] Réindexation par l'API impossible : {error}")
        commande = [sys.executable, "-m", "rag.ingest", "--vider"]
        resultat = subprocess.run(
            commande,
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            timeout=TIMEOUT_S,
            check=False,
        )
        if resultat.returncode != 0:
            print(resultat.stdout)
            print(resultat.stderr, file=sys.stderr)
            return
        print("  [INFO] Index local reconstruit ; redémarrez l'API.")
    else:
        print("  [INFO] Index reconstruit par l'API.")


def scenario(api: str, avec_llm: bool, dossier_tmp: Path) -> None:
    etape("0. Prérequis")
    if not verifier("ui/rag_app.py présent", APP.is_file()):
        return
    if not verifier("data/corpus présent", CORPUS.is_dir()):
        return
    try:
        response = httpx.get(f"{api}/v1/rag/stats", timeout=10)
        response.raise_for_status()
        stats = response.json()
    except (httpx.HTTPError, ValueError) as error:
        verifier("API locale joignable", False, str(error))
        return
    verifier(
        "API locale joignable",
        True,
        f"{stats.get('chunks')} chunks, modèle {stats.get('modele_llm')}",
    )

    etape("1. Chargement de l'interface")
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT_S)
    at.run()
    if not sans_exception(at, "chargement"):
        return
    verifier("API joignable affichée", contient(at.sidebar.success, "API joignable"))
    chunks_avant = chunks(at)
    verifier("nombre de chunks affiché", chunks_avant is not None, str(chunks_avant))
    verifier(
        "onglets Interroger et Corpus",
        len(at.tabs) == 2,
        ", ".join(tab.label for tab in at.tabs),
    )

    etape("2. Onglet Interroger")
    at.text_area[0].input("ok")
    bouton(at, "Interroger").click().run()
    if not sans_exception(at, "question trop courte"):
        return
    verifier(
        "question courte refusée",
        contient(at.error, "au moins 3 caractères"),
    )
    if avec_llm:
        at.text_area[0].input("Quelle commande télécharge le modèle de langage ?")
        debut = time.monotonic()
        bouton(at, "Interroger").click().run()
        duree = time.monotonic() - debut
        if sans_exception(at, "question au modèle"):
            verifier("réponse affichée", contient(at.markdown, "**Question :**"))
            labels = {metric.label for metric in at.main.metric}
            verifier(
                "quatre indicateurs affichés",
                {"Abstention", "Modèle appelé", "Citations rejetées", "Latence"}
                <= labels,
            )
            frame = tableau(at, "score")
            verifier(
                "passages affichés",
                frame is not None and len(frame) > 0,
                f"{duree:.1f} s",
            )
    else:
        print("  [INFO] Appel au LLM ignoré (--sans-llm).")

    etape("3. Onglet Corpus")
    liste = documents(at)
    verifier("documents du corpus affichés", bool(liste), f"{len(liste)} documents")

    fichier_txt = dossier_tmp / "notes.txt"
    fichier_txt.write_text("texte", encoding="utf-8")
    at.text_input(key="chemin_local").input(str(fichier_txt))
    at.button(key="ajouter").click().run()
    if not sans_exception(at, "refus du fichier texte"):
        return
    verifier("fichier non Markdown refusé", contient(at.error, "Markdown"))

    fichier_test = dossier_tmp / NOM_TEST
    fichier_test.write_text(CONTENU_TEST, encoding="utf-8")
    at.text_input(key="chemin_local").input(str(fichier_test))
    debut = time.monotonic()
    at.button(key="ajouter").click().run()
    duree = time.monotonic() - debut
    if not sans_exception(at, "ajout du document"):
        return
    verifier(
        "document ajouté et réindexé",
        contient(at.success, "réindexation terminée"),
        f"{duree:.1f} s",
    )
    verifier("document ajouté au corpus", (CORPUS / NOM_TEST).is_file())
    verifier("document listé dans l'interface", NOM_TEST in documents(at))
    api_a_reindexe = not contient(at.warning, "redémarrez-la")
    chunks_apres = chunks(at)
    if api_a_reindexe:
        verifier(
            "index mis à jour par l'API",
            isinstance(chunks_avant, int)
            and isinstance(chunks_apres, int)
            and chunks_apres > chunks_avant,
            f"{chunks_avant} -> {chunks_apres}",
        )

    at.text_input(key="chemin_local").input(str(fichier_test))
    at.button(key="ajouter").click().run()
    if not sans_exception(at, "refus du doublon"):
        return
    verifier("doublon refusé sans remplacement", contient(at.error, "existe déjà"))

    if avec_llm and api_a_reindexe:
        at.text_area[0].input(
            "Quel est le code temporaire de vérification de l'interface ?"
        )
        bouton(at, "Interroger").click().run()
        if sans_exception(at, "question sur le document ajouté"):
            frame = tableau(at, "score")
            sources = [] if frame is None else list(frame.get("source", []))
            verifier("document ajouté retrouvé", NOM_TEST in sources, str(sources))
    elif avec_llm:
        print("  [INFO] Question sur le document ignorée : l'API doit être redémarrée.")

    at.selectbox(key="a_retirer").select(NOM_TEST).run()
    at.checkbox(key="confirme").check().run()
    at.button(key="retirer").click().run()
    if not sans_exception(at, "retrait du document"):
        return
    verifier("document retiré du corpus", not (CORPUS / NOM_TEST).exists())
    verifier("document retiré de la liste", NOM_TEST not in documents(at))

    at.button(key="verifier_seuil").click().run()
    if sans_exception(at, "vérification du seuil"):
        verifier(
            "métriques du seuil affichées",
            contient(at.code, "score_top_min_in") or contient(at.warning, "RAG_SEUIL"),
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Teste l'interface Streamlit du RAG contre l'API locale."
    )
    parser.add_argument(
        "--api",
        default=os.getenv("API_URL", "http://127.0.0.1:8000"),
        help="URL de l'API locale",
    )
    parser.add_argument(
        "--sans-llm",
        action="store_true",
        help="ne pose pas de question au modèle",
    )
    args = parser.parse_args()
    api = args.api.rstrip("/")
    if not url_locale(api):
        print("Le test d'écriture du corpus est limité à une API locale.", file=sys.stderr)
        return 2

    print(
        f"Test de ui/rag_app.py contre {api} "
        f"({'sans' if args.sans_llm else 'avec'} LLM)"
    )
    with tempfile.TemporaryDirectory() as dossier:
        try:
            scenario(api, not args.sans_llm, Path(dossier))
        except KeyboardInterrupt:
            print("\n[INFO] Test interrompu.")
            RESULTATS.append(("test terminé sans interruption", False))
        except Exception as error:
            verifier(
                "exécution du scénario",
                False,
                f"{type(error).__name__} : {error}",
            )
        finally:
            reconstruire_index(api)

    reussis = sum(ok for _, ok in RESULTATS)
    print(f"\nRésultat : {reussis}/{len(RESULTATS)} vérifications réussies")
    echecs = [nom for nom, ok in RESULTATS if not ok]
    if echecs:
        print("À corriger : " + " ; ".join(echecs))
    return 0 if RESULTATS and not echecs else 1


if __name__ == "__main__":
    sys.exit(main())
