"""Interface locale pour interroger le RAG et gérer son corpus."""
from __future__ import annotations

import ipaddress
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus"
ENV_FILE = ROOT / ".env"
QUESTION_TIMEOUT_S = 300
INGEST_TIMEOUT_S = 900


def lire_stats(api: str) -> dict:
    response = httpx.get(f"{api}/v1/rag/stats", timeout=10)
    response.raise_for_status()
    return response.json()


def api_locale(api: str) -> bool:
    """N'autorise l'interface d'écriture du corpus qu'avec une API loopback."""
    try:
        host = urlsplit(api).hostname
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


def champs_de_la_route(api: str, chemin: str) -> set[str] | None:
    """Renvoie les champs JSON de la route POST, ou None si elle est indisponible."""
    try:
        response = httpx.get(f"{api}/openapi.json", timeout=10)
        response.raise_for_status()
        spec = response.json()
    except (httpx.HTTPError, ValueError):
        return None

    operation = spec.get("paths", {}).get(chemin, {}).get("post")
    if operation is None:
        return None
    schema = (
        operation.get("requestBody", {})
        .get("content", {})
        .get("application/json", {})
        .get("schema")
    )
    components = spec.get("components", {}).get("schemas", {})

    def proprietes(schema_part: dict) -> set[str]:
        if "$ref" in schema_part:
            name = schema_part["$ref"].split("/")[-1]
            return proprietes(components.get(name, {}))
        champs = set(schema_part.get("properties", {}))
        for branche in ("anyOf", "oneOf", "allOf"):
            for schema_imbrique in schema_part.get(branche, []):
                champs.update(proprietes(schema_imbrique))
        return champs

    return proprietes(schema) if schema else set()


def poser(api: str, corps: dict) -> dict:
    response = httpx.post(
        f"{api}/v1/rag/ask",
        json=corps,
        timeout=QUESTION_TIMEOUT_S,
    )
    response.raise_for_status()
    return response.json()


def environnement_python() -> dict[str, str]:
    return {**os.environ, "PYTHONIOENCODING": "utf-8"}


def tp_du_nom(nom: str) -> str:
    match = re.search(r"TP\d+", nom, flags=re.IGNORECASE)
    return match.group(0).upper() if match else "AUTRE"


def alertes_document(nom: str, texte: str) -> list[str]:
    alertes: list[str] = []
    if not re.search(r"(?m)^#{1,3} ", texte):
        alertes.append(
            "Aucun titre Markdown (#, ##, ###) : les citations seront moins précises."
        )
    if tp_du_nom(nom) == "AUTRE":
        alertes.append(
            "Le nom ne contient pas de numéro de TP : le filtre par TP ne le trouvera pas."
        )
    if "<!--" in texte:
        alertes.append(
            "Le document contient des commentaires HTML ; vérifiez qu'ils ne cachent "
            "pas d'instructions."
        )
    return alertes


def reindexer(api: str, vider: bool) -> tuple[bool, str, bool]:
    """Réindexe via l'API si possible, sinon dans un processus local."""
    repli = ""
    champs = champs_de_la_route(api, "/v1/rag/ingest")
    if champs is not None and (not vider or "vider" in champs):
        corps = {"vider": vider} if "vider" in champs else None
        try:
            options = {"json": corps} if corps is not None else {}
            response = httpx.post(
                f"{api}/v1/rag/ingest",
                timeout=INGEST_TIMEOUT_S,
                **options,
            )
            response.raise_for_status()
            bilan = json.dumps(response.json(), ensure_ascii=False, indent=2)
            return True, "Réindexation par l'API :\n" + bilan, False
        except httpx.HTTPError as error:
            repli = (
                f"La route POST /v1/rag/ingest a échoué ({error}) ; "
                "repli sur python -m rag.ingest.\n\n"
            )

    commande = [sys.executable, "-m", "rag.ingest"]
    if vider:
        commande.append("--vider")
    try:
        resultat = subprocess.run(
            commande,
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=environnement_python(),
            timeout=INGEST_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, repli + f"Échec du lancement de l'ingestion : {error}", True

    sortie = resultat.stdout.strip()
    if resultat.returncode != 0:
        sortie = f"{sortie}\n{resultat.stderr.strip()}".strip()
    return (
        resultat.returncode == 0,
        repli + "$ " + " ".join(commande) + "\n" + sortie,
        True,
    )


def verifier_seuil() -> tuple[float | None, float | None, str]:
    resultat = subprocess.run(
        [sys.executable, "-m", "rag.eval", "--recherche"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=environnement_python(),
        timeout=INGEST_TIMEOUT_S,
        check=False,
    )
    lignes = [
        ligne
        for ligne in resultat.stdout.splitlines()
        if ligne.startswith(
            ("rappel@k", "score_top_min_in", "score_top_max_out")
        )
    ]
    sortie = "\n".join(lignes)
    match = re.search(r"score_top_min_in\s+([\d.]+)", resultat.stdout)
    min_in = float(match.group(1)) if match else None
    seuil = None
    if ENV_FILE.is_file():
        contenu = ENV_FILE.read_text(encoding="utf-8-sig", errors="replace")
        seuil_match = re.search(r"(?m)^RAG_SEUIL=([\d.]+)", contenu)
        seuil = float(seuil_match.group(1)) if seuil_match else None
    if not sortie:
        sortie = (resultat.stdout + "\n" + resultat.stderr).strip()[-2000:]
    if resultat.returncode != 0 and not sortie:
        sortie = f"Évaluation échouée avec le code {resultat.returncode}."
    return min_in, seuil, sortie


def memoriser_compte_rendu(
    titre: str,
    succes: bool,
    rapport: str,
    redemarrer: bool,
    alertes: list[str] | None = None,
) -> None:
    st.session_state.compte_rendu = {
        "titre": titre,
        "succes": succes,
        "rapport": rapport,
        "redemarrer": redemarrer,
        "alertes": alertes or [],
    }


def ajouter_document(
    api: str,
    nom: str,
    contenu: bytes,
    remplacer: bool,
) -> None:
    nom = Path(nom).name
    if not nom or Path(nom).suffix.lower() != ".md":
        st.error("Le corpus accepte uniquement des fichiers Markdown (.md).")
        return
    try:
        texte = contenu.decode("utf-8-sig")
    except UnicodeDecodeError:
        st.error("Le fichier n'est pas en UTF-8 : réenregistrez-le puis recommencez.")
        return

    destination = CORPUS / nom
    existait = destination.exists()
    if existait and not remplacer:
        st.error(
            f"{nom} existe déjà dans data/corpus. Cochez « Remplacer » pour le mettre à jour."
        )
        return

    alertes = alertes_document(nom, texte)
    try:
        destination.write_bytes(contenu)
    except OSError as error:
        st.error(f"Impossible d'écrire {nom} dans le corpus : {error}")
        return

    with st.spinner("Réindexation du corpus (cela peut prendre plusieurs minutes)..."):
        succes, rapport, redemarrer = reindexer(api, vider=existait)
    action = "mis à jour" if existait else "ajouté"
    memoriser_compte_rendu(
        f"{nom} {action} dans data/corpus",
        succes,
        rapport,
        redemarrer,
        alertes,
    )
    st.rerun()


def afficher(question: str, resultat: dict) -> None:
    answer = resultat.get("answer", {})
    abstention = answer.get("hors_corpus", False)
    st.markdown(f"**Question :** {question}")
    if abstention:
        st.warning(answer.get("reponse", ""), icon="🚫")
    else:
        st.success(answer.get("reponse", ""), icon="✅")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Abstention", "oui" if abstention else "non")
    c2.metric(
        "Modèle appelé",
        "oui" if resultat.get("llm_appele") else "non (seuil)",
    )
    c3.metric("Citations rejetées", resultat.get("citations_rejetees", 0))
    latence = resultat.get("latence_s")
    c4.metric(
        "Latence",
        f"{latence:.1f} s" if isinstance(latence, (int, float)) else "n.d.",
    )
    st.caption(
        f"Confiance déclarée par le modèle : {answer.get('confiance', 'n.d.')} "
        "(ce n'est pas une mesure de confiance calibrée)"
    )

    citations = answer.get("citations", [])
    st.subheader(f"Citations vérifiées par le code ({len(citations)})")
    if not citations:
        st.write("Aucune citation.")
    for citation in citations:
        st.markdown(
            f"**{citation.get('source', '?')}**, "
            f"section « {citation.get('section', '?')} »"
        )
        st.code(citation.get("extrait", ""), language=None)

    sources = resultat.get("sources", [])
    st.subheader(f"Passages retrouvés ({len(sources)})")
    if sources:
        st.dataframe(
            sources,
            hide_index=True,
            column_config={
                "score": st.column_config.ProgressColumn(
                    "score",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.2f",
                ),
            },
        )
        st.caption("Le modèle ne reçoit que ces passages ; comparez les scores entre eux.")
    st.caption("Réponse JSON complète de l'API :")
    st.json(resultat, expanded=False)


st.set_page_config(page_title="RAG du cours", page_icon="📚", layout="wide")
st.title("Assistant du cours (RAG local)")

if "historique" not in st.session_state:
    st.session_state.historique = []

with st.sidebar:
    st.header("Connexion locale")
    api = st.text_input(
        "Adresse de l'API",
        os.getenv("API_URL", "http://127.0.0.1:8000"),
    ).rstrip("/")
    local_api = api_locale(api)
    if not local_api:
        st.error("Pour protéger les données du corpus, l'API doit être sur localhost.")
    try:
        stats = lire_stats(api) if local_api else {}
        if stats:
            st.success("API joignable")
            st.metric("Chunks dans l'index", stats.get("chunks", "?"))
            st.write(f"Modèle : `{stats.get('modele_llm', '?')}`")
            st.write(f"Local : `{stats.get('local', '?')}`")
            if stats.get("chunks") == 0:
                st.error("Index vide : lancez python -m rag.ingest.")
    except (httpx.HTTPError, ValueError) as error:
        st.error(f"API ou index indisponible : {error}")

    champs = (
        champs_de_la_route(api, "/v1/rag/ask") or {"question"}
        if local_api
        else {"question"}
    )
    options: dict[str, str | int] = {}
    if "tp" in champs:
        tp = st.text_input("Limiter à un TP (ex. TP7), vide = tous", "")
        if tp.strip():
            options["tp"] = tp.strip()
    if "k" in champs:
        options["k"] = st.slider("Nombre de passages (k)", 1, 8, 4)
    if st.session_state.historique and st.button("Effacer l'historique"):
        st.session_state.historique = []

onglet_questions, onglet_corpus = st.tabs(["Interroger", "Corpus"])

with onglet_questions:
    with st.form("question"):
        question = st.text_area(
            "Votre question",
            placeholder="Quelle commande télécharge le modèle de langage ?",
        )
        envoyer = st.form_submit_button("Interroger", disabled=not local_api)

    if envoyer:
        if len(question.strip()) < 3:
            st.error("La question doit contenir au moins 3 caractères.")
        else:
            with st.spinner(
                "Recherche des passages puis réponse du modèle (20 à 60 s)..."
            ):
                try:
                    resultat = poser(
                        api,
                        {"question": question.strip(), **options},
                    )
                    st.session_state.historique.insert(
                        0,
                        (question.strip(), resultat),
                    )
                except httpx.ConnectError:
                    st.error("API injoignable : lancez uvicorn api.main:app.")
                except httpx.ReadTimeout:
                    st.error("Délai dépassé : Ollama est peut-être occupé ou arrêté.")
                except httpx.HTTPStatusError as error:
                    st.error(
                        f"L'API a répondu {error.response.status_code} : "
                        f"{error.response.text[:300]}"
                    )
                except ValueError as error:
                    st.error(f"Réponse JSON invalide de l'API : {error}")

    if st.session_state.historique:
        derniere_question, derniere_reponse = st.session_state.historique[0]
        afficher(derniere_question, derniere_reponse)
        if len(st.session_state.historique) > 1:
            st.divider()
            st.subheader("Questions précédentes")
            for question_precedente, reponse_precedente in st.session_state.historique[1:]:
                etat = (
                    "abstention"
                    if reponse_precedente.get("answer", {}).get("hors_corpus")
                    else "réponse"
                )
                with st.expander(f"{question_precedente} ({etat})"):
                    afficher(question_precedente, reponse_precedente)

with onglet_corpus:
    compte_rendu = st.session_state.pop("compte_rendu", None)
    if compte_rendu:
        for alerte in compte_rendu["alertes"]:
            st.warning(alerte)
        if compte_rendu["succes"]:
            st.success(compte_rendu["titre"] + " : réindexation terminée.")
        else:
            st.error(compte_rendu["titre"] + " : réindexation échouée.")
        st.code(compte_rendu["rapport"], language=None)
        if compte_rendu["redemarrer"]:
            st.warning(
                "L'index a été reconstruit hors de l'API : redémarrez-la pour "
                "qu'elle prenne en compte les changements."
            )
        st.info("Revérifiez le seuil après toute modification du corpus.")

    if not CORPUS.is_dir():
        st.error(f"Dossier introuvable : {CORPUS}")
        st.stop()

    fichiers = sorted(CORPUS.glob("*.md"))
    st.subheader(f"Documents du corpus ({len(fichiers)})")
    st.dataframe(
        [
            {
                "fichier": fichier.name,
                "tp": tp_du_nom(fichier.name),
                "taille (ko)": round(fichier.stat().st_size / 1024, 1),
            }
            for fichier in fichiers
        ],
        hide_index=True,
    )

    st.subheader("Ajouter ou mettre à jour une ressource")
    st.caption(
        "N'ajoutez que des sources fiables : le modèle lira les documents. "
        "Utilisez un fichier Markdown UTF-8 avec des titres."
    )
    televerse = st.file_uploader(
        "Choisir un document (.md)",
        type=["md"],
        disabled=not local_api,
    )
    chemin_local = st.text_input(
        "ou chemin d'un fichier .md sur ce poste",
        placeholder=r"C:\Users\utilisateur\Downloads\TP5_enonce.md",
        key="chemin_local",
        disabled=not local_api,
    )
    remplacer = st.checkbox(
        "Remplacer le document s'il existe déjà (reconstruire tout l'index)",
        key="remplacer",
        disabled=not local_api,
    )
    if st.button(
        "Ajouter et réindexer",
        type="primary",
        key="ajouter",
        disabled=not local_api,
    ):
        if televerse is not None:
            ajouter_document(
                api,
                televerse.name,
                televerse.getvalue(),
                remplacer,
            )
        elif chemin_local.strip():
            chemin = Path(chemin_local.strip().strip('"'))
            if chemin.is_file():
                try:
                    contenu = chemin.read_bytes()
                except OSError as error:
                    st.error(f"Impossible de lire {chemin} : {error}")
                else:
                    ajouter_document(api, chemin.name, contenu, remplacer)
            else:
                st.error(f"Fichier introuvable : {chemin}")
        else:
            st.error("Choisissez un fichier ou indiquez son chemin.")

    st.subheader("Retirer une ressource")
    if fichiers:
        a_retirer = st.selectbox(
            "Document à retirer",
            [fichier.name for fichier in fichiers],
            key="a_retirer",
            disabled=not local_api,
        )
        confirme = st.checkbox(
            f"Je confirme le retrait de {a_retirer} (reconstruire tout l'index)",
            key="confirme",
            disabled=not local_api,
        )
        if st.button(
            "Retirer et réindexer",
            disabled=not local_api or not confirme,
            key="retirer",
        ):
            fichier = CORPUS / a_retirer
            try:
                fichier.unlink()
            except OSError as error:
                st.error(f"Impossible de retirer {a_retirer} : {error}")
            else:
                with st.spinner("Reconstruction de l'index..."):
                    succes, rapport, redemarrer = reindexer(api, vider=True)
                memoriser_compte_rendu(
                    f"{a_retirer} retiré de data/corpus",
                    succes,
                    rapport,
                    redemarrer,
                )
                st.rerun()
    else:
        st.write("Le corpus est vide.")

    st.subheader("Revérifier le seuil")
    st.caption(
        "Lance python -m rag.eval --recherche et compare RAG_SEUIL "
        "à score_top_min_in."
    )
    if st.button(
        "Revérifier le seuil",
        key="verifier_seuil",
        disabled=not local_api,
    ):
        with st.spinner("Évaluation des questions..."):
            min_in, seuil, metriques = verifier_seuil()
        st.code(metriques, language=None)
        if min_in is None or seuil is None:
            st.warning("Impossible de lire score_top_min_in ou RAG_SEUIL.")
        elif seuil < min_in:
            st.success(
                f"RAG_SEUIL ({seuil:.2f}) est sous score_top_min_in "
                f"({min_in:.2f})."
            )
        else:
            st.warning(
                f"RAG_SEUIL ({seuil:.2f}) n'est pas sous score_top_min_in "
                f"({min_in:.2f}). Baissez le seuil et redémarrez l'API."
            )
