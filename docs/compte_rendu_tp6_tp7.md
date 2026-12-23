# Compte rendu des TP6 et TP7

## Conteneurisation de l'API et assistant RAG local

**Binôme :** Yazid HABBACHI et Mustapha LEKRARI

**Date :** 23 décembre 2026

**Environnement vérifié :** Windows, Python 3.11.9, FastAPI, Streamlit,
Docker Compose et Ollama

## Résumé

Ce compte rendu décrit les compléments réalisés pour les TP6 et TP7 du projet
Sentiment. Le TP6 ajoute les fichiers de conteneurisation de l'API et de
l'interface Streamlit, un profil MLflow facultatif et un test de réception.
Le TP7 ajoute une interface locale pour interroger le corpus avec le RAG et
pour gérer ses documents, ainsi qu'un test d'intégration et un script
PowerShell d'administration.

La suite de tests du dépôt a réussi avec 140 tests. Les prérequis locaux du
TP7 ont réussi en 7/7. La configuration Compose et les contrôles Ruff sont
valides. La construction et le lancement effectifs des conteneurs n'ont pas
pu être vérifiés : le moteur Docker Desktop n'était pas actif.

## 1. Contexte et objectifs

Le TP6 vise à rendre l'API de sentiment exécutable dans un conteneur et à
orchestrer l'API, l'interface et le suivi MLflow avec Docker Compose. Le modèle
reste un artefact local monté en lecture seule : il n'est pas intégré à
l'image ni versionné dans Git.

Le TP7 complète le RAG local. L'utilisateur interroge les documents Markdown
indexés dans ChromaDB, consulte les citations vérifiées, et peut ajouter,
remplacer ou retirer une ressource du corpus. L'interface reste liée à une
API locale afin de ne pas transmettre les questions ou les documents à un
service distant.

## 2. TP6 : images et configuration Docker

Deux images sont définies. L'image API utilise une construction en deux
étapes, Python 3.12 slim et un utilisateur non privilégié (UID 10001). Ses
dépendances sont séparées dans `requirements-api.txt`, ce qui évite d'installer
les outils de développement, DVC et MLflow dans le service de prédiction.
L'image Streamlit possède son propre fichier de dépendances.

Le modèle est monté depuis `models/` sous `/models` en lecture seule. Le code
du projet configure son chemin au moyen de `SENTIMENT_MODELE`. Cette variable
est celle réellement utilisée par `sentiment_app.predict` ; la configuration
Docker respecte donc le contrat existant du dépôt.

| Service | Port hôte | Fonction |
|---|---:|---|
| `api` | 8000 | API FastAPI de sentiment |
| `ui` | 8501 | Interface Streamlit du TP6 |
| `mlflow` | 5000 | Suivi facultatif, activé par le profil `tracking` |

Compose place l'API et l'interface sur un réseau privé. L'interface appelle
`http://api:8000` dans ce réseau, tandis que les clients sur le poste utilisent
`http://127.0.0.1:8000`. Un contrôle de santé vérifie l'API avant le démarrage
de l'interface. Le service MLflow utilise un volume nommé pour conserver ses
données après l'arrêt des conteneurs.

Les paramètres des ports, du niveau de journalisation et du RAG sont documentés
dans `.env.example`. Le fichier local `.env`, les modèles et les données ne
sont pas copiés dans les images.

## 3. TP7 : interface et gestion du corpus

L'interface `ui/rag_app.py` comporte deux onglets :

- **Interroger** : envoie une question à `/v1/rag/ask`, affiche la réponse ou
  l'abstention, les citations contrôlées par le code, les passages retrouvés
  et les indicateurs de latence et d'appel au modèle.
- **Corpus** : liste les documents, accepte uniquement les fichiers Markdown
  UTF-8, signale les doublons, permet l'ajout, le remplacement et le retrait,
  puis demande la reconstruction de l'index. Elle permet aussi de vérifier
  que `RAG_SEUIL` reste sous `score_top_min_in`.

Les actions de l'interface sont désactivées si l'adresse de l'API n'est pas
locale. L'interface doit aussi être lancée sur `127.0.0.1`, car les opérations
sur le corpus écrivent sur le disque du poste.

La route `POST /v1/rag/ingest` accepte maintenant le champ `vider`. Sa valeur
`true` supprime les anciens chunks avant la réindexation ; cela empêche qu'un
document retiré reste accessible dans l'index. L'interface utilise cette
route lorsqu'elle est disponible, et garde un repli vers `python -m rag.ingest`
pour les anciennes API. Le script `ajouter_document.ps1` offre les mêmes
opérations en PowerShell et restaure le document et l'index en cas d'échec
d'ingestion.

## 4. Tests de réception

Le script `scripts/smoke_test.py` définit neuf vérifications après le lancement
de Compose : disponibilité de l'API, contrat de santé, modèle monté,
prédiction, format de réponse, refus des entrées invalides, santé de Streamlit
et disponibilité de sa page.

Le script `scripts/tester_rag_app.py` pilote l'interface avec AppTest. Il
prévoit notamment le refus des questions trop courtes et des fichiers non
Markdown, l'ajout d'un document temporaire, le refus d'un doublon, son retrait
et le contrôle du seuil. Il propose `--sans-llm` pour omettre les questions au
modèle. Ce scénario modifie temporairement le corpus et l'index ; il n'a donc
pas été exécuté pendant cette vérification afin de préserver les données
locales.

## 5. Résultats de validation

| Vérification | Résultat |
|---|---|
| Suite complète `pytest -q` | 140 tests réussis |
| Tests ciblés API RAG et interface | 12 tests réussis après le dernier ajustement |
| `verif_tp7.py` | 7/7, aucune attention ni échec |
| Ollama | Service local joignable, modèle `qwen2.5:3b` présent |
| Génération JSON locale | Réussie en 13,9 secondes lors du contrôle des prérequis |
| Modèle d'embedding | Dimension 384, chargé en 4,7 secondes |
| Ruff | Aucune remarque |
| `docker compose config` | Configuration par défaut et profil MLflow valides |
| Analyse syntaxique PowerShell | Script `ajouter_document.ps1` valide |
| Build et démarrage Docker | Non exécutés : moteur Docker Desktop indisponible |
| Mypy | Non concluant : commande interrompue après plusieurs minutes sans sortie |

Les tests automatisés valident les contrats de l'API et le rendu de
l'interface avec des réponses simulées. La réussite du contrôle Ollama confirme
la disponibilité du modèle local et une génération JSON de prérequis ; elle ne
remplace pas un test complet de questions RAG dans l'interface.

## 6. Réponses aux questions du TP

### Quelle est la différence entre une image et un conteneur ?

L'image est le modèle immuable construit à partir de couches. Le conteneur est
une instance en cours d'exécution de cette image. Plusieurs conteneurs peuvent
être créés à partir d'une même image.

### Pourquoi l'API écoute-t-elle sur `0.0.0.0` dans Docker ?

`127.0.0.1` désignerait uniquement l'intérieur du conteneur. L'écoute sur
`0.0.0.0` permet aux connexions publiées par Docker d'atteindre le serveur.

### Pourquoi Compose utilise-t-il `http://api:8000` pour l'interface ?

Chaque conteneur possède son propre `localhost`. Compose fournit le nom de
service `api` comme adresse sur le réseau partagé. Depuis le navigateur du
poste, le port publié reste accessible sur `localhost:8000`.

### Pourquoi reconstruire l'index après le retrait d'un document ?

L'ingestion remplace les passages des fichiers présents mais ne peut pas
deviner qu'un fichier supprimé doit disparaître de ChromaDB. Le mode `vider`
supprime les anciens chunks avant de réingérer le corpus courant.

### Le seuil RAG suffit-il à reconnaître une question hors sujet ?

Non. Le seuil filtre les requêtes très éloignées, mais les scores des
questions du corpus et celles hors corpus peuvent se chevaucher. La consigne
d'abstention et la validation des citations complètent ce filtre.

## 7. Limites et améliorations

Le build Docker et le scénario de réception Compose restent à exécuter avec
Docker Desktop démarré. L'analyse Mypy n'a pas donné de résultat exploitable
dans cette session. Le test d'intégration RAG complet et les réponses générées
par le modèle n'ont pas été évalués de bout en bout ici.

Le RAG dépend du modèle Ollama et du modèle d'embedding installés localement.
Les temps de génération varient selon le matériel. L'interface de gestion du
corpus est destinée à un usage local ; elle ne remplace ni l'authentification,
ni une validation éditoriale des documents, ni une surveillance de production.

## 8. Reproduction

À la racine du dépôt, après avoir généré `models/sentiment.joblib` si
nécessaire et démarré Docker Desktop :

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
docker compose up -d --build --wait
python scripts\smoke_test.py
docker compose --profile tracking up -d mlflow
docker compose down
```

Pour le RAG, avec Ollama lancé, les dépendances TP7 installées et l'index
disponible, démarrer l'API puis l'interface dans deux terminaux :

```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8000
python -m streamlit run ui\rag_app.py --server.address 127.0.0.1 --server.port 8502
python scripts\tester_rag_app.py --sans-llm
```

Les commandes de vérification générales sont `python -m pytest -q` et
`ruff check .`.
