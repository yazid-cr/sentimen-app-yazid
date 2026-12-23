# sentiment-app : dépôt du binôme

Application fil rouge du cours *Développement et déploiement d'applications intelligentes*.
Ce dépôt grandit chaque semaine ; la semaine 1 met en place le cadrage et l'environnement.

## Installation (3 commandes)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell : .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Vérifier son installation

```bash
python scripts/check_setup.py    # diagnostic lisible : versions, dossiers, Git
pytest -q                        # mêmes vérifications sous forme de tests
```

La démarche complète de test, étape par étape, est dans `TESTS.md`.

## Structure

```text
sentiment-app/
├── README.md
├── TP1-ENONCE.md    # énoncé du TP de la semaine 1
├── TESTS.md         # démarche à suivre pour le test
├── requirements.txt
├── .gitignore
├── data/            # jeux de données (versionnés par DVC à partir de la semaine 7)
├── models/          # modèle entraîné (jamais dans Git), métriques versionnées
├── src/             # génération des données, entraînement, évaluation et prédiction
├── api/             # API FastAPI (TP3 et TP4)
├── app/             # interface React/Vite (TP5 et TP7)
├── rag/, llm/       # recherche documentaire locale et client LLM (TP7)
├── tests/           # pytest (environnement, modèle et interface)
├── scripts/         # utilitaires (check_setup, nouveau cas de cadrage)
└── docs/            # cadrage du TP1 et comptes rendus des TP2 à TP5
```

## TP2 et TP3 : modèle et API

Depuis la racine du dépôt, avec l'environnement virtuel activé :

```powershell
python src\make_demo.py
python src\train.py
python src\evaluate.py
```

Le jeu de démonstration et le modèle sont régénérables et restent hors de Git.
Seul `models/metrics.json`, la mesure de validation, est versionné. Pour
entraîner sur le jeu Allociné (téléchargé depuis Hugging Face) :

```powershell
python src\train.py --allocine
```

L'API se lance avec `uvicorn api.main:app --reload`; elle expose `/health`,
`/predict` et la documentation `/docs`.

## TP4 et TP5 : qualité et interface

Installez les outils de développement puis contrôlez le contrat, la couverture,
le typage et le style :

```powershell
pip install -r requirements-dev.txt
python -m pytest -q --cov=api --cov-report=term-missing --cov-fail-under=95
ruff check .
mypy api
pre-commit install
```

Le seuil d'abstention de 60 % renvoie `INDETERMINE` quand le modèle hésite.
Le jeu d'or distinct des données d'entraînement est dans `data/jeu_or.csv`;
les scripts `src/courbe_seuil.py` et `src/bilan_jeu_or.py` mesurent le compromis
et les erreurs connues.

Pour démarrer l'application, ouvrez deux terminaux :

```powershell
uvicorn api.main:app --reload
cd app
npm install
npm run dev
```

L'interface React/Vite appelle l'API sur `http://127.0.0.1:8000`. Sa page
d'accueil présente l'état de l'API de sentiment, de l'API RAG, d'Ollama et de
MLflow, puis donne accès à l'analyse d'un avis, au traitement CSV et à
l'assistant RAG du cours. Les résultats CSV sont téléchargeables. Les adresses
peuvent être définies par `VITE_API_URL`, `VITE_OLLAMA_URL` et
`VITE_MLFLOW_URL`.

## TP7 : interroger le cours avec un RAG local

Le RAG retrouve des passages dans `data/corpus/`, puis demande une réponse
citée à un modèle local Ollama. Préparez d'abord Ollama et le modèle d'embedding
(voir `docs/RAPPORT_TP7.md` et l'archive de consignes), puis depuis la racine :

```powershell
ollama pull qwen2.5:3b
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-rag.txt
python -c "from sentence_transformers import SentenceTransformer as S; S('ibm-granite/granite-embedding-107m-multilingual')"
Copy-Item .env.rag.example .env
python -m rag.ingest
```

Le fichier `.env` est local et ignoré par Git. Si vous avez déjà un autre modèle
Ollama (par exemple `llama3:latest`), mettez son nom exact dans `LLM_MODEL`;
sinon, téléchargez le modèle indiqué dans `.env.rag.example`. Ensuite démarrez
FastAPI et React comme ci-dessus. L’onglet
« Interroger le cours » appelle `POST /v1/rag/ask`; l’API conserve aussi
`/health` et `/predict`. Le seuil `RAG_SEUIL` et les paramètres Ollama se
configurent dans `.env`. L’index ChromaDB `data/chroma/` est régénérable et
ignoré par Git. Les bibliothèques RAG restent optionnelles pour les fonctions
de sentiment; le RAG se charge à la première requête.

Les étapes complètes sont dans [docs/TP7_PREREQUIS.md](docs/TP7_PREREQUIS.md)
et [docs/TP7_MARCHE_A_SUIVRE.md](docs/TP7_MARCHE_A_SUIVRE.md); le
[rapport](docs/RAPPORT_TP7.md) sert à consigner vos mesures.

Évaluation de la recherche (sans appel au LLM) :

```powershell
python -m rag.eval --recherche
```

### Interface RAG et gestion du corpus

Après avoir installé les dépendances de `requirements-rag.txt`, téléchargé le
modèle d'embedding et démarré Ollama, lancez l'API puis l'interface RAG dans
deux terminaux distincts :

```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8000
python -m streamlit run ui\rag_app.py --server.address 127.0.0.1 --server.port 8502
```

L'interface est disponible sur <http://127.0.0.1:8502>. Elle permet de poser
des questions au RAG, de consulter les citations vérifiées et de gérer les
documents Markdown de `data/corpus/`. Gardez-la liée à `127.0.0.1` : la gestion
du corpus écrit sur le disque local. Après une modification, l'index est
reconstruit par l'API et les autres documents sont conservés.

Le scénario d'intégration de l'interface se lance depuis la racine avec
`python scripts\tester_rag_app.py --sans-llm`. Il ajoute et retire un document
temporaire dans le corpus ; lancez-le seulement lorsque l'API et le modèle
d'embedding sont disponibles.

### Docker Compose (TP6)

Le modèle d'analyse n'est pas inclus dans les images. S'il manque, générez-le
avec `python src\train.py`. Préparez ensuite la configuration locale et lancez
les services :

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
docker compose up -d --build --wait
docker compose ps
python scripts\smoke_test.py
```

L'interface Streamlit du TP6 est sur <http://localhost:8501> et l'API sur
<http://localhost:8000/docs>. L'API monte `models/sentiment.joblib` en lecture
seule sous `/models`; elle utilise `SENTIMENT_MODELE` pour son chemin dans le
conteneur. Pour ajouter MLflow (facultatif), lancez
`docker compose --profile tracking up -d mlflow`; son interface est sur
<http://localhost:5000>. Arrêt : `docker compose down` (ajoutez `-v` seulement
pour supprimer aussi les données du volume MLflow).

## Membres du binôme

| Rôle | Nom | Identifiant GitHub | Courriel | Contribution |
| --- | --- | --- | --- | --- |
| Membre A | Mustapha LEKRARI | @mustafalekrari | mustafalekrari@gmail.com | Initialisation du dépôt, structure et fiches de cadrage |
| Membre B | Yazid HABBACHI | @yazid-cr | yazid.habbachi@gmail.com | TP1 : cadrage et installation ; TP2 et TP3 : modèle, tests et interface |
