# Interface React

Interface React/Vite de l'application d'analyse de sentiment et d'interrogation
du cours. L'accueil affiche l'état de l'API de sentiment, de l'API RAG et
d'Ollama et de MLflow, puis donne accès aux deux interfaces. L'API FastAPI est
définie par `VITE_API_URL` (par défaut `http://127.0.0.1:8000`), Ollama par
`VITE_OLLAMA_URL` (par défaut `http://127.0.0.1:11434`) et MLflow par
`VITE_MLFLOW_URL` (par défaut `http://127.0.0.1:5000`).

```powershell
npm install
npm run dev
```

Le backend et les prérequis RAG se lancent depuis la racine du dépôt. Voir
`../README.md` pour démarrer l'application et `../docs/TP7_MARCHE_A_SUIVRE.md`
pour configurer le RAG local.
