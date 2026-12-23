import { useEffect, useRef, useState } from 'react'
import Papa from 'papaparse'
import './App.css'

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'
const OLLAMA_URL = import.meta.env.VITE_OLLAMA_URL || 'http://127.0.0.1:11434'
const MLFLOW_URL = import.meta.env.VITE_MLFLOW_URL || 'http://127.0.0.1:5000'

const verdicts = {
  POSITIVE: 'Avis positif',
  NEGATIVE: 'Avis négatif',
  INDETERMINE: 'À vérifier par un humain',
}

function App() {
  const [text, setText] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [tab, setTab] = useState('home')
  const [services, setServices] = useState({
    sentiment: { status: 'checking', label: 'Vérification...', detail: 'Connexion en cours' },
    rag: { status: 'checking', label: 'Vérification...', detail: 'Connexion en cours' },
    ollama: { status: 'checking', label: 'Vérification...', detail: 'Connexion en cours' },
    mlflow: { status: 'checking', label: 'Vérification...', detail: 'Connexion en cours' },
  })
  const [refreshCount, setRefreshCount] = useState(0)
  const [checkingServices, setCheckingServices] = useState(true)
  const [lastChecked, setLastChecked] = useState('')
  const [rows, setRows] = useState([])
  const [fileName, setFileName] = useState('')
  const [ragQuestion, setRagQuestion] = useState('')
  const [ragTp, setRagTp] = useState('')
  const [ragK, setRagK] = useState(4)
  const [ragHistory, setRagHistory] = useState([])
  const fileInput = useRef(null)

  useEffect(() => {
    const controllers = []
    let active = true

    async function checkService(name, url, describe, readPayload = (response) => response.json()) {
      const controller = new AbortController()
      controllers.push(controller)
      const timeout = setTimeout(() => controller.abort(), 20000)

      try {
        const response = await fetch(url, { signal: controller.signal })
        const payload = await readPayload(response)
        if (!response.ok) {
          throw new Error(
            (typeof payload === 'object' && payload?.detail) || `HTTP ${response.status}`,
          )
        }
        if (active) {
          setServices((current) => ({ ...current, [name]: describe(payload) }))
        }
      } catch (requestError) {
        if (active) {
          setServices((current) => ({
            ...current,
            [name]: {
              status: 'unavailable',
              label: requestError.name === 'AbortError' ? 'Délai dépassé' : 'Indisponible',
              detail: name === 'mlflow'
                ? 'Vérifiez que MLflow est lancé et accessible.'
                : 'Vérifiez que le service est démarré.',
            },
          }))
        }
      } finally {
        clearTimeout(timeout)
      }
    }

    Promise.all([
      checkService('sentiment', `${API_URL}/health`, (health) => ({
        status: 'ready',
        label: 'Modèle chargé',
        detail: `Modèle ${health.model}`,
      })),
      checkService('rag', `${API_URL}/v1/rag/stats`, (stats) => ({
        status: stats.chunks > 0 ? 'ready' : 'warning',
        label: stats.chunks > 0 ? `${stats.chunks} chunks indexés` : 'Index vide',
        detail: `Modèle : ${stats.modele_llm} · local : ${stats.local ? 'oui' : 'non'}`,
      })),
      checkService('ollama', `${OLLAMA_URL}/api/tags`, (ollama) => {
        const modelCount = Array.isArray(ollama.models) ? ollama.models.length : 0
        const modelNames = Array.isArray(ollama.models)
          ? ollama.models.map((model) => model.name).filter(Boolean)
          : []
        return {
          status: modelCount > 0 ? 'ready' : 'warning',
          label: modelCount > 0 ? `${modelCount} modèle(s) installé(s)` : 'Aucun modèle installé',
          detail: modelNames.length > 0 ? `Modèles : ${modelNames.join(', ')}` : 'Téléchargez un modèle Ollama.',
        }
      }),
      checkService('mlflow', `${API_URL}/health/mlflow`, () => ({
        status: 'ready',
        label: 'En marche',
        detail: 'Serveur de suivi MLflow disponible.',
      })),
    ]).finally(() => {
      if (active) {
        setCheckingServices(false)
        setLastChecked(new Date().toLocaleTimeString('fr-FR', {
          hour: '2-digit',
          minute: '2-digit',
        }))
      }
    })

    return () => {
      active = false
      controllers.forEach((controller) => controller.abort())
    }
  }, [refreshCount])

  function refreshServices() {
    setCheckingServices(true)
    setServices((current) => ({
      ...current,
      sentiment: { status: 'checking', label: 'Vérification...', detail: 'Connexion en cours' },
      rag: { status: 'checking', label: 'Vérification...', detail: 'Connexion en cours' },
      ollama: { status: 'checking', label: 'Vérification...', detail: 'Connexion en cours' },
      mlflow: { status: 'checking', label: 'Vérification...', detail: 'Connexion en cours' },
    }))
    setRefreshCount((current) => current + 1)
  }

  async function analyze() {
    if (!text.trim()) {
      setError('Saisissez un avis avant l’analyse.')
      setResult(null)
      return
    }

    setLoading(true)
    setError('')
    setResult(null)
    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
      })
      const payload = await response.json()
      if (!response.ok) throw new Error(payload.detail || 'Erreur de l’API')
      setResult(payload)
    } catch (requestError) {
      setError(requestError.message === 'Failed to fetch'
        ? 'API injoignable. Lancez d’abord le serveur FastAPI.'
        : requestError.message)
    } finally {
      setLoading(false)
    }
  }

  async function askCourse() {
    const question = ragQuestion.trim()
    const selectedTp = ragTp.trim().toUpperCase()
    if (question.length < 3) {
      setError('La question doit contenir au moins 3 caractères.')
      return
    }
    if (selectedTp && !/^TP\d+$/.test(selectedTp)) {
      setError('Le filtre TP doit être au format TP7, ou rester vide pour tous les cours.')
      return
    }

    setLoading(true)
    setError('')
    try {
      const response = await fetch(`${API_URL}/v1/rag/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question,
          k: ragK,
          tp: selectedTp || null,
        }),
      })
      const payload = await response.json()
      if (!response.ok) throw new Error(payload.detail || 'Erreur du service RAG')
      const createdAt = new Date()
      setRagHistory((current) => [{
        id: createdAt.getTime(),
        question,
        response: payload,
        time: createdAt.toLocaleTimeString('fr-FR', {
          hour: '2-digit',
          minute: '2-digit',
        }),
      }, ...current])
    } catch (requestError) {
      setError(requestError.message === 'Failed to fetch'
        ? 'API injoignable. Lancez d’abord le serveur FastAPI.'
        : requestError.message)
    } finally {
      setLoading(false)
    }
  }

  function clearRagHistory() {
    setRagHistory([])
    setError('')
  }

  function loadCsv(file) {
    if (!file) return
    setFileName(file.name)
    setRows([])
    setError('')

    Papa.parse(file, {
      header: true,
      skipEmptyLines: true,
      complete: async ({ data, meta }) => {
        if (!meta.fields?.includes('text')) {
          setError('Le fichier doit contenir une colonne nommée « text ».')
          return
        }

        setLoading(true)
        try {
          const analyzed = await Promise.all(data.map(async (row) => {
            try {
              const response = await fetch(`${API_URL}/predict`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: String(row.text || '') }),
              })
              const payload = await response.json()
              return response.ok
                ? { ...row, verdict: verdicts[payload.label], confiance: payload.score }
                : { ...row, verdict: 'Erreur API', confiance: '' }
            } catch {
              return { ...row, verdict: 'API injoignable', confiance: '' }
            }
          }))
          setRows(analyzed)
        } finally {
          setLoading(false)
        }
      },
      error: () => setError('Impossible de lire le fichier CSV.'),
    })
  }

  function downloadCsv() {
    const csv = Papa.unparse(rows)
    const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8;' }))
    const link = document.createElement('a')
    link.href = url
    link.download = 'resultats-sentiment.csv'
    link.click()
    URL.revokeObjectURL(url)
  }

  const summary = rows.reduce((counts, row) => {
    counts[row.verdict] = (counts[row.verdict] || 0) + 1
    return counts
  }, {})

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-mark">S</span>
          <div>
            <strong>Sentiment App</strong>
            <span>Analyse des avis clients</span>
          </div>
        </div>
        <p className="sidebar-label">Navigation</p>
        <nav className="sidebar-nav" aria-label="Navigation principale">
          <button className={tab === 'home' ? 'active' : ''} onClick={() => setTab('home')}>
            <span>01</span> Accueil
          </button>
          <button className={tab === 'single' ? 'active' : ''} onClick={() => setTab('single')}>
            <span>02</span> Sentiment
          </button>
          <button className={tab === 'course' ? 'active' : ''} onClick={() => setTab('course')}>
            <span>03</span> Assistant RAG
          </button>
        </nav>
        {tab === 'course' && (
          <section className="assistant-options" aria-label="Options de l’assistant">
            <h2>Options de l’assistant</h2>
            <label htmlFor="rag-tp">Limiter à un TP (ex. TP7), vide = tous</label>
            <input
              id="rag-tp"
              type="text"
              value={ragTp}
              onChange={(event) => setRagTp(event.target.value)}
              placeholder="TP7"
              autoComplete="off"
            />
            <label htmlFor="rag-k">Nombre de passages (k)</label>
            <div className="rag-k-control">
              <output htmlFor="rag-k">{ragK}</output>
              <input
                id="rag-k"
                type="range"
                min="1"
                max="8"
                step="1"
                value={ragK}
                onChange={(event) => setRagK(Number(event.target.value))}
              />
              <div><span>1</span><span>8</span></div>
            </div>
            {ragHistory.length > 0 && (
              <button className="clear-history" onClick={clearRagHistory}>
                Effacer l’historique
              </button>
            )}
          </section>
        )}
        <details className="service-addresses">
          <summary><span>URL</span> Adresses des services</summary>
          <div className="service-address-list">
            <a href={`${API_URL}/health`} target="_blank" rel="noreferrer">
              <strong>API sentiment</strong><small>{API_URL}/health</small>
            </a>
            <a href={`${API_URL}/v1/rag/stats`} target="_blank" rel="noreferrer">
              <strong>API RAG</strong><small>{API_URL}/v1/rag/stats</small>
            </a>
            <a href={`${OLLAMA_URL}/api/tags`} target="_blank" rel="noreferrer">
              <strong>Ollama</strong><small>{OLLAMA_URL}/api/tags</small>
            </a>
            <a href={`${MLFLOW_URL}/health`} target="_blank" rel="noreferrer">
              <strong>MLflow</strong><small>{MLFLOW_URL}/health</small>
            </a>
          </div>
        </details>
      </aside>

      <div className="main-area">
        <section className="workspace">
        {tab === 'home' ? (
          <>
            <header className="page-heading">
              <p className="eyebrow">Accueil</p>
              <h1>Tableau de bord sentiment-app</h1>
              <p>
                Deux interfaces sur la même API : l’analyse de sentiment (TP1 à TP6)
                et l’assistant RAG qui répond sur le cours (TP7).
              </p>
            </header>

            <section className="dashboard-section">
              <div className="section-heading">
                <div>
                  <h2>État des services</h2>
                  <p>Disponibilité des services utilisés par le projet.</p>
                </div>
                <div className="service-controls">
                  {lastChecked && <span>Mis à jour à {lastChecked}</span>}
                  <button
                    className="refresh-button"
                    onClick={refreshServices}
                    disabled={checkingServices}
                  >
                    {checkingServices ? 'Vérification...' : 'Actualiser'}
                  </button>
                </div>
              </div>

              <div className="service-grid">
                {[
                  {
                    id: 'sentiment',
                    title: 'API sentiment',
                    base: API_URL,
                    path: '/health',
                  },
                  {
                    id: 'rag',
                    title: 'API RAG',
                    base: API_URL,
                    path: '/v1/rag/stats',
                  },
                  {
                    id: 'ollama',
                    title: 'Ollama',
                    base: OLLAMA_URL,
                    path: '/api/tags',
                  },
                  {
                    id: 'mlflow',
                    title: 'MLflow',
                    base: MLFLOW_URL,
                    path: '/health',
                  },
                ].map((service) => (
                  <article className="service-card" key={service.id}>
                    <div className="service-card-heading">
                      <h3>{service.title}</h3>
                    </div>
                    <p className="service-endpoint">
                      <a href={`${service.base}${service.path}`} target="_blank" rel="noreferrer">
                        {service.base.replace('127.0.0.1', 'localhost')}
                      </a>
                      {' · GET '}
                      {service.path}
                    </p>
                    <div className={`service-state ${services[service.id].status}`}>
                      <span aria-hidden="true">
                        {services[service.id].status === 'ready'
                          ? '✓'
                          : services[service.id].status === 'checking' ? '…' : '!'}
                      </span>
                      {services[service.id].label}
                    </div>
                    <p className="service-detail">{services[service.id].detail}</p>
                  </article>
                ))}
              </div>
            </section>

            <section className="dashboard-section">
              <div className="section-heading">
                <div>
                  <h2>Les deux interfaces</h2>
                  <p>Choisissez l’outil adapté à votre besoin.</p>
                </div>
              </div>
              <div className="interface-grid">
                <article className="interface-card sentiment-interface">
                  <h3>Analyse de sentiment <span aria-hidden="true">↗</span></h3>
                  <p>
                    Un avis ou un fichier CSV d’avis : verdict positif, négatif
                    ou indéterminé, avec la confiance du modèle.
                  </p>
                  <div className="interface-actions">
                    <button className="interface-link" onClick={() => setTab('single')}>
                      → Ouvrir l’analyse de sentiment
                    </button>
                    <button className="interface-link" onClick={() => setTab('batch')}>
                      → Importer un fichier CSV
                    </button>
                  </div>
                </article>
                <article className="interface-card rag-interface">
                  <h3>Assistant RAG du cours <span aria-hidden="true">↗</span></h3>
                  <p>
                    Une question sur le cours : réponse citée ou abstention,
                    avec les passages retrouvés et les citations vérifiées par le code.
                  </p>
                  <div className="interface-actions">
                    <button className="interface-link" onClick={() => setTab('course')}>
                      → Ouvrir l’assistant RAG
                    </button>
                  </div>
                </article>
              </div>
            </section>
          </>
        ) : tab === 'single' ? (
          <>
            <header className="page-heading">
              <p className="eyebrow">Analyse automatisée</p>
              <h1>Analyse de sentiment</h1>
              <p>Identifiez le sentiment d’un avis client et consultez son score de confiance.</p>
            </header>
          <div className="panel">
            <label htmlFor="review">Avis client</label>
            <textarea
              id="review"
              value={text}
              maxLength={2000}
              onChange={(event) => setText(event.target.value)}
              placeholder="Ex. Le produit est excellent et la livraison était très rapide..."
            />
            <div className="panel-footer">
              <span>{text.length} / 2000 caractères</span>
              <button className="primary" onClick={analyze} disabled={loading}>
                {loading ? 'Analyse...' : 'Analyser'}
              </button>
            </div>

            {error && <div className="alert error">{error}</div>}
            {result && (
              <div className={`result ${result.label.toLowerCase()}`}>
                <div>
                  <span>Verdict</span>
                  <strong>{verdicts[result.label]}</strong>
                </div>
                <div className="confidence">
                  <span>Confiance</span>
                  <strong>{Math.round(result.score * 100)}%</strong>
                </div>
              </div>
            )}
          </div>
          </>
        ) : tab === 'batch' ? (
          <>
            <header className="page-heading">
              <p className="eyebrow">Analyse automatisée</p>
              <h1>Analyse d’un fichier CSV</h1>
              <p>Importez plusieurs avis, analysez-les et téléchargez les résultats.</p>
            </header>
          <div className="panel">
            <input
              ref={fileInput}
              type="file"
              accept=".csv,text/csv"
              onChange={(event) => loadCsv(event.target.files[0])}
              hidden
            />
            <button
              className="dropzone"
              onClick={() => fileInput.current?.click()}
              type="button"
            >
              <span className="upload-icon">CSV</span>
              <strong>{fileName || 'Choisir un fichier CSV'}</strong>
              <small>Une colonne « text » est requise</small>
            </button>

            {error && <div className="alert error">{error}</div>}
            {rows.length > 0 && (
              <>
                <div className="summary">
                  {Object.entries(summary).map(([label, count]) => (
                    <div key={label}><strong>{count}</strong><span>{label}</span></div>
                  ))}
                </div>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        {Object.keys(rows[0]).map((column) => <th key={column}>{column}</th>)}
                      </tr>
                    </thead>
                    <tbody>
                      {rows.map((row, index) => (
                        <tr key={index}>
                          {Object.keys(row).map((column) => <td key={column}>{row[column]}</td>)}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <button className="primary download" onClick={downloadCsv}>Télécharger les résultats</button>
              </>
            )}
          </div>
          </>
        ) : (
          <>
            <header className="page-heading">
              <p className="eyebrow">Assistant RAG</p>
              <h1>Assistant RAG du cours</h1>
              <p>Interrogez les documents du cours et consultez les citations.</p>
            </header>
          <div className="panel">
            <label htmlFor="course-question">Votre question sur le cours</label>
            <textarea
              id="course-question"
              value={ragQuestion}
              maxLength={500}
              onChange={(event) => setRagQuestion(event.target.value)}
              placeholder="Ex. Comment télécharger le modèle de langage ?"
            />
            <div className="panel-footer">
              <span>Réponses fondées sur les documents du cours</span>
              <button className="primary" onClick={askCourse} disabled={loading}>
                {loading ? 'Recherche...' : 'Poser la question'}
              </button>
            </div>

            {error && <div className="alert error">{error}</div>}
            {ragHistory.length === 0 ? (
              <p className="rag-empty">Les réponses et citations vérifiées apparaîtront ici.</p>
            ) : (
              <div className="rag-history">
                {ragHistory.map(({ id, question, response, time }) => (
                  <article className="rag-history-entry" key={id}>
                    <div className="rag-history-question">
                      <span>Question · {time}</span>
                      <p>{question}</p>
                    </div>
                    <div className="rag-metrics">
                      <div>
                        <span>Abstention</span>
                        <strong>{response.answer.hors_corpus ? 'Oui' : 'Non'}</strong>
                      </div>
                      <div>
                        <span>Modèle appelé</span>
                        <strong>{response.llm_appele ? 'Oui' : 'Non'}</strong>
                      </div>
                      <div>
                        <span>Citations rejetées</span>
                        <strong>{response.citations_rejetees}</strong>
                      </div>
                      <div>
                        <span>Latence</span>
                        <strong>
                          {response.latence_s == null ? '—' : `${response.latence_s.toFixed(1)} s`}
                        </strong>
                      </div>
                    </div>
                    <p className="confidence-note">
                      Confiance déclarée par le modèle : {response.answer.confiance.toFixed(2)}
                      {' '}(une valeur donnée par le modèle, pas une mesure).
                    </p>
                    <div className={`result ${response.answer.hors_corpus ? 'indetermine' : 'positive'}`}>
                      <div>
                        <span>{response.answer.hors_corpus ? 'Réponse non étayée par le cours' : 'Réponse'}</span>
                        <strong>{response.answer.reponse}</strong>
                      </div>
                      <div className="confidence">
                        <span>Confiance</span>
                        <strong>{Math.round(response.answer.confiance * 100)}%</strong>
                      </div>
                    </div>
                    <section className="citations">
                      <h2>Citations vérifiées par le code ({response.answer.citations.length})</h2>
                      {response.answer.citations.length === 0 ? (
                        <p className="rag-empty">Aucune citation.</p>
                      ) : (
                        response.answer.citations.map((citation, index) => (
                          <blockquote key={`${citation.source}-${index}`}>
                            <p>« {citation.extrait} »</p>
                            <cite>{citation.source} · {citation.section}</cite>
                          </blockquote>
                        ))
                      )}
                    </section>
                    <section className="retrieved-passages">
                      <h2>Passages retrouvés ({response.sources.length})</h2>
                      {response.sources.length === 0 ? (
                        <p className="rag-empty">Aucun passage retrouvé.</p>
                      ) : (
                        <div className="table-wrap">
                          <table>
                            <thead>
                              <tr><th>Source</th><th>Section</th><th>Score</th></tr>
                            </thead>
                            <tbody>
                              {response.sources.map((source, index) => (
                                <tr key={`${source.source}-${source.section}-${index}`}>
                                  <td>{source.source}</td>
                                  <td>{source.section}</td>
                                  <td>
                                    <div className="rag-score">
                                      <span style={{ width: `${Math.min(1, Math.max(0, source.score)) * 100}%` }} />
                                      <strong>{source.score.toFixed(2)}</strong>
                                    </div>
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </section>
                  </article>
                ))}
              </div>
            )}
          </div>
          </>
        )}
        </section>
      </div>
    </main>
  )
}

export default App
