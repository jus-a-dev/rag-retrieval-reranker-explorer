import { useMemo, useState } from 'react'
import Plot from 'react-plotly.js'
import './App.css'

const EXAMPLE_DOCUMENTS = `Machine learning models transform input data into predictions.
Embeddings represent text as numerical vectors in semantic space.
Cosine similarity measures the angle between two embedding vectors.
Reranking uses a language model to assess relevance more deeply.`

function App() {
  const [view, setView] = useState('cosine')
  const [documentsText, setDocumentsText] = useState(EXAMPLE_DOCUMENTS)
  const [query, setQuery] = useState('How are text embeddings compared?')
  const [topK, setTopK] = useState(3)
  const [responses, setResponses] = useState({
    cosine: { data: null, error: '', submittedQuery: '' },
    rerank: { data: null, error: '', submittedQuery: '' },
  })
  const [loading, setLoading] = useState(false)
  const { data, error, submittedQuery } = responses[view]

  const documents = useMemo(
    () => documentsText.split('\n').map((line) => line.trim()).filter(Boolean),
    [documentsText],
  )
  const maxTopK = Math.max(1, Math.min(documents.length || 1, 20))

  function updateResponse(mode, changes) {
    setResponses((previous) => ({
      ...previous,
      [mode]: { ...previous[mode], ...changes },
    }))
  }

  async function submit(event) {
    event.preventDefault()
    // The active tab can change while the request is in flight.
    const submittedView = view
    const requestQuery = query.trim()
    updateResponse(submittedView, { error: '' })
    if (!requestQuery || documents.length === 0) {
      updateResponse(submittedView, { error: 'Enter a query and at least one non-empty document line.' })
      return
    }
    const safeTopK = Math.min(topK, documents.length)
    setLoading(true)
    try {
      const response = await fetch(`/api/${submittedView === 'cosine' ? 'retrieve' : 'rerank'}/`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ documents, query: requestQuery, top_k: safeTopK }),
      })
      const body = await response.json()
      if (!response.ok) throw new Error(body.detail || 'The request could not be completed.')
      updateResponse(submittedView, { data: body, submittedQuery: requestQuery })
    } catch (requestError) {
      updateResponse(submittedView, { data: null, error: requestError.message, submittedQuery: '' })
    } finally {
      setLoading(false)
    }
  }

  const isReranked = view === 'rerank' && data?.results?.[0]?.rerank_rank
  const chartData = data && [
    {
      x: [data.query_position[0]],
      y: [data.query_position[1]],
      text: ['Query'],
      mode: 'markers+text',
      type: 'scatter',
      textposition: 'top center',
      marker: { color: '#f6ad55', size: 18, symbol: 'star' },
      name: 'Query',
    },
    {
      x: data.results.map((item) => item.position[0]),
      y: data.results.map((item) => item.position[1]),
      text: data.results.map((item) => `#${item.id + 1}`),
      customdata: data.results.map((item) => [item.document, item.cosine_similarity, item.rerank_score]),
      hovertemplate: '<b>%{customdata[0]}</b><br>Cosine: %{customdata[1]:.3f}<br>Rerank: %{customdata[2]:.1f}<extra></extra>',
      mode: 'markers+text',
      type: 'scatter',
      textposition: 'top center',
      marker: {
        color: data.results.map((item) => isReranked ? item.rerank_score : item.cosine_similarity),
        colorscale: 'Viridis',
        size: 15,
        showscale: true,
        colorbar: { title: isReranked ? 'Rerank score' : 'Cosine score' },
      },
      name: 'Top results',
    },
  ]

  return (
    <main>
      <header>
        <p className="eyebrow">Semantic search laboratory</p>
        <h1>Embedding Explorer</h1>
        <p className="subtitle">See how vector similarity finds documents, then compare it with LLM reranking.</p>
      </header>

      <nav aria-label="Visualization type">
        <button className={view === 'cosine' ? 'active' : ''} onClick={() => setView('cosine')} type="button">
          Cosine similarity
        </button>
        <button className={view === 'rerank' ? 'active' : ''} onClick={() => setView('rerank')} type="button">
          LLM reranker
        </button>
      </nav>

      <section className="workspace">
        <form onSubmit={submit} className="controls">
          <label htmlFor="documents">Document chunks <span>{documents.length} parsed</span></label>
          <textarea id="documents" value={documentsText} onChange={(event) => setDocumentsText(event.target.value)} rows="10" placeholder="One document chunk per line" />
          <p className="hint">Each non-empty line is parsed as an individual document.</p>
          <label htmlFor="query">Search query</label>
          <input id="query" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="What do you want to find?" />
          <label htmlFor="top-k">Relevant results: <strong>top {Math.min(topK, maxTopK)}</strong></label>
          <input id="top-k" type="range" min="1" max={maxTopK} value={Math.min(topK, maxTopK)} onChange={(event) => setTopK(Number(event.target.value))} />
          {error && <p className="error" role="alert">{error}</p>}
          <button className="run" disabled={loading} type="submit">
            {loading ? 'Analyzing...' : view === 'cosine' ? 'Visualize similarity' : 'Retrieve and rerank'}
          </button>
        </form>

        <section className="results" aria-live="polite">
          <div className="results-heading">
            <div>
              <p className="eyebrow">{view === 'cosine' ? 'Vector retrieval' : 'LLM-enhanced retrieval'}</p>
              <h2>{view === 'cosine' ? 'Cosine similarity' : 'Reranked results'}</h2>
            </div>
            {data && <span className="count">{data.results.length} of {data.total_documents}</span>}
          </div>
          {data && <p className="hint" style={{ overflowWrap: 'anywhere' }}>Results for "{submittedQuery}"</p>}
          {!data && <div className="empty">Submit a query to map your documents in embedding space.</div>}
          {chartData && (
            <Plot
              data={chartData}
              layout={{ autosize: true, height: 390, margin: { l: 30, r: 30, t: 25, b: 30 }, paper_bgcolor: 'transparent', plot_bgcolor: 'transparent', xaxis: { visible: false }, yaxis: { visible: false }, legend: { orientation: 'h' } }}
              config={{ displayModeBar: false, responsive: true }}
              className="plot"
            />
          )}
          {data?.results.map((item) => (
            <article className="result" key={item.id}>
              <span className="rank">#{isReranked ? item.rerank_rank : item.cosine_rank}</span>
              <div>
                <p>{item.document}</p>
                <small>Cosine similarity <strong>{item.cosine_similarity.toFixed(3)}</strong></small>
              </div>
              {isReranked && <div className="rerank-score"><strong>{item.rerank_score.toFixed(1)}</strong><small>LLM score {item.rank_change ? `${item.rank_change > 0 ? '↑' : '↓'} ${Math.abs(item.rank_change)}` : '—'}</small></div>}
            </article>
          ))}
        </section>
      </section>
    </main>
  )
}

export default App
