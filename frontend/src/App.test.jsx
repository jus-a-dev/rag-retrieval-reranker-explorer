import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App.jsx'

vi.mock('react-plotly.js', () => ({
  default: () => <div data-testid="plot" />,
}))

describe('App reranking', () => {
  beforeEach(() => {
    vi.stubGlobal('fetch', vi.fn())
  })

  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
  })

  function selectReranker() {
    fireEvent.click(screen.getByRole('button', { name: 'LLM reranker' }))
  }

  it('posts the reranking request and displays returned reranked results', async () => {
    fetch.mockResolvedValue({
      ok: true,
      json: vi.fn().mockResolvedValue({
        query_position: [0, 0],
        total_documents: 1,
        results: [{
          id: 0,
          document: 'Machine learning models transform input data into predictions.',
          cosine_similarity: 0.9,
          cosine_rank: 1,
          rerank_score: 95,
          rerank_rank: 1,
          rank_change: 0,
          position: [1, 1],
        }],
      }),
    })
    render(<App />)

    selectReranker()
    fireEvent.click(screen.getByRole('button', { name: 'Retrieve and rerank' }))

    await waitFor(() => expect(fetch).toHaveBeenCalledOnce())
    expect(fetch).toHaveBeenCalledWith('/api/rerank/', expect.objectContaining({
      method: 'POST',
      body: expect.stringContaining('"top_k":3'),
    }))
    expect(screen.getByText('95.0')).toBeInTheDocument()
  })

  it('shows the safe reranking-service error returned by the API', async () => {
    fetch.mockResolvedValue({
      ok: false,
      json: vi.fn().mockResolvedValue({
        detail: 'Reranking is temporarily unavailable. Try again later or use cosine similarity.',
      }),
    })
    render(<App />)

    selectReranker()
    fireEvent.click(screen.getByRole('button', { name: 'Retrieve and rerank' }))

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Reranking is temporarily unavailable. Try again later or use cosine similarity.',
    )
  })

  it('requires a query and a non-empty document before making a request', () => {
    render(<App />)

    fireEvent.change(screen.getByLabelText(/Document chunks/), { target: { value: '' } })
    fireEvent.click(screen.getByRole('button', { name: 'Visualize similarity' }))

    expect(screen.getByRole('alert')).toHaveTextContent('Enter a query and at least one non-empty document line.')
    expect(fetch).not.toHaveBeenCalled()
  })

  const cosineResults = [
    { id: 0, document: 'First cosine candidate', cosine_similarity: 0.9, cosine_rank: 1, position: [1, 1] },
    { id: 1, document: 'Second cosine candidate', cosine_similarity: 0.8, cosine_rank: 2, position: [2, 2] },
  ]
  const rerankResults = [
    { ...cosineResults[1], rerank_score: 95, rerank_rank: 1, rank_change: 1 },
    { ...cosineResults[0], rerank_score: 50, rerank_rank: 2, rank_change: -1 },
  ]

  function resultsResponse(results) {
    return {
      ok: true,
      json: async () => ({ query_position: [0, 0], total_documents: 2, results }),
    }
  }

  function expectResultOrder(first, second) {
    const articles = screen.getAllByRole('article')
    expect(articles).toHaveLength(2)
    expect(within(articles[0]).getByText(first)).toBeInTheDocument()
    expect(within(articles[0]).getByText('#1')).toBeInTheDocument()
    expect(within(articles[1]).getByText(second)).toBeInTheDocument()
    expect(within(articles[1]).getByText('#2')).toBeInTheDocument()
  }

  it('keeps cosine results out of the unsubmitted reranker view and restores them when switching back', async () => {
    fetch.mockResolvedValueOnce(resultsResponse(cosineResults))
    render(<App />)

    fireEvent.click(screen.getByRole('button', { name: 'Visualize similarity' }))
    await screen.findByText('First cosine candidate')
    expectResultOrder('First cosine candidate', 'Second cosine candidate')

    selectReranker()
    expect(screen.getByRole('heading', { name: 'Reranked results' })).toBeInTheDocument()
    expect(screen.getByText(/Submit a query/)).toBeInTheDocument()
    expect(screen.queryByRole('article')).not.toBeInTheDocument()
    expect(screen.queryByTestId('plot')).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Cosine similarity' }))
    expectResultOrder('First cosine candidate', 'Second cosine candidate')
  })

  it('retains distinct results, ranks and scores for each mode after running both requests', async () => {
    fetch.mockResolvedValueOnce(resultsResponse(rerankResults))
      .mockResolvedValueOnce(resultsResponse(cosineResults))
    render(<App />)

    selectReranker()
    fireEvent.click(screen.getByRole('button', { name: 'Retrieve and rerank' }))
    await screen.findByText('95.0')
    expectResultOrder('Second cosine candidate', 'First cosine candidate')

    fireEvent.click(screen.getByRole('button', { name: 'Cosine similarity' }))
    expect(screen.getByText(/Submit a query/)).toBeInTheDocument()
    expect(screen.queryByRole('article')).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Visualize similarity' }))
    await screen.findByText('First cosine candidate')
    expectResultOrder('First cosine candidate', 'Second cosine candidate')
    expect(screen.queryByText('95.0')).not.toBeInTheDocument()

    selectReranker()
    expectResultOrder('Second cosine candidate', 'First cosine candidate')
    expect(screen.getByText('95.0')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Cosine similarity' }))
    expectResultOrder('First cosine candidate', 'Second cosine candidate')
    expect(screen.queryByText('95.0')).not.toBeInTheDocument()
  })

  it('stores an in-flight response under the submitted view even after switching tabs', async () => {
    let resolve
    fetch.mockImplementationOnce(() => new Promise((done) => { resolve = done }))
    render(<App />)

    fireEvent.click(screen.getByRole('button', { name: 'Visualize similarity' }))
    selectReranker()
    await act(async () => { resolve(resultsResponse(cosineResults)) })

    expect(screen.getByRole('heading', { name: 'Reranked results' })).toBeInTheDocument()
    expect(screen.getByText(/Submit a query/)).toBeInTheDocument()
    expect(screen.queryByRole('article')).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Cosine similarity' }))
    expectResultOrder('First cosine candidate', 'Second cosine candidate')
  })

  it('does not show a pending reranker failure under the cosine results', async () => {
    let resolve
    fetch.mockResolvedValueOnce(resultsResponse(cosineResults))
      .mockImplementationOnce(() => new Promise((done) => { resolve = done }))
    render(<App />)

    fireEvent.click(screen.getByRole('button', { name: 'Visualize similarity' }))
    await screen.findByText('First cosine candidate')
    selectReranker()
    fireEvent.click(screen.getByRole('button', { name: 'Retrieve and rerank' }))
    fireEvent.click(screen.getByRole('button', { name: 'Cosine similarity' }))
    await act(async () => {
      resolve({ ok: false, json: async () => ({ detail: 'Reranking is temporarily unavailable.' }) })
    })

    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expectResultOrder('First cosine candidate', 'Second cosine candidate')

    selectReranker()
    expect(screen.getByRole('alert')).toHaveTextContent('Reranking is temporarily unavailable.')
    expect(screen.queryByRole('article')).not.toBeInTheDocument()
  })

  it('labels each view with the query that actually produced its cached results', async () => {
    fetch.mockResolvedValueOnce(resultsResponse(cosineResults))
      .mockResolvedValueOnce(resultsResponse(rerankResults))
    render(<App />)

    fireEvent.change(screen.getByLabelText('Search query'), { target: { value: '  machine learning predictions  ' } })
    fireEvent.click(screen.getByRole('button', { name: 'Visualize similarity' }))
    expect(await screen.findByText('Results for "machine learning predictions"')).toBeInTheDocument()
    expect(JSON.parse(fetch.mock.calls[0][1].body).query).toBe('machine learning predictions')

    selectReranker()
    expect(screen.queryByText(/^Results for/)).not.toBeInTheDocument()
    fireEvent.change(screen.getByLabelText('Search query'), { target: { value: 'cosine angle vectors' } })
    fireEvent.click(screen.getByRole('button', { name: 'Retrieve and rerank' }))
    expect(await screen.findByText('Results for "cosine angle vectors"')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Cosine similarity' }))
    expect(screen.getByLabelText('Search query')).toHaveValue('cosine angle vectors')
    expect(screen.getByText('Results for "machine learning predictions"')).toBeInTheDocument()
    expectResultOrder('First cosine candidate', 'Second cosine candidate')
  })

  it('keeps the submitted query label when the input changes during a request', async () => {
    let resolve
    fetch.mockImplementationOnce(() => new Promise((done) => { resolve = done }))
    render(<App />)

    fireEvent.change(screen.getByLabelText('Search query'), { target: { value: 'Initial query' } })
    fireEvent.click(screen.getByRole('button', { name: 'Visualize similarity' }))
    fireEvent.change(screen.getByLabelText('Search query'), { target: { value: 'Edited query' } })
    await act(async () => { resolve(resultsResponse(cosineResults)) })

    expect(screen.getByText('Results for "Initial query"')).toBeInTheDocument()
    expect(screen.queryByText('Results for "Edited query"')).not.toBeInTheDocument()
  })

  it('clears an old error when a retry in the same mode succeeds', async () => {
    fetch.mockResolvedValueOnce({ ok: false, json: async () => ({ detail: 'Try again later.' }) })
      .mockResolvedValueOnce(resultsResponse(cosineResults))
    render(<App />)

    fireEvent.click(screen.getByRole('button', { name: 'Visualize similarity' }))
    await screen.findByRole('alert')
    fireEvent.click(screen.getByRole('button', { name: 'Visualize similarity' }))
    await screen.findByText('First cosine candidate')
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(fetch).toHaveBeenCalledTimes(2)
  })

  it('removes old results and their query label when a new request in the same mode fails', async () => {
    fetch.mockResolvedValueOnce(resultsResponse(cosineResults))
      .mockResolvedValueOnce({ ok: false, json: async () => ({ detail: 'Try again later.' }) })
    render(<App />)

    fireEvent.click(screen.getByRole('button', { name: 'Visualize similarity' }))
    await screen.findByText('First cosine candidate')
    expect(screen.getByText(/^Results for/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Visualize similarity' }))
    await screen.findByRole('alert')
    expect(screen.queryByRole('article')).not.toBeInTheDocument()
    expect(screen.queryByText(/^Results for/)).not.toBeInTheDocument()
  })

  it('blocks a second request from the other tab while one is pending', async () => {
    let resolve
    fetch.mockImplementationOnce(() => new Promise((done) => { resolve = done }))
    render(<App />)

    fireEvent.click(screen.getByRole('button', { name: 'Visualize similarity' }))
    selectReranker()
    const pendingButton = screen.getByRole('button', { name: 'Analyzing...' })
    expect(pendingButton).toBeDisabled()
    fireEvent.click(pendingButton)
    expect(fetch).toHaveBeenCalledOnce()
    await act(async () => { resolve(resultsResponse(cosineResults)) })
    expect(screen.getByRole('button', { name: 'Retrieve and rerank' })).toBeEnabled()
  })
})
