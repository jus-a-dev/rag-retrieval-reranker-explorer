import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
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

  it('exposes which view is selected and updates it when switching', () => {
    render(<App />)

    const cosine = screen.getByRole('button', { name: 'Cosine similarity' })
    const reranker = screen.getByRole('button', { name: 'LLM reranker' })
    expect(cosine).toHaveAttribute('aria-pressed', 'true')
    expect(reranker).toHaveAttribute('aria-pressed', 'false')

    fireEvent.click(reranker)
    expect(cosine).toHaveAttribute('aria-pressed', 'false')
    expect(reranker).toHaveAttribute('aria-pressed', 'true')
  })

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
})
