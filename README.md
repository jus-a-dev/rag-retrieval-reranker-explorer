# Embedding Explorer

[![npm version](https://img.shields.io/npm/v/llm-reranker.svg?label=llm-reranker)](https://www.npmjs.com/package/llm-reranker)
[![PyPI version](https://img.shields.io/pypi/v/llm-reranker?label=llm-reranker%20%28PyPI%29)](https://pypi.org/project/llm-reranker/)
[![llm-reranker CI](https://github.com/jus-a-dev/rag-retrieval-reranker-explorer/actions/workflows/llm-reranker.yml/badge.svg)](https://github.com/jus-a-dev/rag-retrieval-reranker-explorer/actions/workflows/llm-reranker.yml)
[![license](https://img.shields.io/github/license/jus-a-dev/rag-retrieval-reranker-explorer.svg)](LICENSE)

A Django REST API and React application for comparing embedding cosine-similarity retrieval with LLM reranking.

## About me

I’m [@jus-a-dev](https://github.com/jus-a-dev), building practical projects to understand agentic AI, embeddings, retrieval, reranking, and RAG systems. I created this explorer to make the difference between semantic search and LLM-assisted relevance ranking visible and easier to experiment with.

## Setup

You need **Python 3.10 or newer** and **Node.js 22 or newer**. Run every command below from the repository root.

```bash
cp .env.example .env
python3 -m venv .venv
```

On Linux, the default PyTorch build brings in NVIDIA libraries, which makes the backend a download of about 3.3 GB. If you don't need a GPU, install the CPU-only build first to avoid them:

```bash
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
```

On an Apple silicon Mac the backend is about 220 MB, and you can skip that step. Then install everything else:

```bash
.venv/bin/pip install -r backend/requirements.txt
(cd frontend && npm install)
```

The embedding model is downloaded separately, the first time it's used.

Add `GROQ_API_KEY` to `.env` to use the reranking page with the default `groq` provider. `GROQ_RERANK_MODEL` chooses the Groq model, even when `RERANK_MODEL` is set (it defaults to `openai/gpt-oss-20b`). To use another provider, set `RERANK_PROVIDER` (`groq`, `openai`, or `anthropic`), `RERANK_MODEL`, and the matching API key (`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`), and install its optional LangChain package (`langchain-openai` or `langchain-anthropic`). Embeddings are generated locally with the configurable Hugging Face sentence-transformer model.

## Run locally

The backend reads `.env` when it starts, so restart it after you change a key.

```bash
.venv/bin/python backend/manage.py runserver
```

In another terminal:

```bash
cd frontend && npm run dev
```

The React development server proxies `/api` to Django. Each non-empty input line is one document chunk; no documents or embeddings are persisted.

## API

- `POST /api/retrieve/`: returns top-k cosine-similarity results and 2D embedding positions.
- `POST /api/rerank/`: returns the same retrieval results plus an LLM reranking of the top-k candidates.

Both accept `{ "documents": ["chunk one"], "query": "text", "top_k": 3 }`.

## Use the reranker in your own project

The reranker is also published as a standalone, dependency-free npm package, [`llm-reranker`](https://www.npmjs.com/package/llm-reranker) (source in [`packages/llm-reranker`](packages/llm-reranker)), for any JavaScript or TypeScript RAG pipeline on Node 18+:

```bash
npm install llm-reranker
```

```ts
import { rerank } from 'llm-reranker';

// GROQ_API_KEY is read from the environment.
const results = await rerank(query, retrievedChunks, { topN: 5 });
// [{ index, document, score, rank }, ...] best first
```

A copy is also listed under this repository's Packages as `@jus-a-dev/llm-reranker`, but installing from npm as above is simpler because GitHub Packages requires a token. It uses the same prompt and validation as this explorer's backend. It also works with LangChain `Document`s and with any OpenAI-compatible provider. See the [package README](packages/llm-reranker/README.md) for every option.

For Python 3.10+, install the same reranker from [PyPI](https://pypi.org/project/llm-reranker/) (source in [`packages/llm-reranker-py`](packages/llm-reranker-py)). `httpx` is its only dependency:

```bash
pip install llm-reranker
```

```python
from llm_reranker import rerank

results = rerank(query, retrieved_chunks, top_n=5)
```

See the [Python package README](packages/llm-reranker-py/README.md) for async use and every option.

## Worked example: old petrol car running cost

This example shows why a semantic retrieval stage and an LLM reranker complement each other. Enter the following document chunks, one per line:

| Document | Chunk | Expected relevance |
| --- | --- | --- |
| A | My 2012 Maruti Suzuki Alto petrol car costs around ₹7,000 per month in India for fuel, basic servicing, and third-party insurance. | Correct |
| B | A new Tata Nexon electric car in India costs just ₹1,500 per month for home charging, but the showroom price is much higher than a petrol car. | Wrong |
| C | My Royal Enfield motorcycle gives a mileage of 35 km/l, so my monthly petrol and service cost in India is only around ₹2,500. | Wrong |
| D | Petrol prices in Indian cities like Mumbai and Delhi change daily due to international crude rates and local VAT taxes. | Distractor |

Use this query and set **Relevant results** to **top 4**:

> What is the monthly running cost of my old petrol car in India?

### 1. Cosine similarity retrieval

Cosine similarity retrieves chunks whose embeddings are closest to the query. In this captured run, Document C ranks first (`0.650`) because it shares concepts such as *monthly*, *petrol*, *service*, and *cost*; the correct Alto document is second (`0.614`). This is a plausible semantic match, but it does not fully distinguish a motorcycle from the user's old car.

![Cosine similarity ranks the motorcycle document first](docs/screenshots/cosine-similarity-example.png)

### 2. LLM reranking

The reranker receives the cosine top-k candidates and evaluates each one against the full query. It recognizes that Document A is specifically about the user's old petrol car and moves it from cosine rank 2 to rank 1 with a relevance score of `95.0`. Documents about general fuel prices, a motorcycle, and an electric car follow.

![LLM reranking promotes the correct Alto document to first place](docs/screenshots/llm-reranker-example.png)

The exact scores can vary by reranker model, but the intended outcome is that the LLM uses the query's details—*old petrol car*, *India*, and *monthly running cost*—to prioritize Document A over superficially similar alternatives.

## How this connects to RAG

Retrieval-augmented generation (RAG) grounds an LLM response in relevant external documents instead of relying only on the model's trained knowledge. This application visualizes the retrieval portion of that pipeline and shows why reranking can improve the context sent to the answering model.

| RAG stage | What happens here | Old-car example |
| --- | --- | --- |
| 1. Index documents | Split source material into chunks and convert each chunk into an embedding vector. | Documents A-D are the chunks to search. |
| 2. Retrieve | Embed the user's question and use cosine similarity to select the nearest `top_k` chunks. | The motorcycle chunk is retrieved first because its wording is very similar to the query. |
| 3. Rerank | Ask a stronger relevance model to compare the retrieved candidates with the complete query. | The reranking LLM recognizes that the Alto chunk answers the question and moves Document A to rank 1. |
| 4. Augment and generate | Put the best reranked chunks into the prompt as context, then ask a generation LLM to answer with that evidence. | A RAG assistant could answer: “Your 2012 Maruti Suzuki Alto costs around ₹7,000 per month for fuel, basic servicing, and third-party insurance.” |

In a production RAG system, only the highest-ranked chunks are typically included in the final prompt to control token cost and reduce irrelevant context. The explorer stops after retrieval and reranking, making it possible to inspect whether the context **would be** correct before connecting it to a generation model.

## Release checks

```bash
.venv/bin/python backend/manage.py test retrieval.tests
(cd frontend && npm test && npm run lint && npm run build)
(cd packages/llm-reranker && npm install && npm run typecheck && npm test && npm run build && npm run verify-pack)
```

To release a new version of `llm-reranker`, follow the steps in CONTRIBUTING.md for [npm](CONTRIBUTING.md#releasing-llm-reranker-maintainers) or [PyPI](CONTRIBUTING.md#releasing-the-python-llm-reranker-maintainers).

## Contributing

Contributions are welcome, from bug reports to new features. Start with [CONTRIBUTING.md](CONTRIBUTING.md), which covers setup, the checks to run and how pull requests are reviewed. Please also read the [Code of Conduct](CODE_OF_CONDUCT.md). To report a security problem, follow [SECURITY.md](SECURITY.md) instead of opening a public issue.

## License

[MIT](LICENSE)
