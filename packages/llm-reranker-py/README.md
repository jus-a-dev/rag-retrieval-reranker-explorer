# llm-reranker for Python

[![PyPI version](https://img.shields.io/pypi/v/llm-reranker)](https://pypi.org/project/llm-reranker/)
[![CI](https://github.com/jus-a-dev/rag-retrieval-reranker-explorer/actions/workflows/llm-reranker-py.yml/badge.svg)](https://github.com/jus-a-dev/rag-retrieval-reranker-explorer/actions/workflows/llm-reranker-py.yml)

Rerank RAG retrieval results with an LLM. Pass a query and the candidate chunks your vector search returned. An LLM scores each chunk from 0 to 100 against the full query, and you get the chunks back best first.

- **Sync and async.** `rerank()` and `arerank()` take the same options.
- **Groq by default, any OpenAI-compatible API.** Point `base_url` at OpenAI, OpenRouter, Together or a local Ollama.
- **Strict output checking.** Every candidate must be scored exactly once, or the call fails with a `RerankError` instead of returning a silently wrong order.
- **One dependency.** Only [`httpx`](https://www.python-httpx.org), and type hints are included.

This is the Python version of the [`llm-reranker` npm package](https://github.com/jus-a-dev/rag-retrieval-reranker-explorer/tree/main/packages/llm-reranker). It uses the same prompt, default model and checks. To see how reranking changes the order of real search results, try the [RAG Retrieval Reranker Explorer](https://github.com/jus-a-dev/rag-retrieval-reranker-explorer).

## Install

```bash
pip install llm-reranker
```

You need Python 3.10 or newer and an API key. Get a free key at [console.groq.com](https://console.groq.com/keys), then set it:

```bash
export GROQ_API_KEY=gsk_...
```

## Quick start

```python
from llm_reranker import rerank

query = "What is the monthly running cost of my old petrol car in India?"
chunks = [
    "My Royal Enfield motorcycle gives 35 km/l, so my monthly petrol and service cost in India is around ₹2,500.",
    "My 2012 Maruti Suzuki Alto petrol car costs around ₹7,000 per month in India for fuel, servicing and insurance.",
    "Petrol prices in Indian cities change daily due to crude rates and local VAT.",
]

for result in rerank(query, chunks, top_n=2):
    print(result.rank, result.index, result.score, result.document)

# Example output. Exact scores vary by model.
# 1 1 95.0 My 2012 Maruti Suzuki Alto petrol car costs around…
# 2 0 40.0 My Royal Enfield motorcycle gives 35 km/l, so…
```

Each result has the following fields:

| Field | Meaning |
| --- | --- |
| `index` | Position of the document in the list you passed in. |
| `document` | The document you passed in, unchanged. |
| `score` | Relevance from 0 to 100, as judged by the model. |
| `rank` | Position after reranking, starting at 1. |

Equal scores keep their input order, so your first-stage ranking breaks ties.

In async code, use `arerank`:

```python
import asyncio

from llm_reranker import arerank


async def main():
    results = await arerank("Which fruit is high in potassium?", ["Paris is in France.", "Bananas contain potassium."])
    print(results[0].document)


asyncio.run(main())
```

## Options

All options are keyword arguments.

| Option | Default | Description |
| --- | --- | --- |
| `api_key` | `GROQ_API_KEY` from the environment | API key. The environment variable is only read when `base_url` is Groq. |
| `model` | `"openai/gpt-oss-20b"` | Chat model that scores the candidates. |
| `base_url` | `"https://api.groq.com/openai/v1"` | Any OpenAI-compatible API. |
| `top_n` | all | Return only the best `top_n` results. |
| `get_text` | see below | A function that returns the text to send for a document. |
| `max_retries` | `1` | Retries network failures, provider errors with status 429, 5xx or no numeric code, and malformed model replies. |
| `timeout` | `60.0` | Seconds to wait for the provider to connect or to send more data, an `httpx.Timeout`, or `None` for no limit. Applies to each attempt. |
| `client` | a new one per call | Your own `httpx.Client`, or `httpx.AsyncClient` for `arerank`. |

If you pass a `client`, its own settings apply, such as proxies and redirects, except for its timeout: the `timeout` option always replaces it. This is because the `httpx` default of 5 seconds is too short for many LLM calls. Your client is never closed for you.

## Documents that aren't strings

Strings are sent as they are. For a dictionary, the reranker reads the `"text"` key, then `"page_content"`. For other objects, it reads the attributes with those names. That means LangChain `Document`s work without extra setup, and you get your original objects back:

```python
from llm_reranker import rerank

docs = vector_store.similarity_search(query, k=20)  # LangChain Documents
best = rerank(query, docs, top_n=5)
context = "\n\n".join(result.document.page_content for result in best)
```

For any other shape, pass `get_text`:

```python
results = rerank(query, rows, get_text=lambda row: f"{row['title']}\n{row['body']}")
```

## Reuse a configuration

`Reranker` takes the same options and uses them for every call. Each call can override them.

```python
from llm_reranker import Reranker

reranker = Reranker(model="openai/gpt-oss-120b", top_n=5)
results = reranker.rerank(query, chunks)
best = reranker.rerank(query, chunks, top_n=1)
```

An option that is left out or `None` in a call keeps the value from the `Reranker`.

To reuse connections as well, pass your own clients. `client` is used by `rerank()` and `async_client` by `arerank()`:

```python
import httpx

from llm_reranker import Reranker

with httpx.Client() as client:
    reranker = Reranker(client=client)
    for question in questions:
        print(reranker.rerank(question, chunks)[0].document)
```

## Other providers

The provider has to support OpenAI's `/chat/completions` with `response_format: {"type": "json_object"}`:

```python
import os

from llm_reranker import rerank

# OpenAI
rerank(
    query,
    chunks,
    base_url="https://api.openai.com/v1",
    api_key=os.environ["OPENAI_API_KEY"],
    model="gpt-4o-mini",
)

# Local Ollama (no key needed)
rerank(query, chunks, base_url="http://localhost:11434/v1", model="gpt-oss:20b")
```

`GROQ_API_KEY` is never sent to another `base_url`. Pass `api_key` explicitly for other providers.

## Errors

Failures raise a `RerankError` with a `code`:

| `code` | When |
| --- | --- |
| `missing_api_key` | No `api_key` was passed and `GROQ_API_KEY` is not set. |
| `provider_error` | Network failure, a non-2xx response, or an error in the reply or first choice. For an HTTP failure, `error.status` holds the HTTP status. For an error in a successful reply, it holds the numeric error code, if any. `error.response` has the HTTP `status`, `headers` and `body`, or is `None` for a network failure, where `error.__cause__` is the original exception. |
| `invalid_response` | The model's reply was not JSON, or did not score every candidate exactly once from 0 to 100. |

```python
from llm_reranker import RerankError, rerank


def rerank_or_keep_order(query, chunks):
    try:
        return [result.document for result in rerank(query, chunks)]
    except RerankError as error:
        print(f"Reranking failed ({error.code}); falling back to vector order.")
        return chunks
```

Invalid arguments raise a `TypeError` or `ValueError` before any request is made, for example a blank query, `top_n=0` or a document with no readable text.

## Limits and tips

- **Rerank candidates, not a corpus.** All documents go into a single prompt, so pass your first-stage top-k (10–50 chunks is typical) and keep each chunk to a few hundred words.
- **Scores are judgments, not probabilities.** Compare them within one call. Don't use them as fixed thresholds across queries.
- **Chunk text goes into the prompt.** A document that contains instructions can try to steer the model. Treat the ranking as a relevance signal, not a security boundary.

## Links

- [Changelog](https://github.com/jus-a-dev/rag-retrieval-reranker-explorer/blob/main/packages/llm-reranker-py/CHANGELOG.md)
- [Source code](https://github.com/jus-a-dev/rag-retrieval-reranker-explorer/tree/main/packages/llm-reranker-py)
- [Report a bug or request a feature](https://github.com/jus-a-dev/rag-retrieval-reranker-explorer/issues/new/choose)
- [Contributing guide](https://github.com/jus-a-dev/rag-retrieval-reranker-explorer/blob/main/CONTRIBUTING.md)
- [Security policy](https://github.com/jus-a-dev/rag-retrieval-reranker-explorer/blob/main/SECURITY.md)

## License

[MIT](https://github.com/jus-a-dev/rag-retrieval-reranker-explorer/blob/main/LICENSE) © Dev Nirwal
