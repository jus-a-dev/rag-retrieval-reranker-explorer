# Changelog

All notable changes to the Python package `llm-reranker` are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the package uses [semantic versioning](https://semver.org).

## [Unreleased]

### Fixed

- Report provider errors returned inside HTTP 200 JSON replies (at the top level or on the first choice) as `provider_error` with their status code and retry behavior instead of `invalid_response`.

## [0.1.0] - 2026-12-29

First release.

### Added

- `rerank(query, documents)` scores each document from 0 to 100 with an LLM and returns `RerankResult` objects (`index`, `document`, `score`, `rank`), best first.
- `arerank()`, the same for asyncio.
- `Reranker`, which reuses one configuration across calls.
- Groq by default (`openai/gpt-oss-20b`), and any OpenAI-compatible API through `base_url`. `GROQ_API_KEY` is only read for Groq, never sent to other hosts.
- Documents can be strings, mappings or objects with `text` or `page_content` (LangChain `Document`), or any shape with `get_text`.
- Strict checking of the model's reply: every candidate must be scored exactly once with a number from 0 to 100.
- `RerankError` with the codes `missing_api_key`, `provider_error` and `invalid_response`, and the provider's reply as `response` for HTTP errors.
- Retries after network errors, HTTP 429 and 5xx responses, and malformed replies, honouring `Retry-After`.
- `top_n`, `max_retries`, `timeout` and `client` (your own `httpx` client) options.
- Tolerates replies wrapped in a markdown code fence or preceded by a `<think>` reasoning block.
- Type hints, checked with `mypy --strict`. Runs on Python 3.10 and newer. `httpx` is the only runtime dependency.

[Unreleased]: https://github.com/jus-a-dev/rag-retrieval-reranker-explorer/compare/llm-reranker-py-v0.1.0...HEAD
[0.1.0]: https://github.com/jus-a-dev/rag-retrieval-reranker-explorer/releases/tag/llm-reranker-py-v0.1.0
