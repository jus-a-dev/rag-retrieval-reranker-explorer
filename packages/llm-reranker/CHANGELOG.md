# Changelog

All notable changes to `llm-reranker` are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the package uses [semantic versioning](https://semver.org).

## [Unreleased]

### Fixed

- Surface provider errors in HTTP 200 replies, including on the first choice. A blocked
  input now stops immediately, while rate limits and server failures can still retry.

## [0.1.1] - 2026-12-29

### Security

- An API key with a line break or another invalid character inside it no longer appears in the error. Such a key now throws a `TypeError` that doesn't show it. In 0.1.0, the message, stack and `cause` of the `RerankError` contained the key.

### Fixed

- A `baseURL` that isn't an `http://` or `https://` URL, or that contains a username or password, throws a `TypeError` with a clear message. Before, the request was attempted and failed with a `provider_error`.
- A reply that opens a code fence and is then filled with newlines no longer blocks the process. 500,000 newlines took over a minute.
- Whitespace around an API key is removed, and a key that is only whitespace counts as missing.

## [0.1.0] - 2026-12-17

First release.

### Added

- `rerank(query, documents, options)` scores each document from 0 to 100 with an LLM and returns them best first, as `{ index, document, score, rank }`.
- `createReranker(defaults)` reuses one configuration across calls.
- Groq by default (`openai/gpt-oss-20b`), and any OpenAI-compatible API through `baseURL`. `GROQ_API_KEY` is only read for Groq, never sent to other hosts.
- Documents can be strings, objects with `text` or `pageContent` (LangChain `Document`), or any shape with `getText`.
- Strict checking of the model's reply: every candidate must be scored exactly once with a number from 0 to 100.
- A typed `RerankError` with the codes `missing_api_key`, `provider_error` and `invalid_response`, keeping the original error as `cause`.
- Retries after network errors, HTTP 429 and 5xx responses, and malformed replies, honouring `Retry-After`.
- `topN`, `signal` (`AbortSignal`) and custom `fetch` options.
- Tolerates replies wrapped in a markdown code fence or preceded by a `<think>` reasoning block.
- ESM, CommonJS and TypeScript declarations. Runs on Node 18+ and other runtimes with a global `fetch`. No runtime dependencies.

[Unreleased]: https://github.com/jus-a-dev/rag-retrieval-reranker-explorer/compare/llm-reranker-v0.1.1...HEAD
[0.1.1]: https://github.com/jus-a-dev/rag-retrieval-reranker-explorer/compare/llm-reranker-v0.1.0...llm-reranker-v0.1.1
[0.1.0]: https://github.com/jus-a-dev/rag-retrieval-reranker-explorer/releases/tag/llm-reranker-v0.1.0
