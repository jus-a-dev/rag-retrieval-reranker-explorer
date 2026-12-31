export interface RerankOptions<T = unknown> {
  /**
   * API key for the provider. When `baseURL` points at Groq (the default), it falls back to the
   * `GROQ_API_KEY` environment variable. For any other `baseURL` it is never read from the
   * environment, so a Groq key cannot leak to another host.
   */
  apiKey?: string;
  /** Chat model used to score the candidates. Default: `openai/gpt-oss-20b`. */
  model?: string;
  /** Base URL of an OpenAI-compatible API. Default: `https://api.groq.com/openai/v1`. */
  baseURL?: string;
  /** Return only the best `topN` results. Default: all of them. */
  topN?: number;
  /**
   * Extracts the text the model should read from each document. By default a string is used
   * as-is, and an object's `text` or `pageContent` (LangChain `Document`) field is used.
   */
  getText?: (document: T, index: number) => string;
  /**
   * How many times to retry after a network failure, a provider error with status 429, 5xx
   * or no numeric code, or a malformed model reply. Default: 1.
   */
  maxRetries?: number;
  /** Cancels the request, including any wait between retries. */
  signal?: AbortSignal;
  /** Custom `fetch` implementation, for tests or runtimes without a global `fetch`. */
  fetch?: typeof fetch;
}

export interface RerankResult<T> {
  /** Position of the document in the array you passed in (0-based). */
  index: number;
  /** The document you passed in, unchanged. */
  document: T;
  /** Relevance score from 0 to 100 assigned by the model. */
  score: number;
  /** Position after reranking (1-based). */
  rank: number;
}

/** Options that can be shared across calls made through `createReranker`. */
export type RerankerDefaults = Omit<RerankOptions, 'getText' | 'signal'>;

export interface Reranker {
  rerank<T>(
    query: string,
    documents: readonly T[],
    options?: RerankOptions<T>,
  ): Promise<RerankResult<T>[]>;
}
