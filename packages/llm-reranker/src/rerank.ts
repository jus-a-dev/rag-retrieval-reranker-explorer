import { RerankError } from './errors.js';
import type { Reranker, RerankerDefaults, RerankOptions, RerankResult } from './types.js';

export const DEFAULT_BASE_URL = 'https://api.groq.com/openai/v1';
export const DEFAULT_MODEL = 'openai/gpt-oss-20b';

const GROQ_HOSTNAME = 'api.groq.com';
const RETRY_BASE_DELAY_MS = 500;
const RETRY_MAX_DELAY_MS = 10_000;
const ERROR_BODY_PREVIEW_LENGTH = 500;

/**
 * Reorders `documents` by how relevant an LLM judges each one to be for `query`.
 *
 * All documents are sent in a single prompt, so pass the candidates from your first-stage
 * retrieval (for example the top 10-50 by cosine similarity), not a whole corpus.
 */
export async function rerank<T>(
  query: string,
  documents: readonly T[],
  options: RerankOptions<T> = {},
): Promise<RerankResult<T>[]> {
  if (typeof query !== 'string' || query.trim() === '') {
    throw new TypeError('query must be a non-empty string.');
  }
  if (!Array.isArray(documents)) {
    throw new TypeError('documents must be an array.');
  }
  const topN = options.topN;
  if (topN !== undefined && (!Number.isInteger(topN) || topN < 1)) {
    throw new TypeError('topN must be a positive integer.');
  }
  const maxRetries = options.maxRetries ?? 1;
  if (!Number.isInteger(maxRetries) || maxRetries < 0) {
    throw new TypeError('maxRetries must be a non-negative integer.');
  }

  const getText = options.getText ?? defaultGetText;
  const texts = documents.map((document, index) => {
    const text = getText(document, index);
    if (typeof text !== 'string') {
      throw new TypeError(`getText returned a ${typeof text} for the document at index ${index}; expected a string.`);
    }
    return text;
  });
  if (texts.length === 0) {
    return [];
  }

  const baseURL = (options.baseURL ?? DEFAULT_BASE_URL).replace(/\/+$/, '');
  const isGroq = parseBaseURL(baseURL).hostname === GROQ_HOSTNAME;
  const apiKey = (options.apiKey ?? (isGroq ? readEnv('GROQ_API_KEY') : undefined))?.trim();
  if (isGroq && !apiKey) {
    throw new RerankError(
      'missing_api_key',
      'No Groq API key found. Pass { apiKey } or set the GROQ_API_KEY environment variable.',
    );
  }
  if (apiKey && !/^[\x20-\x7e]+$/.test(apiKey)) {
    // The error fetch throws for such a header would show the key.
    throw new TypeError("apiKey contains characters that can't be sent in an HTTP header.");
  }
  const fetchImpl = options.fetch ?? globalThis.fetch;
  if (typeof fetchImpl !== 'function') {
    throw new TypeError('No global fetch is available in this runtime. Pass a fetch implementation in options.fetch.');
  }

  const scores = await scoreWithRetries({
    url: `${baseURL}/chat/completions`,
    apiKey,
    model: options.model ?? DEFAULT_MODEL,
    prompt: buildPrompt(query, texts),
    count: texts.length,
    maxRetries,
    signal: options.signal,
    fetchImpl,
  });

  const ranked = documents
    .map((document, index) => ({ index, document, score: scores[index]! }))
    .sort((a, b) => b.score - a.score || a.index - b.index)
    .map((item, position) => ({ ...item, rank: position + 1 }));

  return topN === undefined ? ranked : ranked.slice(0, topN);
}

/** Creates a reranker that reuses the same model, key and provider settings on every call. */
export function createReranker(defaults: RerankerDefaults = {}): Reranker {
  const base = withoutUndefined(defaults);
  return {
    rerank: (query, documents, options = {}) =>
      rerank(query, documents, { ...base, ...withoutUndefined(options) }),
  };
}

export function buildPrompt(query: string, texts: readonly string[]): string {
  const candidates = texts.map((document, id) => ({ id, document }));
  return (
    'Rank the candidate documents by relevance to the query. Return only JSON shaped as ' +
    '{"rankings":[{"id": integer, "score": number}]}. Scores must be from 0 to 100 and each ' +
    'candidate id must appear exactly once.\n' +
    `Query: ${query}\nCandidates: ${JSON.stringify(candidates)}`
  );
}

interface ScoreRequest {
  url: string;
  apiKey: string | undefined;
  model: string;
  prompt: string;
  count: number;
  maxRetries: number;
  signal: AbortSignal | undefined;
  fetchImpl: typeof fetch;
}

async function scoreWithRetries(request: ScoreRequest): Promise<number[]> {
  for (let attempt = 0; ; attempt++) {
    try {
      const content = await requestCompletion(request);
      return parseScores(content, request.count);
    } catch (error) {
      if (request.signal?.aborted || attempt >= request.maxRetries || !isRetryable(error)) {
        throw error;
      }
      await sleep(retryDelay(error, attempt), request.signal);
    }
  }
}

async function requestCompletion({ url, apiKey, model, prompt, signal, fetchImpl }: ScoreRequest): Promise<string> {
  const headers: Record<string, string> = { 'content-type': 'application/json' };
  if (apiKey) {
    headers.authorization = `Bearer ${apiKey}`;
  }

  let response: Response;
  try {
    response = await fetchImpl(url, {
      method: 'POST',
      headers,
      body: JSON.stringify({
        model,
        temperature: 0,
        response_format: { type: 'json_object' },
        messages: [{ role: 'user', content: prompt }],
      }),
      signal,
    });
  } catch (error) {
    if (signal?.aborted) {
      throw error;
    }
    throw new RerankError('provider_error', `Request to ${url} failed: ${describe(error)}`, { cause: error });
  }

  if (!response.ok) {
    const body = await response.text().catch(() => '');
    throw new RerankError(
      'provider_error',
      `The LLM provider returned HTTP ${response.status}${body ? `: ${body.slice(0, ERROR_BODY_PREVIEW_LENGTH)}` : '.'}`,
      { status: response.status, cause: new ProviderResponse(response.status, response.headers, body) },
    );
  }

  let data: unknown;
  try {
    data = await response.json();
  } catch (error) {
    throw new RerankError('invalid_response', 'The LLM provider returned a body that is not JSON.', { cause: error });
  }
  const reply = data as {
    error?: unknown;
    choices?: { error?: unknown; message?: { content?: unknown } }[];
  } | null;
  const choice = reply?.choices?.[0];
  // A provider can fail after sending HTTP 200, leaving a partial message in the first choice.
  const error = [reply?.error, choice?.error].find(hasDetails);
  if (error) {
    const { code } = error as { code?: unknown };
    const status = typeof code === 'number' && Number.isInteger(code) ? code : undefined;
    throw new RerankError(
      'provider_error',
      `The LLM provider reported an error: ${JSON.stringify(error).slice(0, ERROR_BODY_PREVIEW_LENGTH)}`,
      { status, cause: new ProviderResponse(response.status, response.headers, JSON.stringify(data)) },
    );
  }
  const content = choice?.message?.content;
  if (typeof content !== 'string') {
    throw new RerankError('invalid_response', 'The LLM provider returned no message content.', { cause: data });
  }
  return content;
}

/** Tells a real error from an empty one, such as `{}` or `{ message: '', code: null }`. */
function hasDetails(error: unknown): boolean {
  return typeof error === 'object' && error !== null ? Object.values(error).some(Boolean) : Boolean(error);
}

export function parseScores(content: string, count: number): number[] {
  let payload: unknown;
  try {
    payload = JSON.parse(extractJson(content));
  } catch (error) {
    throw new RerankError('invalid_response', 'The model did not return valid JSON.', { cause: error });
  }

  const rankings = (payload as { rankings?: unknown } | null)?.rankings;
  if (!Array.isArray(rankings) || rankings.length !== count) {
    throw new RerankError('invalid_response', 'The model returned an incomplete reranking response.', {
      cause: payload,
    });
  }

  const scores = new Array<number | undefined>(count).fill(undefined);
  for (const ranking of rankings) {
    const id = (ranking as { id?: unknown } | null)?.id;
    if (typeof id !== 'number' || !Number.isInteger(id) || id < 0 || id >= count || scores[id] !== undefined) {
      throw new RerankError('invalid_response', 'The model returned invalid candidate identifiers.', {
        cause: payload,
      });
    }
    const score = (ranking as { score?: unknown }).score;
    if (typeof score !== 'number' || !Number.isFinite(score) || score < 0 || score > 100) {
      throw new RerankError('invalid_response', 'The model returned an invalid relevance score.', {
        cause: payload,
      });
    }
    scores[id] = score;
  }
  return scores as number[];
}

/** HTTP response details for a provider error, attached as `RerankError.cause`. */
export class ProviderResponse {
  constructor(
    readonly status: number,
    readonly headers: Headers,
    readonly body: string,
  ) {}
}

function isRetryable(error: unknown): boolean {
  if (!(error instanceof RerankError)) {
    return false;
  }
  if (error.code === 'invalid_response') {
    return true;
  }
  if (error.code === 'provider_error') {
    return error.status === undefined || error.status === 429 || error.status >= 500;
  }
  return false;
}

function retryDelay(error: unknown, attempt: number): number {
  const cause = error instanceof RerankError ? error.cause : undefined;
  if (cause instanceof ProviderResponse) {
    const retryAfter = Number(cause.headers?.get?.('retry-after'));
    if (Number.isFinite(retryAfter) && retryAfter > 0) {
      return Math.min(retryAfter * 1000, RETRY_MAX_DELAY_MS);
    }
  }
  return Math.min(RETRY_BASE_DELAY_MS * 2 ** attempt, RETRY_MAX_DELAY_MS);
}

function sleep(ms: number, signal: AbortSignal | undefined): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason);
      return;
    }
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal?.reason);
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

function defaultGetText(document: unknown, index: number): string {
  if (typeof document === 'string') {
    return document;
  }
  if (document !== null && typeof document === 'object') {
    const { text, pageContent } = document as { text?: unknown; pageContent?: unknown };
    if (typeof text === 'string') {
      return text;
    }
    if (typeof pageContent === 'string') {
      return pageContent;
    }
  }
  throw new TypeError(
    `The document at index ${index} is not a string and has no string "text" or "pageContent" field. ` +
      'Pass a getText option to tell the reranker which text to read.',
  );
}

/**
 * Removes wrappers some models put around the JSON: a leading `<think>…</think>` reasoning block
 * (Qwen with raw reasoning, DeepSeek-R1 and similar on Ollama) and a markdown code fence.
 */
function extractJson(content: string): string {
  const withoutReasoning = content.replace(/^\s*<think>[\s\S]*?<\/think>/i, '');
  // Matching the whole fence with one pattern takes quadratic time when a model fills its reply with newlines.
  const opening = /^\s*```(?:json)?(\s*)/i.exec(withoutReasoning);
  if (opening?.[1]!.includes('\n')) {
    const fenced = withoutReasoning.slice(opening[0].length).trimEnd();
    if (fenced.endsWith('```')) {
      return fenced.slice(0, -3);
    }
  }
  return withoutReasoning;
}

function parseBaseURL(baseURL: string): URL {
  let url: URL | undefined;
  try {
    url = new URL(baseURL);
  } catch {
    // Reported below.
  }
  if (!url || !['http:', 'https:'].includes(url.protocol) || url.username || url.password) {
    throw new TypeError(
      `baseURL must be an http:// or https:// URL without a username or password, for example ${DEFAULT_BASE_URL}.`,
    );
  }
  return url;
}

function readEnv(name: string): string | undefined {
  return typeof process === 'undefined' ? undefined : process.env?.[name];
}

function describe(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function withoutUndefined<O extends object>(options: O): O {
  return Object.fromEntries(Object.entries(options).filter(([, value]) => value !== undefined)) as O;
}
