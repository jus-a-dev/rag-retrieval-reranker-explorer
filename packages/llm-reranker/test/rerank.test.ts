import { inspect } from 'node:util';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { createReranker, DEFAULT_MODEL, ProviderResponse, rerank, RerankError } from '../src/index.js';

type Reply = Response | Error;

function completion(content: unknown): Response {
  const text = typeof content === 'string' ? content : JSON.stringify(content);
  return Response.json({ choices: [{ message: { role: 'assistant', content: text } }] });
}

function rankings(...pairs: [id: unknown, score: unknown][]) {
  return { rankings: pairs.map(([id, score]) => ({ id, score })) };
}

function fakeFetch(...replies: Reply[]) {
  return vi.fn(async (_url: string | URL | Request, _init?: RequestInit): Promise<Response> => {
    const next = replies.shift();
    if (!next) throw new Error('fakeFetch ran out of replies');
    if (next instanceof Error) throw next;
    return next;
  });
}

function sentBody(fetchMock: ReturnType<typeof fakeFetch>, call = 0) {
  return JSON.parse(String(fetchMock.mock.calls[call]![1]!.body));
}

beforeEach(() => {
  vi.stubEnv('GROQ_API_KEY', 'test-key');
});

afterEach(() => {
  vi.unstubAllEnvs();
  vi.useRealTimers();
});

describe('rerank', () => {
  it('reorders documents by the model score', async () => {
    const fetch = fakeFetch(completion(rankings([0, 30], [1, 90])));

    const results = await rerank('query', ['first', 'second'], { fetch });

    expect(results).toEqual([
      { index: 1, document: 'second', score: 90, rank: 1 },
      { index: 0, document: 'first', score: 30, rank: 2 },
    ]);
  });

  it('breaks ties by input order', async () => {
    const fetch = fakeFetch(completion(rankings([2, 50], [0, 50], [1, 80])));

    const results = await rerank('query', ['a', 'b', 'c'], { fetch });

    expect(results.map((result) => result.index)).toEqual([1, 0, 2]);
  });

  it('sends a JSON-mode, temperature 0 request to Groq with the API key', async () => {
    const fetch = fakeFetch(completion(rankings([0, 90])));

    await rerank('What does my old car cost?', ['Alto costs ₹7,000 a month'], { fetch });

    const [url, init] = fetch.mock.calls[0]!;
    expect(url).toBe('https://api.groq.com/openai/v1/chat/completions');
    expect(init!.method).toBe('POST');
    expect(init!.headers).toMatchObject({ authorization: 'Bearer test-key' });
    const body = sentBody(fetch);
    expect(body).toMatchObject({
      model: DEFAULT_MODEL,
      temperature: 0,
      response_format: { type: 'json_object' },
    });
    expect(body.messages[0].content).toContain('Query: What does my old car cost?');
    expect(body.messages[0].content).toContain('[{"id":0,"document":"Alto costs ₹7,000 a month"}]');
  });

  it('uses the model and API key passed in options', async () => {
    const fetch = fakeFetch(completion(rankings([0, 90])));

    await rerank('query', ['doc'], { fetch, apiKey: 'explicit-key', model: 'openai/gpt-oss-120b' });

    expect(fetch.mock.calls[0]![1]!.headers).toMatchObject({ authorization: 'Bearer explicit-key' });
    expect(sentBody(fetch).model).toBe('openai/gpt-oss-120b');
  });

  it('throws missing_api_key without calling the provider', async () => {
    vi.stubEnv('GROQ_API_KEY', '');
    const fetch = fakeFetch();

    await expect(rerank('query', ['doc'], { fetch })).rejects.toMatchObject({
      name: 'RerankError',
      code: 'missing_api_key',
    });
    expect(fetch).not.toHaveBeenCalled();
  });

  it('never sends GROQ_API_KEY to a non-Groq baseURL', async () => {
    const fetch = fakeFetch(completion(rankings([0, 90])));

    await rerank('query', ['doc'], { fetch, baseURL: 'http://localhost:11434/v1/' });

    const [url, init] = fetch.mock.calls[0]!;
    expect(url).toBe('http://localhost:11434/v1/chat/completions');
    expect(init!.headers).not.toHaveProperty('authorization');
  });

  it.each([
    ['a line break', 'gsk_first\nsecond'],
    ['a carriage return and line break', 'gsk_first\r\nsecond'],
    ['a null character', 'gsk_first\0second'],
    ['a curly quote', 'gsk_first\u2019second'],
  ])('rejects an API key containing %s without showing it', async (_label, apiKey) => {
    const fetch = fakeFetch();

    const error = await rerank('query', ['doc'], { fetch, apiKey }).catch((reason: unknown) => reason);

    expect(error).toBeInstanceOf(TypeError);
    expect(inspect(error)).not.toMatch(/gsk_|second/);
    expect(fetch).not.toHaveBeenCalled();
  });

  it('removes whitespace around the API key', async () => {
    vi.stubEnv('GROQ_API_KEY', ' env-key\n');
    const fetch = fakeFetch(completion(rankings([0, 90])), completion(rankings([0, 90])));

    await rerank('query', ['doc'], { fetch });
    await rerank('query', ['doc'], { fetch, apiKey: '\tmy-key\r\n' });

    expect(fetch.mock.calls[0]![1]!.headers).toMatchObject({ authorization: 'Bearer env-key' });
    expect(fetch.mock.calls[1]![1]!.headers).toMatchObject({ authorization: 'Bearer my-key' });
  });

  it('treats a blank API key as missing', async () => {
    const fetch = fakeFetch();

    await expect(rerank('query', ['doc'], { fetch, apiKey: ' \n' })).rejects.toMatchObject({ code: 'missing_api_key' });
    expect(fetch).not.toHaveBeenCalled();
  });

  it.each([
    ['ftp://api.groq.com/openai/v1'],
    ['localhost:11434/v1'],
    ['api.groq.com/openai/v1'],
    ['https://user:hunter2@example.com/v1'],
    [''],
  ])('rejects the baseURL %j before sending anything', async (baseURL) => {
    const fetch = fakeFetch();

    const error = await rerank('query', ['doc'], { fetch, baseURL }).catch((reason: unknown) => reason);

    expect(error).toBeInstanceOf(TypeError);
    expect((error as TypeError).message).toMatch(/^baseURL must be an http/);
    expect(inspect(error)).not.toContain('hunter2');
    expect(fetch).not.toHaveBeenCalled();
  });

  it.each([
    ['an incomplete ranking list', rankings([0, 10])],
    ['a duplicate id', rankings([0, 10], [0, 20])],
    ['an unknown id', rankings([0, 10], [5, 20])],
    ['a non-integer id', rankings([0, 10], [0.5, 20])],
    ['a string id', rankings([0, 10], ['1', 20])],
    ['a score above 100', rankings([0, 10], [1, 101])],
    ['a negative score', rankings([0, 10], [1, -1])],
    ['a string score', rankings([0, 10], [1, '20'])],
    ['a boolean score', rankings([0, 10], [1, true])],
    ['no rankings key', { results: [] }],
    ['text that is not JSON', 'Document 1 is best.'],
  ])('rejects %s as invalid_response', async (_label, content) => {
    const fetch = fakeFetch(completion(content));

    await expect(rerank('query', ['first', 'second'], { fetch, maxRetries: 0 })).rejects.toMatchObject({
      code: 'invalid_response',
    });
  });

  it('accepts JSON wrapped in a markdown code fence', async () => {
    const fetch = fakeFetch(completion('```json\n{"rankings":[{"id":0,"score":12}]}\n```'));

    const [result] = await rerank('query', ['doc'], { fetch });

    expect(result!.score).toBe(12);
  });

  it('rejects an unclosed code fence full of newlines quickly', async () => {
    const fetch = fakeFetch(completion('```json' + '\n'.repeat(500_000) + 'x'));
    const start = performance.now();

    await expect(rerank('query', ['doc'], { fetch, maxRetries: 0 })).rejects.toMatchObject({ code: 'invalid_response' });

    // The time used to grow with the square of the length: over a minute for this reply.
    expect(performance.now() - start).toBeLessThan(2_000);
  });

  it('ignores a leading <think> reasoning block', async () => {
    const fetch = fakeFetch(
      completion('<think>\nDoc 0 mentions "score": 0 but answers it.\n</think>\n{"rankings":[{"id":0,"score":88}]}'),
    );

    const [result] = await rerank('query', ['doc'], { fetch });

    expect(result!.score).toBe(88);
  });

  it('retries a malformed reply once by default', async () => {
    vi.useFakeTimers();
    const fetch = fakeFetch(completion(rankings([0, 10])), completion(rankings([0, 10], [1, 20])));

    const promise = rerank('query', ['first', 'second'], { fetch });
    const assertion = expect(promise).resolves.toHaveLength(2);
    await vi.runAllTimersAsync();
    await assertion;

    expect(fetch).toHaveBeenCalledTimes(2);
  });

  it('retries HTTP 5xx, then throws provider_error with the response details', async () => {
    vi.useFakeTimers();
    const fetch = fakeFetch(
      new Response('upstream down', { status: 503 }),
      new Response('{"error":{"message":"still down"}}', { status: 500 }),
    );

    const promise = rerank('query', ['doc'], { fetch });
    const assertion = expect(promise).rejects.toSatisfy((error: unknown) => {
      expect(error).toBeInstanceOf(RerankError);
      const rerankError = error as RerankError;
      expect(rerankError.code).toBe('provider_error');
      expect(rerankError.status).toBe(500);
      expect(rerankError.message).toContain('still down');
      expect(rerankError.cause).toBeInstanceOf(ProviderResponse);
      expect((rerankError.cause as ProviderResponse).body).toContain('still down');
      return true;
    });
    await vi.runAllTimersAsync();
    await assertion;

    expect(fetch).toHaveBeenCalledTimes(2);
  });

  it.each([
    { error: { code: 429, message: 'Rate limit exceeded' }, status: 429, requests: 2 },
    { error: { code: 403, message: 'Input was flagged' }, status: 403, requests: 1 },
    { error: { message: 'No status' }, status: undefined, requests: 2 },
    { error: { code: 'blocked', message: 'Text code' }, status: undefined, requests: 2 },
  ])('reports errors in HTTP 200 replies ($error.message)', async ({ error, status, requests }) => {
    vi.useFakeTimers();
    const fetch = fakeFetch(Response.json({ error }), Response.json({ error }));
    const assertion = expect(rerank('query', ['doc'], { fetch })).rejects.toMatchObject({
      code: 'provider_error',
      status,
      message: expect.stringContaining(error.message),
    });
    await Promise.all([assertion, vi.runAllTimersAsync()]);
    expect(fetch).toHaveBeenCalledTimes(requests);
  });

  it('reports the first choice error before trying to parse truncated content', async () => {
    vi.useFakeTimers();
    const reply = {
      error: null,
      choices: [{
        finish_reason: 'error',
        message: { content: '{"rankings":[' },
        error: { code: 502, message: 'Provider disconnected' },
      }],
    };
    const fetch = fakeFetch(Response.json(reply), Response.json(reply));
    const assertion = expect(rerank('query', ['doc'], { fetch })).rejects.toMatchObject({
      code: 'provider_error',
      status: 502,
      message: expect.stringContaining('Provider disconnected'),
    });
    await Promise.all([assertion, vi.runAllTimersAsync()]);
    expect(fetch).toHaveBeenCalledTimes(2);
  });

  it('honours Retry-After on a rate limit in an otherwise successful response', async () => {
    vi.useFakeTimers();
    const fetch = fakeFetch(
      Response.json({ error: { code: 429, message: 'Slow down' } }, { headers: { 'retry-after': '2' } }),
      completion(rankings([0, 80])),
    );
    const pending = rerank('query', ['doc'], { fetch });
    await vi.advanceTimersByTimeAsync(1999);
    expect(fetch).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    expect((await pending)[0]?.score).toBe(80);
    expect(fetch).toHaveBeenCalledTimes(2);
  });

  it('shows the details of an error in an HTTP 200 reply', async () => {
    const error = { code: 429, message: 'Provider returned error', metadata: { raw: 'rate-limited upstream' } };
    const fetch = fakeFetch(Response.json({ error }));
    await expect(rerank('query', ['doc'], { fetch, maxRetries: 0 })).rejects.toThrow('rate-limited upstream');
  });

  it('retries when a custom fetch returns an error without headers', async () => {
    vi.useFakeTimers();
    const reply = { ok: true, status: 200, json: async () => ({ error: { code: 429, message: 'Slow down' } }) };
    const fetch = fakeFetch(reply as unknown as Response, completion(rankings([0, 80])));
    const pending = rerank('query', ['doc'], { fetch });
    await vi.runAllTimersAsync();
    expect((await pending)[0]?.score).toBe(80);
  });

  it.each([
    null, '', false, {}, { message: '', type: '', param: '', code: null },
  ])('ignores an empty error (%j) beside a good answer', async (error) => {
    const fetch = fakeFetch(Response.json({
      error,
      choices: [{ error, message: { content: JSON.stringify(rankings([0, 80])) } }],
    }));
    const results = await rerank('query', ['doc'], { fetch });
    expect(results[0]?.score).toBe(80);
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it('checks the first choice when the top-level error is empty', async () => {
    const fetch = fakeFetch(Response.json({
      error: {},
      choices: [{ finish_reason: 'error', error: { code: 403, message: 'Blocked' } }],
    }));
    await expect(rerank('query', ['doc'], { fetch })).rejects.toMatchObject({
      code: 'provider_error',
      status: 403,
      message: expect.stringContaining('Blocked'),
    });
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it('does not retry client errors such as HTTP 401', async () => {
    const fetch = fakeFetch(new Response('{"error":{"message":"Invalid API Key"}}', { status: 401 }));

    await expect(rerank('query', ['doc'], { fetch })).rejects.toMatchObject({
      code: 'provider_error',
      status: 401,
    });
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it('wraps network failures and keeps the original error as cause', async () => {
    const networkError = new TypeError('fetch failed');
    const fetch = fakeFetch(networkError);

    await expect(rerank('query', ['doc'], { fetch, maxRetries: 0 })).rejects.toMatchObject({
      code: 'provider_error',
      cause: networkError,
    });
  });

  it('stops without retrying when the signal is aborted', async () => {
    const controller = new AbortController();
    const abortError = new DOMException('The operation was aborted.', 'AbortError');
    const fetch = vi.fn(async () => {
      controller.abort(abortError);
      throw abortError;
    });

    await expect(rerank('query', ['doc'], { fetch, signal: controller.signal })).rejects.toBe(abortError);
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it('returns only topN results', async () => {
    const fetch = fakeFetch(completion(rankings([0, 10], [1, 90], [2, 50])));

    const results = await rerank('query', ['a', 'b', 'c'], { fetch, topN: 2 });

    expect(results.map((result) => result.document)).toEqual(['b', 'c']);
  });

  it('reads text and pageContent fields and returns the original objects', async () => {
    const fetch = fakeFetch(completion(rankings([0, 10], [1, 90])));
    const documents = [
      { text: 'plain object', id: 'a' },
      { pageContent: 'LangChain document', metadata: { source: 'b.md' } },
    ];

    const results = await rerank('query', documents, { fetch });

    expect(sentBody(fetch).messages[0].content).toContain('"document":"LangChain document"');
    expect(results[0]!.document).toBe(documents[1]);
  });

  it('uses getText for custom document shapes', async () => {
    const fetch = fakeFetch(completion(rankings([0, 90])));

    await rerank('query', [{ body: 'custom field' }], { fetch, getText: (document) => document.body });

    expect(sentBody(fetch).messages[0].content).toContain('"document":"custom field"');
  });

  it('throws a TypeError for documents it cannot read', async () => {
    await expect(rerank('query', [{ title: 'no text' }], { fetch: fakeFetch() })).rejects.toThrow(TypeError);
  });

  it('returns an empty array for no documents without calling the provider', async () => {
    vi.stubEnv('GROQ_API_KEY', '');
    const fetch = fakeFetch();

    await expect(rerank('query', [], { fetch })).resolves.toEqual([]);
    expect(fetch).not.toHaveBeenCalled();
  });

  it.each([[''], ['   ']])('rejects a blank query %j', async (query) => {
    await expect(rerank(query, ['doc'], { fetch: fakeFetch() })).rejects.toThrow(TypeError);
  });

  it.each([[0], [1.5]])('rejects topN %j', async (topN) => {
    await expect(rerank('query', ['doc'], { fetch: fakeFetch(), topN })).rejects.toThrow(TypeError);
  });
});

describe('createReranker', () => {
  it('applies shared defaults and lets each call override them', async () => {
    const fetch = fakeFetch(completion(rankings([0, 90])), completion(rankings([0, 90])));
    const reranker = createReranker({ fetch, apiKey: 'shared-key', model: 'shared-model' });

    await reranker.rerank('query', ['doc']);
    await reranker.rerank('query', ['doc'], { model: 'override-model', apiKey: undefined });

    expect(sentBody(fetch, 0).model).toBe('shared-model');
    expect(sentBody(fetch, 1).model).toBe('override-model');
    expect(fetch.mock.calls[1]![1]!.headers).toMatchObject({ authorization: 'Bearer shared-key' });
  });
});
