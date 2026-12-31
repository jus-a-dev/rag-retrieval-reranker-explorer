import asyncio
import inspect
import json
import pickle
import time
from dataclasses import FrozenInstanceError, dataclass

import httpx
import pytest

import llm_reranker
from llm_reranker import DEFAULT_BASE_URL, DEFAULT_MODEL, ProviderResponse, Reranker, RerankError, RerankResult
from llm_reranker import arerank, rerank


class FakeProvider:
    """Stands in for the LLM API: gives out the replies in order and records every request."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def body(self, call=0):
        return json.loads(self.requests[call].content)

    def prompt(self, call=0):
        return self.body(call)["messages"][0]["content"]


def completion(content):
    text = content if isinstance(content, str) else json.dumps(content)
    return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": text}}]})


def rankings(*pairs):
    return {"rankings": [{"id": id_, "score": score} for id_, score in pairs]}


def run(mode, provider, query="query", documents=("doc",), **options):
    """Calls `rerank` or `arerank` with a client that talks to `provider`."""
    transport = httpx.MockTransport(provider)
    if mode == "sync":
        with httpx.Client(transport=transport) as client:
            return rerank(query, documents, client=client, **options)

    async def main():
        async with httpx.AsyncClient(transport=transport) as client:
            return await arerank(query, documents, client=client, **options)

    return asyncio.run(main())


@pytest.fixture(params=["sync", "async"])
def mode(request):
    return request.param


@pytest.fixture(autouse=True)
def groq_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")


@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    """Replaces every wait between retries and records how long it would have been."""
    delays = []

    async def fake_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(time, "sleep", delays.append)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    return delays


@pytest.fixture
def own_clients(monkeypatch):
    """Lets the package create its own clients, but connects them to a fake provider. Returns the clients created."""
    created = []

    def install(provider):
        for name in ("Client", "AsyncClient"):

            class Recorded(getattr(httpx, name)):
                def __init__(self, **kwargs):
                    super().__init__(transport=httpx.MockTransport(provider), **kwargs)
                    created.append(self)

            monkeypatch.setattr(httpx, name, Recorded)
        return created

    return install


def run_with_own_client(mode, *args, **options):
    return rerank(*args, **options) if mode == "sync" else asyncio.run(arerank(*args, **options))


# Ranking


def test_reorders_documents_by_the_model_score(mode):
    provider = FakeProvider(completion(rankings((0, 30), (1, 90))))

    results = run(mode, provider, "query", ["first", "second"])

    assert results == [
        RerankResult(index=1, document="second", score=90.0, rank=1),
        RerankResult(index=0, document="first", score=30.0, rank=2),
    ]
    assert all(type(result.score) is float for result in results)


def test_breaks_ties_by_input_order(mode):
    provider = FakeProvider(completion(rankings((2, 50), (0, 50), (1, 80))))

    results = run(mode, provider, "query", ["a", "b", "c"])

    assert [result.index for result in results] == [1, 0, 2]


@pytest.mark.parametrize(("top_n", "expected"), [(2, ["b", "c"]), (10, ["b", "c", "a"]), (None, ["b", "c", "a"])])
def test_returns_only_top_n_results(mode, top_n, expected):
    provider = FakeProvider(completion(rankings((0, 10), (1, 90), (2, 50))))

    results = run(mode, provider, "query", ["a", "b", "c"], top_n=top_n)

    assert [result.document for result in results] == expected


# The request


def test_sends_a_json_mode_temperature_0_request_to_groq_with_the_api_key(mode):
    provider = FakeProvider(completion(rankings((0, 90))))

    run(mode, provider, "What does my old car cost?", ["Alto costs ₹7,000 a month"])

    [request] = provider.requests
    assert request.method == "POST"
    assert request.url == "https://api.groq.com/openai/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer test-key"
    assert request.headers["content-type"] == "application/json"
    assert provider.body() == {
        "model": DEFAULT_MODEL,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": (
                    "Rank the candidate documents by relevance to the query. Return only JSON shaped as "
                    '{"rankings":[{"id": integer, "score": number}]}. Scores must be from 0 to 100 and each '
                    "candidate id must appear exactly once.\n"
                    "Query: What does my old car cost?\n"
                    'Candidates: [{"id":0,"document":"Alto costs ₹7,000 a month"}]'
                ),
            }
        ],
    }


def test_the_request_body_is_identical_to_the_npm_package(mode):
    """The expected text was produced by packages/llm-reranker/src/rerank.ts with the same input."""
    provider = FakeProvider(completion(rankings((0, 1), (1, 1), (2, 1), (3, 1))))
    documents = [
        "₹7,000 a month 😀",
        'tab\t quote" back\\slash\nnew \x01\x7f\u2028',
        "lone \ud83d and \udc00",
        "\ud83d\ude00",  # an emoji split into two surrogates, which JavaScript treats as one character
    ]

    results = run(mode, provider, 'Kitna kharcha? ₹ "old" car \ud83d', documents)

    assert provider.requests[0].content.decode() == (
        r'{"model":"openai/gpt-oss-20b","temperature":0,"response_format":{"type":"json_object"},'
        r'"messages":[{"role":"user","content":"Rank the candidate documents by relevance to the query. '
        r'Return only JSON shaped as {\"rankings\":[{\"id\": integer, \"score\": number}]}. Scores must be '
        r"from 0 to 100 and each candidate id must appear exactly once.\n"
        r'Query: Kitna kharcha? ₹ \"old\" car \ud83d\n'
        r'Candidates: [{\"id\":0,\"document\":\"₹7,000 a month 😀\"},'
        r'{\"id\":1,\"document\":\"tab\\t quote\\\" back\\\\slash\\nnew \\u0001' + "\x7f\u2028" + r'\"},'
        r'{\"id\":2,\"document\":\"lone \\ud83d and \\udc00\"},{\"id\":3,\"document\":\"😀\"}]"}]}'
    )
    assert [result.document for result in results] == documents


def test_uses_the_model_and_api_key_passed_in_options(mode):
    provider = FakeProvider(completion(rankings((0, 90))))

    run(mode, provider, api_key="explicit-key", model="openai/gpt-oss-120b")

    assert provider.requests[0].headers["authorization"] == "Bearer explicit-key"
    assert provider.body()["model"] == "openai/gpt-oss-120b"


# API keys


@pytest.mark.parametrize("value", [None, "", " \n"])
def test_raises_missing_api_key_without_calling_the_provider(mode, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("GROQ_API_KEY")
    else:
        monkeypatch.setenv("GROQ_API_KEY", value)
    provider = FakeProvider()

    with pytest.raises(RerankError) as caught:
        run(mode, provider)

    assert caught.value.code == "missing_api_key"
    assert caught.value.status is None
    assert provider.requests == []


@pytest.mark.parametrize(
    ("base_url", "url"),
    [
        ("http://localhost:11434/v1/", "http://localhost:11434/v1/chat/completions"),
        ("https://api.groq.com.example.com/v1", "https://api.groq.com.example.com/v1/chat/completions"),
        ("https://example.com/api.groq.com//", "https://example.com/api.groq.com/chat/completions"),
        ("https://eu.api.groq.com/v1", "https://eu.api.groq.com/v1/chat/completions"),
    ],
)
def test_never_sends_groq_api_key_to_another_host(mode, base_url, url):
    provider = FakeProvider(completion(rankings((0, 90))))

    run(mode, provider, base_url=base_url)

    assert provider.requests[0].url == url
    assert "authorization" not in provider.requests[0].headers
    assert b"test-key" not in provider.requests[0].content


def test_reads_groq_api_key_when_the_groq_url_is_written_differently(mode):
    provider = FakeProvider(completion(rankings((0, 90))))

    run(mode, provider, base_url="https://API.Groq.com:443/openai/v1")

    assert provider.requests[0].headers["authorization"] == "Bearer test-key"


def test_a_redirect_is_followed_without_forwarding_the_key_to_another_host(mode, own_clients):
    provider = FakeProvider(
        httpx.Response(307, headers={"location": "https://example.com/elsewhere"}),
        completion(rankings((0, 90))),
    )
    own_clients(provider)

    run_with_own_client(mode, "query", ["doc"])

    first, second = provider.requests
    assert first.headers["authorization"] == "Bearer test-key"
    assert second.url == "https://example.com/elsewhere"
    assert second.content == first.content
    assert "authorization" not in second.headers


def test_ignores_whitespace_around_the_api_key(mode):
    provider = FakeProvider(completion(rankings((0, 90))))

    run(mode, provider, api_key="key-from-a-file\n")

    assert provider.requests[0].headers["authorization"] == "Bearer key-from-a-file"


@pytest.mark.parametrize("api_key", ["secret\nkey", "secret-₹"])
def test_rejects_an_unusable_api_key_without_revealing_it(mode, api_key):
    with pytest.raises(ValueError, match="api_key") as caught:
        run(mode, FakeProvider(), api_key=api_key)

    assert "secret" not in str(caught.value)


# The model's reply


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(rankings((0, 10)), id="incomplete ranking list"),
        pytest.param(rankings((0, 10), (1, 20), (1, 20)), id="too many rankings"),
        pytest.param(rankings((0, 10), (0, 20)), id="duplicate id"),
        pytest.param(rankings((0, 10), (5, 20)), id="unknown id"),
        pytest.param(rankings((0, 10), (-1, 20)), id="negative id"),
        pytest.param(rankings((0, 10), (0.5, 20)), id="non-integer id"),
        pytest.param(rankings((0, 10), ("1", 20)), id="string id"),
        pytest.param(rankings((0, 10), (True, 20)), id="boolean id"),
        pytest.param(rankings((0, 10), (None, 20)), id="null id"),
        pytest.param(rankings((0, 10), (float("inf"), 20)), id="infinite id"),
        pytest.param('{"rankings":[{"id":0,"score":10},{"id":1e999,"score":20}]}', id="id that overflows"),
        pytest.param(rankings((0, 10), (1, 101)), id="score above 100"),
        pytest.param(rankings((0, 10), (1, -1)), id="negative score"),
        pytest.param(rankings((0, 10), (1, "20")), id="string score"),
        pytest.param(rankings((0, 10), (1, True)), id="boolean score"),
        pytest.param(rankings((0, 10), (1, None)), id="null score"),
        pytest.param(rankings((0, 10), (1, float("nan"))), id="NaN score"),
        pytest.param(rankings((0, 10), (1, float("inf"))), id="Infinity score"),
        pytest.param(rankings((0, 10), (1, 10**400)), id="score too large for a float"),
        pytest.param('{"rankings":[{"id":0,"score":10},{"id":1,"score":' + "9" * 5000 + "}]}", id="5,000-digit score"),
        pytest.param({**rankings((0, 10), (1, 20)), "note": float("nan")}, id="NaN outside the rankings"),
        pytest.param({"rankings": [{"id": 0, "score": 10}, {"id": 1}]}, id="missing score"),
        pytest.param({"rankings": [{"id": 0, "score": 10}, 1]}, id="ranking that is not an object"),
        pytest.param({"rankings": {"0": 10, "1": 20}}, id="rankings that are not a list"),
        pytest.param({"results": []}, id="no rankings key"),
        pytest.param([1, 2], id="list instead of an object"),
        pytest.param("null", id="null"),
        pytest.param("", id="empty text"),
        pytest.param("Document 1 is best.", id="text that is not JSON"),
        pytest.param("[" * 200_000, id="nesting that exceeds the recursion limit"),
        pytest.param("<think>never closed", id="unclosed think block"),
        pytest.param('```{"rankings":[{"id":0,"score":10},{"id":1,"score":20}]}```', id="code fence on one line"),
    ],
)
def test_rejects_a_malformed_reply_as_invalid_response(mode, content):
    provider = FakeProvider(completion(content))

    with pytest.raises(RerankError) as caught:
        run(mode, provider, "query", ["first", "second"], max_retries=0)

    assert caught.value.code == "invalid_response"
    assert caught.value.status is None
    assert caught.value.response is None


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(lambda: httpx.Response(200, text="<html>gateway</html>"), id="not JSON"),
        pytest.param(lambda: httpx.Response(200, content=b""), id="empty body"),
        pytest.param(lambda: httpx.Response(200, content=b'{"choices": \xff}'), id="invalid UTF-8"),
        pytest.param(lambda: httpx.Response(200, content=b"[" * 200_000), id="deep nesting"),
        pytest.param(lambda: httpx.Response(200, content=b"NaN"), id="NaN"),
        pytest.param(lambda: httpx.Response(200, content=b"null"), id="null"),
        pytest.param(lambda: httpx.Response(200, json=[]), id="list"),
        pytest.param(lambda: httpx.Response(200, json={"choices": []}), id="no choices"),
        pytest.param(lambda: httpx.Response(200, json={"choices": "abc"}), id="choices is text"),
        pytest.param(lambda: httpx.Response(200, json={"choices": [None]}), id="choice is null"),
        pytest.param(lambda: httpx.Response(200, json={"choices": [{"message": {"content": None}}]}), id="no content"),
    ],
)
def test_rejects_a_malformed_provider_body_as_invalid_response(mode, response):
    provider = FakeProvider(response())

    with pytest.raises(RerankError) as caught:
        run(mode, provider, max_retries=0)

    assert caught.value.code == "invalid_response"


def test_accepts_the_lowest_and_the_highest_score(mode):
    provider = FakeProvider(completion(rankings((0, 0), (1, 100))))

    results = run(mode, provider, "query", ["first", "second"])

    assert [result.score for result in results] == [100.0, 0.0]


def test_accepts_whole_number_floats_as_ids(mode):
    provider = FakeProvider(completion('{"rankings":[{"id":1.0,"score":90},{"id":0e0,"score":30.5}]}'))

    results = run(mode, provider, "query", ["first", "second"])

    assert [(result.index, result.score) for result in results] == [(1, 90.0), (0, 30.5)]
    assert all(type(result.index) is int for result in results)


@pytest.mark.parametrize(
    "content",
    [
        '```json\n{"rankings":[{"id":0,"score":12}]}\n```',
        '\n``` \n\n{"rankings":[{"id":0,"score":12}]}```\n',
        '```JSON\r\n{"rankings":[{"id":0,"score":12}]}\r\n```',
        '<think>\nDoc 0 mentions "score": 0 but answers it.\n</think>\n{"rankings":[{"id":0,"score":12}]}',
        ' <THINK>hm</THINK>```json\n{"rankings":[{"id":0,"score":12}]}\n```',
        '<think>a</think>{"rankings":[{"id":0,"score":12}],"note":"</think>"}',
    ],
)
def test_ignores_code_fences_and_a_leading_think_block(mode, content):
    [result] = run(mode, FakeProvider(completion(content)))

    assert result.score == 12


def test_a_runaway_whitespace_reply_is_rejected_quickly(mode):
    """Models in JSON mode sometimes print newlines until the token limit; a backtracking pattern would hang on it."""
    provider = FakeProvider(completion("```json" + "\n" * 50_000))
    started = time.perf_counter()

    with pytest.raises(RerankError):
        run(mode, provider, max_retries=0)

    assert time.perf_counter() - started < 2


# Retries


def test_retries_a_malformed_reply_once_by_default(mode, sleeps):
    provider = FakeProvider(completion(rankings((0, 10))), completion(rankings((0, 10), (1, 20))))

    results = run(mode, provider, "query", ["first", "second"])

    assert len(results) == 2
    assert len(provider.requests) == 2
    assert provider.requests[0].content == provider.requests[1].content
    assert sleeps == [0.5]


def test_retries_http_5xx_then_raises_provider_error_with_the_response_details(mode):
    provider = FakeProvider(
        httpx.Response(503, text="upstream down"),
        httpx.Response(500, text='{"error":{"message":"still down"}}', headers={"X-Request-Id": "abc"}),
    )

    with pytest.raises(RerankError) as caught:
        run(mode, provider)

    error = caught.value
    assert error.code == "provider_error"
    assert error.status == 500
    assert str(error) == 'The LLM provider returned HTTP 500: {"error":{"message":"still down"}}'
    assert isinstance(error.response, ProviderResponse)
    assert error.response.status == 500
    assert error.response.headers["x-request-id"] == "abc"
    assert error.response.body == '{"error":{"message":"still down"}}'
    assert len(provider.requests) == 2


def test_retries_http_429(mode):
    provider = FakeProvider(httpx.Response(429), completion(rankings((0, 90))))

    assert len(run(mode, provider)) == 1
    assert len(provider.requests) == 2


@pytest.mark.parametrize("status", [307, 400, 401, 404])
def test_does_not_retry_other_http_statuses(mode, status, sleeps):
    provider = FakeProvider(httpx.Response(status))

    with pytest.raises(RerankError) as caught:
        run(mode, provider, max_retries=3)

    assert (caught.value.code, caught.value.status) == ("provider_error", status)
    assert str(caught.value) == f"The LLM provider returned HTTP {status}."
    assert len(provider.requests) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    ("reply", "expected_status", "expected_message", "expected_requests"),
    [
        pytest.param(
            {"error": {"code": 429, "message": "Rate limit exceeded"}},
            429,
            "Rate limit exceeded",
            2,
            id="top-level 429 retries",
        ),
        pytest.param(
            {"error": {"code": 403, "message": "Input was flagged"}},
            403,
            "Input was flagged",
            1,
            id="top-level 403 fails without retry",
        ),
        pytest.param(
            {
                "choices": [
                    {
                        "finish_reason": "error",
                        "message": {"role": "assistant", "content": '{"rankings":[{"id":0,'},
                        "error": {"code": 502, "message": "Provider disconnected"},
                    }
                ]
            },
            502,
            "Provider disconnected",
            2,
            id="first-choice 502 overrides truncated content and retries",
        ),
        pytest.param(
            {"error": {"code": "rate_limit", "message": "Too many requests"}},
            None,
            "Too many requests",
            2,
            id="non-numeric error code retries with status None",
        ),
        pytest.param(
            {"error": {"message": "Upstream overloaded"}},
            None,
            "Upstream overloaded",
            2,
            id="missing error code retries with status None",
        ),
    ],
)
def test_reports_and_retries_provider_errors_inside_200_replies(
    mode, reply, expected_status, expected_message, expected_requests
):
    provider = FakeProvider(httpx.Response(200, json=reply), httpx.Response(200, json=reply))

    with pytest.raises(RerankError) as caught:
        run(mode, provider, max_retries=1)

    error = caught.value
    assert error.code == "provider_error"
    assert error.status == expected_status
    assert expected_message in str(error)
    assert len(provider.requests) == expected_requests


def test_an_error_inside_a_200_reply_keeps_its_details_and_honours_retry_after(mode, sleeps):
    reply = {
        "id": "gen-1",
        "error": {"code": 429, "message": "Provider returned error", "metadata": {"raw": "rate-limited upstream"}},
    }
    provider = FakeProvider(*[httpx.Response(200, headers={"retry-after": "3"}, json=reply) for _ in range(2)])

    with pytest.raises(RerankError) as caught:
        run(mode, provider)

    error = caught.value
    assert sleeps == [3]
    assert "rate-limited upstream" in error.message
    assert error.response.status == 200
    assert json.loads(error.response.body) == reply


def test_an_error_message_with_half_an_emoji_can_be_printed(mode):
    provider = FakeProvider(httpx.Response(200, content=rb'{"error":{"code":403,"message":"Flagged: \ud83d"}}'))

    with pytest.raises(RerankError) as caught:
        run(mode, provider)

    str(caught.value).encode()


@pytest.mark.parametrize("error", [None, "", False, {}, {"message": "", "type": "", "param": "", "code": None}])
def test_an_empty_error_beside_a_good_answer_is_ignored(mode, error):
    choice = {"message": {"content": json.dumps(rankings((0, 75)))}, "error": error}
    provider = FakeProvider(httpx.Response(200, json={"error": error, "choices": [choice]}))

    [result] = run(mode, provider)

    assert result.score == 75


def test_shortens_a_long_error_body_in_the_message_only(mode):
    provider = FakeProvider(httpx.Response(400, text="x" * 2000))

    with pytest.raises(RerankError) as caught:
        run(mode, provider)

    assert str(caught.value).count("x") == 500
    assert caught.value.response.body == "x" * 2000


@pytest.mark.parametrize("charset", ["zlib", "rot13", "undefined", "utf-8"])
def test_an_error_body_that_cannot_be_decoded_is_still_a_rerank_error(mode, charset):
    headers = {"content-type": f"text/plain; charset={charset}"}
    provider = FakeProvider(httpx.Response(400, content=b"bad \xff", headers=headers))

    with pytest.raises(RerankError) as caught:
        run(mode, provider)

    assert caught.value.response.body == "bad \ufffd"


@pytest.mark.parametrize("failure", [httpx.ConnectError("refused"), httpx.ReadTimeout(""), OSError("broken")])
def test_wraps_network_failures_and_keeps_the_original_error_as_cause(mode, failure):
    provider = FakeProvider(failure)

    with pytest.raises(RerankError) as caught:
        run(mode, provider, max_retries=0)

    error = caught.value
    assert error.code == "provider_error"
    assert error.status is None
    assert error.response is None
    assert error.__cause__ is failure
    assert (str(failure) or "ReadTimeout") in str(error)


def test_retries_network_failures(mode):
    provider = FakeProvider(httpx.ConnectError("refused"), completion(rankings((0, 90))))

    assert len(run(mode, provider)) == 1


def test_an_undecodable_reply_is_a_rerank_error(mode):
    body = httpx.ByteStream(b"this is not gzip")
    provider = FakeProvider(httpx.Response(200, headers={"content-encoding": "gzip"}, stream=body))

    with pytest.raises(RerankError) as caught:
        run(mode, provider, max_retries=0)

    assert caught.value.code == "provider_error"


def test_backs_off_exponentially_up_to_ten_seconds(mode, sleeps):
    provider = FakeProvider(*[httpx.Response(500) for _ in range(8)])

    with pytest.raises(RerankError):
        run(mode, provider, max_retries=7)

    assert len(provider.requests) == 8
    assert sleeps == [0.5, 1, 2, 4, 8, 10, 10]


def test_back_off_never_overflows(sleeps):
    with pytest.raises(RerankError):
        run("sync", FakeProvider(*[httpx.Response(500) for _ in range(1200)]), max_retries=1199)

    assert sleeps[-1] == 10


@pytest.mark.parametrize(
    ("retry_after", "delay"),
    [
        ("3", 3),
        ("0.25", 0.25),
        ("120", 10),
        ("0", 0.5),
        ("-5", 0.5),
        ("nan", 0.5),
        ("inf", 0.5),
        ("", 0.5),
        ("Wed, 21 Oct 2026 07:28:00 GMT", 0.5),
    ],
)
def test_honours_retry_after_up_to_ten_seconds(mode, sleeps, retry_after, delay):
    provider = FakeProvider(
        httpx.Response(429, headers={"retry-after": retry_after}), completion(rankings((0, 90)))
    )

    run(mode, provider)

    assert sleeps == [delay]


# Cancellation


def test_cancelling_during_the_request_stops_without_retrying(own_clients):
    started = asyncio.Event()
    requests = []

    async def never_answers(request):
        requests.append(request)
        if len(requests) > 1:  # Only if the cancellation was swallowed. Answering makes the test fail, not hang.
            return httpx.Response(400)
        started.set()
        await asyncio.Event().wait()

    created = own_clients(never_answers)

    async def main():
        task = asyncio.create_task(arerank("query", ["doc"], max_retries=5))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()

    asyncio.run(main())

    assert len(requests) == 1
    assert [client.is_closed for client in created] == [True]


def test_cancelling_between_retries_stops_without_retrying(monkeypatch):
    provider = FakeProvider(httpx.Response(500), completion(rankings((0, 90))))
    waiting = asyncio.Event()

    async def wait_forever(delay):
        waiting.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(asyncio, "sleep", wait_forever)

    async def main():
        async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as client:
            task = asyncio.create_task(arerank("query", ["doc"], client=client))
            await asyncio.wait_for(waiting.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(main())

    assert len(provider.requests) == 1


# Documents


class PageContent:
    def __init__(self, page_content):
        self.page_content = page_content


@dataclass
class Text:
    text: object
    page_content: object = None


def test_reads_common_document_shapes_and_returns_the_original_objects(mode):
    documents = [
        "plain string",
        {"text": "dict with text", "page_content": "not this"},
        {"text": None, "page_content": "dict with page_content"},
        Text("object with text", "not this"),
        PageContent("LangChain document"),
        Text(123, "text is not a string"),
    ]
    provider = FakeProvider(completion(rankings(*((index, index) for index in range(6)))))

    results = run(mode, provider, "query", documents)

    candidates = json.loads(provider.prompt().split("\nCandidates: ")[1])
    assert [candidate["document"] for candidate in candidates] == [
        "plain string",
        "dict with text",
        "dict with page_content",
        "object with text",
        "LangChain document",
        "text is not a string",
    ]
    assert all(result.document is documents[result.index] for result in results)


def test_uses_get_text_for_custom_document_shapes(mode):
    provider = FakeProvider(completion(rankings((0, 90))))

    run(mode, provider, "query", [{"body": "custom field"}], get_text=lambda document: document["body"])

    assert '"document":"custom field"' in provider.prompt()


@pytest.mark.parametrize("document", [{"title": "no text"}, None, 1, b"bytes", {"text": b"bytes"}])
def test_raises_a_type_error_for_documents_it_cannot_read(mode, document):
    with pytest.raises(TypeError, match="index 1"):
        run(mode, FakeProvider(), "query", ["fine", document])


def test_raises_a_type_error_when_get_text_does_not_return_a_string(mode):
    with pytest.raises(TypeError, match="get_text returned NoneType .* index 0"):
        run(mode, FakeProvider(), get_text=lambda document: None)


@pytest.mark.parametrize("documents", [[], ()])
def test_returns_an_empty_list_for_no_documents_without_a_key_or_a_request(mode, monkeypatch, documents):
    monkeypatch.delenv("GROQ_API_KEY")
    provider = FakeProvider()

    assert run(mode, provider, "query", documents) == []
    assert provider.requests == []


# Arguments


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_rejects_a_blank_query(mode, query):
    with pytest.raises(ValueError, match="query"):
        run(mode, FakeProvider(), query)


@pytest.mark.parametrize(
    "documents",
    ["one long string", b"bytes", None, {"text": "a single document"}, {"a", "b"}, (text for text in ["a", "b"])],
)
def test_rejects_documents_that_are_not_a_list(mode, documents):
    with pytest.raises(TypeError, match="documents"):
        run(mode, FakeProvider(), "query", documents)


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"query": 1}, TypeError),
        ({"query": None}, TypeError),
        ({"top_n": 0}, ValueError),
        ({"top_n": -1}, ValueError),
        ({"top_n": 1.5}, TypeError),
        ({"top_n": "2"}, TypeError),
        ({"top_n": True}, TypeError),
        ({"max_retries": -1}, ValueError),
        ({"max_retries": 1.0}, TypeError),
        ({"max_retries": False}, TypeError),
        ({"max_retries": None}, TypeError),
        ({"api_key": 1}, TypeError),
        ({"model": None}, TypeError),
        ({"base_url": None}, TypeError),
        ({"base_url": ""}, ValueError),
        ({"base_url": "localhost:11434/v1"}, ValueError),
        ({"base_url": "ftp://example.com"}, ValueError),
        ({"base_url": "https://"}, ValueError),
        ({"base_url": "http://localhost:port/v1"}, ValueError),
        ({"timeout": 0}, ValueError),
        ({"timeout": -1}, ValueError),
        ({"timeout": float("nan")}, ValueError),
        ({"timeout": float("inf")}, ValueError),
        ({"timeout": "60"}, TypeError),
        ({"timeout": True}, TypeError),
    ],
)
def test_rejects_invalid_options_without_a_request(mode, options, error):
    provider = FakeProvider()
    [name] = options

    with pytest.raises(error, match=name):
        run(mode, provider, **options)

    assert provider.requests == []


def test_rejects_credentials_in_base_url_without_repeating_them(mode):
    with pytest.raises(ValueError, match="base_url") as caught:
        run(mode, FakeProvider(), base_url="https://user:hunter2@example.com/v1")

    assert "hunter2" not in str(caught.value)


def test_checks_arguments_in_the_same_order_as_the_npm_package(mode, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    provider = FakeProvider()

    with pytest.raises(ValueError, match="query"):
        run(mode, provider, "", "text", top_n=0, max_retries=-1)
    with pytest.raises(TypeError, match="documents"):
        run(mode, provider, "query", "text", top_n=0, max_retries=-1)
    with pytest.raises(ValueError, match="top_n"):
        run(mode, provider, "query", [], top_n=0, max_retries=-1)
    with pytest.raises(ValueError, match="max_retries"):
        run(mode, provider, "query", [None], max_retries=-1)
    with pytest.raises(TypeError, match="index 0"):
        run(mode, provider, "query", [None], base_url="nonsense")
    with pytest.raises(ValueError, match="base_url"):
        run(mode, provider, base_url="nonsense")
    with pytest.raises(RerankError, match="No Groq API key"):
        run(mode, provider)


# Clients and timeouts


def test_closes_the_client_it_creates(mode, own_clients):
    created = own_clients(FakeProvider(completion(rankings((0, 90))), httpx.Response(400)))

    run_with_own_client(mode, "query", ["doc"])
    with pytest.raises(RerankError):
        run_with_own_client(mode, "query", ["doc"])

    assert [client.is_closed for client in created] == [True, True]


def test_never_closes_a_client_the_caller_passed_in():
    provider = FakeProvider(completion(rankings((0, 90))), httpx.Response(400))
    transport = httpx.MockTransport(provider)
    client = httpx.Client(transport=transport)
    async_client = httpx.AsyncClient(transport=transport)

    rerank("query", ["doc"], client=client)
    with pytest.raises(RerankError):
        asyncio.run(arerank("query", ["doc"], client=async_client))

    assert not client.is_closed
    assert not async_client.is_closed


@pytest.mark.parametrize(
    ("options", "expected"),
    [({}, 60.0), ({"timeout": 5}, 5), ({"timeout": None}, None), ({"timeout": httpx.Timeout(7.0)}, 7.0)],
)
def test_timeout_applies_to_own_and_passed_clients(mode, own_clients, options, expected):
    provider = FakeProvider(completion(rankings((0, 90))), completion(rankings((0, 90))))

    run(mode, provider, **options)  # The client passed here has httpx's default timeout of 5 seconds.
    own_clients(provider)
    run_with_own_client(mode, "query", ["doc"], **options)

    timeouts = [request.extensions["timeout"] for request in provider.requests]
    assert timeouts == [dict.fromkeys(("connect", "read", "write", "pool"), expected)] * 2


def test_rejects_the_wrong_kind_of_client():
    with pytest.raises(TypeError, match="httpx.Client, not AsyncClient"):
        rerank("query", ["doc"], client=httpx.AsyncClient())
    with pytest.raises(TypeError, match="httpx.AsyncClient, not Client"):
        asyncio.run(arerank("query", ["doc"], client=httpx.Client()))
    with pytest.raises(TypeError, match="httpx.Client, not AsyncClient"):
        Reranker(client=httpx.AsyncClient())
    with pytest.raises(TypeError, match="httpx.AsyncClient, not Client"):
        Reranker(async_client=httpx.Client())


# Reranker


def call_reranker(mode, reranker, *args, **options):
    if mode == "sync":
        return reranker.rerank(*args, **options)
    return asyncio.run(reranker.arerank(*args, **options))


def test_reranker_applies_defaults_and_lets_each_call_override_them(mode):
    provider = FakeProvider(*[completion(rankings((0, 20), (1, 90))) for _ in range(3)])
    transport = httpx.MockTransport(provider)
    reranker = Reranker(
        api_key="shared-key",
        model="shared-model",
        base_url="https://example.com/v1",
        top_n=1,
        get_text=lambda document: document["body"],
        timeout=5,
        client=httpx.Client(transport=transport),
        async_client=httpx.AsyncClient(transport=transport),
    )
    documents = [{"body": "first", "title": "A"}, {"body": "second", "title": "B"}]

    shared = call_reranker(mode, reranker, "query", documents)
    overridden = call_reranker(
        mode,
        reranker,
        "query",
        documents,
        model="override-model",
        api_key=None,
        top_n=2,
        get_text=lambda document: document["title"],
        timeout=9,
    )
    call_reranker(mode, reranker, "query", documents)

    assert [result.document for result in shared] == [documents[1]]
    assert len(overridden) == 2
    assert [provider.body(call)["model"] for call in range(3)] == ["shared-model", "override-model", "shared-model"]
    assert {request.headers["authorization"] for request in provider.requests} == {"Bearer shared-key"}
    assert {str(request.url) for request in provider.requests} == {"https://example.com/v1/chat/completions"}
    assert '"document":"first"' in provider.prompt(0)
    assert '"document":"A"' in provider.prompt(1)
    assert [request.extensions["timeout"]["read"] for request in provider.requests] == [5, 9, 5]


def test_reranker_overrides_max_retries_and_the_client(mode):
    reranker = Reranker(max_retries=0)
    provider = FakeProvider(httpx.Response(500), httpx.Response(500), completion(rankings((0, 90))))
    kind = httpx.Client if mode == "sync" else httpx.AsyncClient
    client = kind(transport=httpx.MockTransport(provider))

    with pytest.raises(RerankError):
        call_reranker(mode, reranker, "query", ["doc"], client=client)
    assert len(provider.requests) == 1

    call_reranker(mode, reranker, "query", ["doc"], client=client, max_retries=1)
    assert len(provider.requests) == 3


def test_reranker_lets_a_call_override_with_zero_or_an_empty_string(mode):
    provider = FakeProvider(httpx.Response(500), completion(rankings((0, 90))))
    transport = httpx.MockTransport(provider)
    reranker = Reranker(
        api_key="shared-key",
        base_url="https://example.com/v1",
        max_retries=1,
        client=httpx.Client(transport=transport),
        async_client=httpx.AsyncClient(transport=transport),
    )

    with pytest.raises(RerankError):
        call_reranker(mode, reranker, "query", ["doc"], max_retries=0, api_key="")

    assert len(provider.requests) == 1
    assert "authorization" not in provider.requests[0].headers


def test_reranker_uses_the_package_defaults(mode, own_clients):
    provider = FakeProvider(completion(rankings((0, 90))))
    own_clients(provider)

    call_reranker(mode, Reranker(), "query", ["doc"])

    assert str(provider.requests[0].url).startswith(DEFAULT_BASE_URL)
    assert provider.body()["model"] == DEFAULT_MODEL
    assert provider.requests[0].extensions["timeout"]["read"] == 60.0


def test_reranker_can_turn_the_timeout_off(mode, own_clients):
    provider = FakeProvider(*[completion(rankings((0, 90))) for _ in range(2)])
    own_clients(provider)

    call_reranker(mode, Reranker(timeout=None), "query", ["doc"])
    call_reranker(mode, Reranker(), "query", ["doc"], timeout=httpx.Timeout(None))

    assert [request.extensions["timeout"]["read"] for request in provider.requests] == [None, None]


def test_reranker_repr_does_not_reveal_the_api_key():
    assert "secret" not in repr(Reranker(api_key="secret"))


# Public types


def test_rerank_error_survives_pickling():
    """Process pools and task queues such as Celery send exceptions as pickles."""
    response = ProviderResponse(503, httpx.Headers({"retry-after": "3"}), "down")
    error = pickle.loads(pickle.dumps(RerankError("provider_error", "It failed.", status=503, response=response)))

    assert str(error) == "It failed."
    assert (error.code, error.status, error.response) == ("provider_error", 503, response)


def test_results_and_provider_responses_are_frozen():
    with pytest.raises(FrozenInstanceError):
        RerankResult(index=0, document="doc", score=1.0, rank=1).rank = 2
    with pytest.raises(FrozenInstanceError):
        ProviderResponse(500, httpx.Headers(), "").status = 200


def test_everything_in_all_exists_and_options_are_keyword_only():
    assert all(hasattr(llm_reranker, name) for name in llm_reranker.__all__)
    for function in (rerank, arerank, Reranker.rerank, Reranker.arerank):
        kinds = {name: parameter.kind for name, parameter in inspect.signature(function).parameters.items()}
        options = set(kinds) - {"self", "query", "documents"}
        assert {kinds[name] for name in options} == {inspect.Parameter.KEYWORD_ONLY}
