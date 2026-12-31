import asyncio
import time
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

import httpx

from ._core import DEFAULT_BASE_URL, DEFAULT_MODEL, RerankCall, RerankResult, check_client, prepare
from ._errors import RerankError

T = TypeVar("T")


def rerank(
    query: str,
    documents: Sequence[T],
    *,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    top_n: int | None = None,
    get_text: Callable[[T], str] | None = None,
    max_retries: int = 1,
    timeout: float | httpx.Timeout | None = 60.0,
    client: httpx.Client | None = None,
) -> list[RerankResult[T]]:
    """Reorders `documents` by how relevant an LLM judges each one to be for `query`.

    All documents are sent in a single prompt, so pass the candidates from your first-stage retrieval (for example the
    top 10-50 by cosine similarity), not a whole corpus.

    Args:
        query: What the documents are compared with.
        documents: Strings, mappings with a "text" or "page_content" key, or objects with a `text` or `page_content`
            attribute, such as a LangChain `Document`. For anything else, pass `get_text`.
        api_key: API key for the provider. When `base_url` points at Groq (the default), it falls back to the
            `GROQ_API_KEY` environment variable. For any other `base_url` the environment is never read, so a Groq key
            cannot leak to another host.
        model: Chat model used to score the candidates.
        base_url: Base URL of an OpenAI-compatible API.
        top_n: Return only the best `top_n` results. Default: all of them.
        get_text: Returns the text the model should read for a document.
        max_retries: How many times to retry after a network error, a provider error with status 429, 5xx or None, or a malformed model reply.
        timeout: Seconds to wait for the provider to connect or to send more data, an `httpx.Timeout`, or None for no
            limit. It applies to each attempt, and replaces the timeout of a `client` you pass in.
        client: An `httpx.Client` to send the request with, for example to reuse connections or set a proxy. It is
            never closed for you. By default each call opens and closes its own.

    Raises:
        RerankError: The provider could not be reached or its reply could not be used. See `RerankError.code`.
        TypeError, ValueError: An argument is invalid. No request was sent.
    """
    call = prepare(
        query,
        documents,
        api_key=api_key,
        model=model,
        base_url=base_url,
        top_n=top_n,
        get_text=get_text,
        max_retries=max_retries,
        timeout=timeout,
    )
    if call is None:
        return []
    check_client("client", client, httpx.Client)
    if client is not None:
        return _run(call, client)
    with httpx.Client(follow_redirects=True) as own_client:
        return _run(call, own_client)


async def arerank(
    query: str,
    documents: Sequence[T],
    *,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    top_n: int | None = None,
    get_text: Callable[[T], str] | None = None,
    max_retries: int = 1,
    timeout: float | httpx.Timeout | None = 60.0,
    client: httpx.AsyncClient | None = None,
) -> list[RerankResult[T]]:
    """The asyncio version of `rerank`. It takes the same arguments, except that `client` is an `httpx.AsyncClient`.

    Cancelling the task cancels the request, including any wait between retries.
    """
    call = prepare(
        query,
        documents,
        api_key=api_key,
        model=model,
        base_url=base_url,
        top_n=top_n,
        get_text=get_text,
        max_retries=max_retries,
        timeout=timeout,
    )
    if call is None:
        return []
    check_client("client", client, httpx.AsyncClient)
    if client is not None:
        return await _arun(call, client)
    async with httpx.AsyncClient(follow_redirects=True) as own_client:
        return await _arun(call, own_client)


def _run(call: RerankCall[T], client: httpx.Client) -> list[RerankResult[T]]:
    attempt = 0
    while True:
        try:
            return call.results(_post(call, client))
        except RerankError as error:
            delay = call.retry_delay(error, attempt)
            if delay is None:
                raise
        time.sleep(delay)
        attempt += 1


async def _arun(call: RerankCall[T], client: httpx.AsyncClient) -> list[RerankResult[T]]:
    attempt = 0
    while True:
        try:
            return call.results(await _apost(call, client))
        except RerankError as error:
            delay = call.retry_delay(error, attempt)
            if delay is None:
                raise
        await asyncio.sleep(delay)
        attempt += 1


# httpx lets some errors through that are not `httpx.HTTPError`, for example a UnicodeError when the provider redirects
# to a malformed host. So these functions catch every `Exception`, which leaves out cancellation and KeyboardInterrupt.


def _post(call: RerankCall[T], client: httpx.Client) -> httpx.Response:
    try:
        return client.post(call.url, content=call.content, headers=call.headers, timeout=call.timeout)
    except Exception as error:
        raise call.request_error(error) from error


async def _apost(call: RerankCall[T], client: httpx.AsyncClient) -> httpx.Response:
    try:
        return await client.post(call.url, content=call.content, headers=call.headers, timeout=call.timeout)
    except Exception as error:
        raise call.request_error(error) from error


class Reranker:
    """Reuses the same model, key and provider settings on every call.

    It takes the same options as `rerank`. Each call can override them; an option that is left out or None keeps the
    value given here. To lift the time limit for a single call, pass `timeout=httpx.Timeout(None)`.

    `client` is only used by `rerank()` and `async_client` only by `arerank()`. Neither is ever closed for you.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        top_n: int | None = None,
        get_text: Callable[[Any], str] | None = None,
        max_retries: int = 1,
        timeout: float | httpx.Timeout | None = 60.0,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> None:
        check_client("client", client, httpx.Client)
        check_client("async_client", async_client, httpx.AsyncClient)
        self._client = client
        self._async_client = async_client
        self._defaults: dict[str, Any] = {
            "api_key": api_key,
            "model": model,
            "base_url": base_url,
            "top_n": top_n,
            "get_text": get_text,
            "max_retries": max_retries,
            "timeout": timeout,
        }

    def rerank(
        self,
        query: str,
        documents: Sequence[T],
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        top_n: int | None = None,
        get_text: Callable[[T], str] | None = None,
        max_retries: int | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: httpx.Client | None = None,
    ) -> list[RerankResult[T]]:
        """Calls `rerank` with this reranker's settings."""
        options = self._options(
            api_key=api_key,
            model=model,
            base_url=base_url,
            top_n=top_n,
            get_text=get_text,
            max_retries=max_retries,
            timeout=timeout,
        )
        return rerank(query, documents, client=self._client if client is None else client, **options)

    async def arerank(
        self,
        query: str,
        documents: Sequence[T],
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        top_n: int | None = None,
        get_text: Callable[[T], str] | None = None,
        max_retries: int | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> list[RerankResult[T]]:
        """Calls `arerank` with this reranker's settings."""
        options = self._options(
            api_key=api_key,
            model=model,
            base_url=base_url,
            top_n=top_n,
            get_text=get_text,
            max_retries=max_retries,
            timeout=timeout,
        )
        return await arerank(query, documents, client=self._async_client if client is None else client, **options)

    def _options(self, **overrides: object) -> dict[str, Any]:
        return self._defaults | {name: value for name, value in overrides.items() if value is not None}
