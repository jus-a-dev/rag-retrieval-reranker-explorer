"""Everything `rerank` and `arerank` have in common: checking arguments, building the request, checking the model's
reply and deciding when to retry. Nothing in this module does any I/O.

The prompt and the checks must match `packages/llm-reranker/src/rerank.ts`.
"""

import json
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generic, NoReturn, TypeVar

import httpx

from ._errors import ProviderResponse, RerankError

T = TypeVar("T")

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-20b"

GROQ_HOST = b"api.groq.com"
RETRY_BASE_DELAY = 0.5
RETRY_MAX_DELAY = 10.0
ERROR_BODY_PREVIEW_LENGTH = 500


@dataclass(frozen=True)
class RerankResult(Generic[T]):
    """One of the documents you passed in, with its score and new position."""

    index: int
    """Position of the document in the list you passed in (0-based)."""
    document: T
    """The document you passed in, unchanged."""
    score: float
    """Relevance score from 0 to 100 assigned by the model."""
    rank: int
    """Position after reranking (1-based)."""


@dataclass(frozen=True)
class RerankCall(Generic[T]):
    """One validated call to `rerank` or `arerank`: the request to send and how to handle the reply."""

    documents: list[T]
    top_n: int | None
    max_retries: int
    url: str
    headers: httpx.Headers  # Unlike a dict, its repr hides the API key.
    content: bytes
    timeout: float | httpx.Timeout | None

    def results(self, response: httpx.Response) -> list[RerankResult[T]]:
        scores = parse_scores(read_completion(response), len(self.documents))
        best_first = sorted(range(len(scores)), key=lambda index: -scores[index])  # Stable, so ties keep input order.
        return [
            RerankResult(index=index, document=self.documents[index], score=scores[index], rank=rank)
            for rank, index in enumerate(best_first[: self.top_n], start=1)
        ]

    def request_error(self, error: Exception) -> RerankError:
        # Some httpx errors, such as timeouts, can have an empty message.
        return RerankError("provider_error", f"Request to {self.url} failed: {str(error) or type(error).__name__}")

    def retry_delay(self, error: RerankError, attempt: int) -> float | None:
        """Seconds to wait before the next attempt, or None if `error` is final. The first attempt is number 0."""
        if attempt >= self.max_retries or not is_retryable(error):
            return None
        if error.response is not None:
            try:
                retry_after = float(error.response.headers.get("retry-after", ""))
            except ValueError:
                retry_after = 0
            if 0 < retry_after < math.inf:
                return min(retry_after, RETRY_MAX_DELAY)
        return min(RETRY_BASE_DELAY * 2 ** min(attempt, 10), RETRY_MAX_DELAY)  # A huge power would overflow a float.


def prepare(
    query: str,
    documents: Sequence[T],
    *,
    api_key: str | None,
    model: str,
    base_url: str,
    top_n: int | None,
    get_text: Callable[[T], str] | None,
    max_retries: int,
    timeout: float | httpx.Timeout | None,
) -> RerankCall[T] | None:
    """Checks the arguments and builds the request. Returns None if there are no documents to rerank."""
    check_str("query", query)
    if not query.strip():
        raise ValueError("query must not be blank.")
    # A string is a sequence too, but passing one here is always a mistake.
    if not isinstance(documents, Sequence) or isinstance(documents, (str, bytes, bytearray)):
        raise TypeError(f"documents must be a list or another sequence, not {type(documents).__name__}.")
    if top_n is not None:
        check_int("top_n", top_n, minimum=1)
    check_int("max_retries", max_retries, minimum=0)

    documents = list(documents)
    texts = [read_text(document, index, get_text) for index, document in enumerate(documents)]
    if not texts:
        return None

    check_str("model", model)
    check_timeout(timeout)
    url, is_groq = completions_url(base_url)
    headers = {"content-type": "application/json"}
    key = read_api_key(api_key, is_groq)
    if key:
        headers["authorization"] = f"Bearer {key}"
    body = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": build_prompt(query, texts)}],
    }
    return RerankCall(
        documents=documents,
        top_n=top_n,
        max_retries=max_retries,
        url=url,
        headers=httpx.Headers(headers),
        content=to_json(body).encode(),
        timeout=timeout,
    )


def check_str(name: str, value: object) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, not {type(value).__name__}.")


def check_int(name: str, value: object, minimum: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")


def check_timeout(timeout: object) -> None:
    if timeout is None or isinstance(timeout, httpx.Timeout):
        return
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool):
        raise TypeError(f"timeout must be a number of seconds, an httpx.Timeout or None, not {type(timeout).__name__}.")
    if not 0 < timeout < math.inf:
        raise ValueError("timeout must be a positive number of seconds. Use None to wait without a limit.")


def check_client(name: str, client: object, expected: type[httpx.Client] | type[httpx.AsyncClient]) -> None:
    if client is not None and not isinstance(client, expected):
        raise TypeError(f"{name} must be an httpx.{expected.__name__}, not {type(client).__name__}.")


def read_text(document: T, index: int, get_text: Callable[[T], str] | None) -> str:
    if get_text is not None:
        text = get_text(document)
        if not isinstance(text, str):
            raise TypeError(
                f"get_text returned {type(text).__name__} for the document at index {index}; expected a string."
            )
        return text
    if isinstance(document, str):
        return document
    for name in ("text", "page_content"):
        value = document.get(name) if isinstance(document, Mapping) else getattr(document, name, None)
        if isinstance(value, str):
            return value
    raise TypeError(
        f'The document at index {index} is not a string and has no string "text" or "page_content" key or attribute. '
        "Pass get_text to tell the reranker which text to read."
    )


def completions_url(base_url: str) -> tuple[str, bool]:
    """Returns the URL to call and whether it belongs to Groq."""
    check_str("base_url", base_url)
    base_url = base_url.rstrip("/")
    # The same parser picks the host that httpx connects to, so the two can't disagree about which host is Groq's.
    try:
        url = httpx.URL(base_url)
    except (httpx.InvalidURL, UnicodeError) as error:
        raise ValueError(f"base_url is not a valid URL: {error}") from error
    if url.scheme not in ("http", "https") or not url.raw_host or url.userinfo:
        raise ValueError(
            "base_url must be an http:// or https:// URL without a username or password, "
            f"for example {DEFAULT_BASE_URL}."
        )
    return f"{base_url}/chat/completions", url.raw_host == GROQ_HOST


def read_api_key(api_key: str | None, is_groq: bool) -> str:
    """Falls back to `GROQ_API_KEY` for Groq only, so that a Groq key is never sent to another host."""
    if api_key is None:
        api_key = os.environ.get("GROQ_API_KEY", "") if is_groq else ""
    check_str("api_key", api_key)
    key = api_key.strip()
    if is_groq and not key:
        raise RerankError(
            "missing_api_key",
            "No Groq API key found. Pass api_key or set the GROQ_API_KEY environment variable.",
        )
    if not (key.isascii() and key.isprintable()):
        # The error httpx raises for such a header would show the key.
        raise ValueError("api_key contains characters that can't be sent in an HTTP header.")
    return key


def build_prompt(query: str, texts: Sequence[str]) -> str:
    candidates = [{"id": index, "document": text} for index, text in enumerate(texts)]
    return (
        "Rank the candidate documents by relevance to the query. Return only JSON shaped as "
        '{"rankings":[{"id": integer, "score": number}]}. Scores must be from 0 to 100 and each '
        "candidate id must appear exactly once.\n"
        f"Query: {query}\nCandidates: {to_json(candidates)}"
    )


def to_json(value: object) -> str:
    """Writes `value` exactly as JavaScript's `JSON.stringify` does."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    # Badly extracted PDFs can contain lone surrogates, which can't be encoded as UTF-8. JavaScript joins surrogates
    # that form a pair and escapes the rest.
    text = text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "surrogatepass")
    return re.sub("[\ud800-\udfff]", lambda match: f"\\u{ord(match[0]):04x}", text)


def parse_json(text: str) -> Any:
    """Reads `text` as strictly as JavaScript's `JSON.parse`. Raises only ValueError.

    Every number becomes a float, as in JavaScript. That also tells numbers apart from booleans, which are integers in
    Python, and avoids the error Python raises for integers with thousands of digits.
    """
    try:
        return json.loads(text, parse_int=float, parse_constant=reject_constant)
    except RecursionError as error:
        raise ValueError("The JSON is nested too deeply.") from error


def reject_constant(name: str) -> NoReturn:
    raise ValueError(f"{name} is not valid JSON.")


def read_completion(response: httpx.Response) -> str:
    """Returns the text the model wrote."""
    # `response.text` trusts the charset the server names, and some names make it raise.
    body = response.content.decode("utf-8-sig", errors="replace")
    if not response.is_success:
        status = response.status_code
        raise RerankError(
            "provider_error",
            f"The LLM provider returned HTTP {status}" + (f": {body[:ERROR_BODY_PREVIEW_LENGTH]}" if body else "."),
            status=status,
            response=ProviderResponse(status, response.headers, body),
        )
    try:
        data = parse_json(body)
    except ValueError as error:
        raise RerankError("invalid_response", "The LLM provider returned a body that is not JSON.") from error
    reply_error = _reply_error(data)
    if reply_error is not None:
        raise _provider_error_from_reply(reply_error, ProviderResponse(response.status_code, response.headers, body))
    try:
        content = data["choices"][0]["message"]["content"]
    except (LookupError, TypeError):
        content = None
    if not isinstance(content, str):
        raise RerankError("invalid_response", "The LLM provider returned no message content.")
    return content


def _reply_error(data: object) -> object | None:
    """Finds an error that the provider reported inside a successful reply."""
    if not isinstance(data, dict):
        return None
    choices = data.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices else None
    errors: list[object] = [data.get("error"), choice.get("error") if isinstance(choice, dict) else None]
    return next(filter(_has_details, errors), None)


def _has_details(error: object) -> bool:
    """Tells a real error from an empty one, such as `{}` or `{"message": "", "code": null}`."""
    values = error.values() if isinstance(error, dict) else [error]
    return any(value not in (None, "", 0, []) for value in values)


def _provider_error_from_reply(error: object, response: ProviderResponse) -> RerankError:
    status = None
    if isinstance(error, dict):
        code: object = error.get("code")
        if isinstance(code, float) and math.isfinite(code) and code.is_integer():
            status = int(code)
            error = {**error, "code": status}  # So that the message says 429 and not 429.0.
    return RerankError(
        "provider_error",
        f"The LLM provider reported an error: {to_json(error)[:ERROR_BODY_PREVIEW_LENGTH]}",
        status=status,
        response=response,
    )


def parse_scores(content: str, count: int) -> list[float]:
    """Returns the score of each candidate, in input order."""
    try:
        payload = parse_json(extract_json(content))
    except ValueError as error:
        raise RerankError("invalid_response", "The model did not return valid JSON.") from error

    rankings = payload.get("rankings") if isinstance(payload, dict) else None
    if not isinstance(rankings, list) or len(rankings) != count:
        raise RerankError("invalid_response", "The model returned an incomplete reranking response.")

    scores: dict[int, float] = {}
    for ranking in rankings:
        id_, score = (ranking.get("id"), ranking.get("score")) if isinstance(ranking, dict) else (None, None)
        if not isinstance(id_, float) or not id_.is_integer() or not 0 <= id_ < count or id_ in scores:
            raise RerankError("invalid_response", "The model returned invalid candidate identifiers.")
        if not isinstance(score, float) or not 0 <= score <= 100:
            raise RerankError("invalid_response", "The model returned an invalid relevance score.")
        scores[int(id_)] = score
    return [scores[index] for index in range(count)]


def extract_json(content: str) -> str:
    """Removes wrappers some models put around the JSON: a leading `<think>` block and a markdown code fence."""
    think = re.match(r"\s*<think>.*?</think>", content, re.IGNORECASE | re.DOTALL)
    if think:
        content = content[think.end() :]
    # Matching the whole fence with one pattern takes quadratic time when a model fills its reply with newlines, which
    # would block the event loop. So only the opening is matched here.
    opening = re.match(r"\s*```(?:json)?(\s*)", content, re.IGNORECASE)
    if opening and "\n" in opening[1]:
        fenced = content[opening.end() :].rstrip()
        if fenced.endswith("```"):
            return fenced[:-3]
    return content


def is_retryable(error: RerankError) -> bool:
    if error.code == "provider_error":
        return error.status is None or error.status == 429 or error.status >= 500
    return error.code == "invalid_response"
