from dataclasses import dataclass
from typing import Literal

import httpx

RerankErrorCode = Literal["missing_api_key", "provider_error", "invalid_response"]


@dataclass(frozen=True)
class ProviderResponse:
    """HTTP response details for a provider error."""

    status: int
    headers: httpx.Headers
    body: str


class RerankError(Exception):
    """Raised when documents could not be reranked. `code` says why:

    - `missing_api_key`: no API key was passed and `GROQ_API_KEY` is not set.
    - `provider_error`: the request failed or the provider reported an error in the status or body.
    - `invalid_response`: the model's reply was not valid JSON, or did not score every candidate exactly once with a
      number from 0 to 100.

    `status` holds the HTTP status or the numeric error code from a successful reply, and `response` holds the HTTP
    reply when the request was answered; both are None for a network failure.
    `__cause__` holds the original exception, if there was one.
    """

    def __init__(
        self,
        code: RerankErrorCode,
        message: str,
        *,
        status: int | None = None,
        response: ProviderResponse | None = None,
    ) -> None:
        # Unpickling calls the class with these arguments, so they have to match the positional parameters.
        super().__init__(code, message)
        self.code: RerankErrorCode = code
        self.message = message
        self.status = status
        self.response = response

    def __str__(self) -> str:
        return self.message
