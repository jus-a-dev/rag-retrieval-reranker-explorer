/**
 * Why a rerank call failed.
 *
 * - `missing_api_key`: no API key was passed and `GROQ_API_KEY` is not set.
 * - `provider_error`: the request failed or the provider reported an error in the status or body.
 * - `invalid_response`: the model's reply was not valid JSON, or did not score every candidate
 *   exactly once with a number from 0 to 100.
 */
export type RerankErrorCode = 'missing_api_key' | 'provider_error' | 'invalid_response';

export interface RerankErrorOptions {
  cause?: unknown;
  /** HTTP error status or numeric error code reported in a successful response. */
  status?: number;
}

export class RerankError extends Error {
  readonly code: RerankErrorCode;
  readonly status: number | undefined;

  constructor(code: RerankErrorCode, message: string, options: RerankErrorOptions = {}) {
    super(message, options.cause === undefined ? undefined : { cause: options.cause });
    this.name = 'RerankError';
    this.code = code;
    this.status = options.status;
  }
}
