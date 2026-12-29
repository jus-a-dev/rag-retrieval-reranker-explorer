# Security policy

## Supported versions

| Component | Supported |
| --- | --- |
| `llm-reranker` npm package | The latest `0.x` release |
| `llm-reranker` Python package | The latest `0.x` release |
| Explorer (backend and frontend) | The `main` branch |

Security fixes go into the latest release of the package and into `main`. Older package versions don't get backported fixes, so upgrade to the latest version.

## Reporting a vulnerability

**Please don't report security problems in public issues, discussions or pull requests.**

Report them privately via GitHub instead:

1. Go to the [Security tab](https://github.com/jus-a-dev/rag-retrieval-reranker-explorer/security) of this repository.
2. Click **Report a vulnerability**, which opens a [private security advisory](https://github.com/jus-a-dev/rag-retrieval-reranker-explorer/security/advisories/new).

Please include:

- which component and version is affected
- what an attacker could do, and under what conditions
- steps or a minimal script to reproduce it, **with any real API keys removed**
- any fix you'd suggest

This is a small project with a single maintainer. The aim is to acknowledge reports within 7 days and to keep you updated until a fix ships. You'll be credited in the advisory and the changelog, unless you'd rather not be.

## Scope

Examples of issues that are in scope:

- `llm-reranker` sending an API key anywhere other than the provider the user configured, or exposing it in errors or logs
- a published package containing files it shouldn't (for example `.env`, keys or source maps that contain secrets)
- the backend exposing keys, stack traces or other sensitive data in API responses
- vulnerabilities in dependencies that can actually be exploited through this project

Out of scope:

- **Prompt injection that changes rankings.** Candidate text is sent to the LLM, so a document can try to influence its own score. This is a documented limitation of LLM reranking; treat the ranking as a relevance signal, not a security boundary.
- **Running the explorer's development server in production.** The backend defaults to `DEBUG=true` and a development `SECRET_KEY`, and it is meant for local exploration. If you deploy it, set `DJANGO_DEBUG=false`, a real `DJANGO_SECRET_KEY` and `DJANGO_ALLOWED_HOSTS`, and put it behind proper authentication and rate limiting.
- Keys leaked from your own machine or environment. Revoke them with the provider right away.

## If you leaked a key

If you've committed or posted a Groq API key or an npm token, **revoke it immediately**. Removing it from git history or editing the post is not enough, because it may already have been copied.

- Groq: [console.groq.com/keys](https://console.groq.com/keys)
- npm: **Access Tokens** in your npm account settings
