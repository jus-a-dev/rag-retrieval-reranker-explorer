# Contributing

Thanks for your interest in improving RAG Retrieval Reranker Explorer and the `llm-reranker` npm package. Bug reports, documentation fixes, tests, new examples and features are all welcome, from first-time contributors too.

By taking part, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md). To report a security problem, don't open a public issue. Follow [SECURITY.md](SECURITY.md) instead.

## Ways to contribute

- **Report a bug** or **suggest a feature** using the [issue templates](https://github.com/jus-a-dev/rag-retrieval-reranker-explorer/issues/new/choose).
- **Fix an issue.** Issues labelled `good first issue` are small and self-contained. Issues labelled `help wanted` are ones the maintainer would especially like help with.
- **Improve the docs.** Clearer explanations, more worked examples and typo fixes all help.
- **Add tests** for behaviour that isn't covered yet.

For anything bigger than a small fix, please **open an issue first** and describe what you plan to do. That way nobody spends days on a change that clashes with other work or with the project's direction.

## Project layout

| Path | What it is | Stack |
| --- | --- | --- |
| [`backend/`](backend) | REST API that embeds, retrieves and reranks documents | Python, Django, Django REST Framework, sentence-transformers, LangChain Groq |
| [`frontend/`](frontend) | The explorer UI, including the 2D embedding plot | React, Vite, Plotly, Vitest |
| [`packages/llm-reranker/`](packages/llm-reranker) | The reranker as a standalone, zero-dependency npm package | TypeScript, tsup, Vitest |
| [`packages/llm-reranker-py/`](packages/llm-reranker-py) | The same reranker as a Python package | Python, httpx, pytest, mypy |
| [`docs/screenshots/`](docs/screenshots) | Images used in the README | |
| [`.github/`](.github) | CI workflows, issue and pull request templates | GitHub Actions |

The reranking prompt and response validation exist in three places: [`backend/retrieval/services.py`](backend/retrieval/services.py), [`packages/llm-reranker/src/rerank.ts`](packages/llm-reranker/src/rerank.ts) and [`packages/llm-reranker-py/src/llm_reranker/_core.py`](packages/llm-reranker-py/src/llm_reranker/_core.py). If you change how candidates are scored or validated in one, change the others to match, or explain in your pull request why they should differ.

## Development setup

You need:

- **Python 3.10 or newer** for the backend and the Python package
- **Node.js 22 or newer** for the frontend and for the npm package's build tools (the published package itself runs on Node 18+)
- A **Groq API key** ([free at console.groq.com](https://console.groq.com/keys)) only if you want to try live reranking. The test suites never call Groq.

Fork the repository, clone your fork, then run from the repository root:

```bash
cp .env.example .env
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
.venv/bin/pip install -e ./packages/llm-reranker-py mypy pytest
(cd frontend && npm install)
(cd packages/llm-reranker && npm install)
```

If you have a Groq API key, add it to `.env` as `GROQ_API_KEY`. On Linux, the [README](README.md#setup) shows how to avoid a large download of NVIDIA libraries.

To run the explorer, start the API and the UI in two terminals:

```bash
.venv/bin/python backend/manage.py runserver
```

```bash
cd frontend && npm run dev
```

## Keep secrets out of the repository

- `.env` is listed in `.gitignore`. Put keys there and nowhere else, and never commit them.
- Don't paste API keys or npm tokens into issues, pull requests, screenshots or logs. Check terminal output before sharing it.
- Tests use fake clients, so they don't need real keys. Please keep it that way. Code that needs a key should accept it as a parameter or read it from the environment.
- If you commit a key by accident, **revoke it immediately** (Groq: [console.groq.com/keys](https://console.groq.com/keys); npm: Access Tokens in your account settings). Deleting it from git history afterwards is not enough, because the key may already have been copied.

## Checks to run before opening a pull request

Run the checks for every part you changed, from the repository root.

Backend:

```bash
.venv/bin/python backend/manage.py test retrieval.tests
```

Frontend:

```bash
(cd frontend && npm test && npm run lint && npm run build)
```

npm package:

```bash
(cd packages/llm-reranker && npm run typecheck && npm test && npm run build && npm run verify-pack)
```

Python package:

```bash
.venv/bin/mypy --strict packages/llm-reranker-py/src
.venv/bin/pytest packages/llm-reranker-py
```

CI runs these checks automatically on every pull request that touches `backend/`, `frontend/`, `packages/llm-reranker/` or `packages/llm-reranker-py/`.

Add new backend dependencies to `backend/requirements-base.txt`. CI installs that file. `backend/requirements.txt` adds `sentence-transformers` to it for normal use.

## Working on `llm-reranker`

- **No runtime dependencies.** The package uses only the platform's `fetch`. If you think a dependency is needed, open an issue to discuss it first.
- **Node 18 compatibility.** Code in `src/` may only use APIs available in Node 18 (global `fetch`, `AbortController`, `Response`). The build tools need Node 22, but CI also runs the built package on Node 18 and 20.
- **Tests for every behaviour change.** Tests live in `test/rerank.test.ts` and use a fake `fetch`, so they are fast and offline. Cover both the success path and the failure path, such as malformed model output.
- **Public API changes** need matching updates to the package [README](packages/llm-reranker/README.md) and an entry under "Unreleased" in the [CHANGELOG](packages/llm-reranker/CHANGELOG.md).
- **`verify-pack` must pass.** It fails if the npm tarball would contain anything besides `dist/`, the README, the license and `package.json`. If you add a file that really belongs in the package, update the allowlist in `scripts/verify-pack.mjs` and say why in your pull request.
- **Model changes.** Groq retires models regularly. Before you change `DEFAULT_MODEL` or recommend a model in the docs, check that your key can use it:

  ```bash
  curl -s https://api.groq.com/openai/v1/models -H "Authorization: Bearer $GROQ_API_KEY" | grep -o '"id":"[^"]*"'
  ```

To try the package against the real API with your own key, build it and run a script with Node's `--env-file` flag. That way the key is loaded from `.env` and never typed into the terminal:

```bash
cd packages/llm-reranker && npm run build
node --env-file=../../.env --input-type=module -e "
import { rerank } from './dist/index.js';
console.log(await rerank('Which fruit is high in potassium?', ['Paris is in France.', 'Bananas are rich in potassium.']));
"
```

## Working on the Python `llm-reranker`

- **Same behaviour as the npm package.** The prompt, defaults, retries and validation have to match `packages/llm-reranker/src/rerank.ts`. If the two have to differ, say why in your pull request.
- **`httpx` is the only runtime dependency.** If you think another one is needed, open an issue to discuss it first.
- **Sync and async share their logic.** It lives in `_core.py`, which does no I/O. `_rerank.py` only sends the request and waits between retries.
- **Tests for every behaviour change.** Tests live in `tests/test_rerank.py` and use `httpx.MockTransport`, so they are fast and offline. Cover both `rerank` and `arerank`.
- **Public API changes** need matching updates to the package [README](packages/llm-reranker-py/README.md) and an entry under "Unreleased" in the [CHANGELOG](packages/llm-reranker-py/CHANGELOG.md).

## Code style

- **Python:** follow the style of the surrounding code (PEP 8, 4-space indents, lines up to about 120 characters). No formatter is enforced.
- **JavaScript and React:** `npm run lint` (oxlint) must pass.
- **TypeScript:** strict mode is on, and `npm run typecheck` must pass without errors.
- Keep each pull request to one concern. Don't reformat code you aren't otherwise changing, because it makes review harder.

## Commits and pull requests

1. Create a branch from `main` with a descriptive name, such as `fix/empty-query-error` or `docs/langchain-example`.
2. Write commit messages with a short subject in the imperative mood ("Add topN validation", not "Added…"), at most about 72 characters. If the reason for the change isn't obvious, explain it in the body.
3. Push to your fork and open a pull request against `main`. The template asks for:
   - what changed and why, linking the issue (`Fixes #123`)
   - how you tested it
   - screenshots for UI changes, with any keys hidden
4. A maintainer will review it. Please reply to review comments by pushing new commits rather than force-pushing, so the conversation stays easy to follow. Pull requests are squash-merged.

Small, focused pull requests get reviewed and merged much faster than large ones.

## Releasing `llm-reranker` (maintainers)

The package follows [semantic versioning](https://semver.org). While the version is `0.x`, a breaking change bumps the minor version (`0.1.0` → `0.2.0`), and fixes and additions bump the patch version.

1. In [`packages/llm-reranker/CHANGELOG.md`](packages/llm-reranker/CHANGELOG.md), move the "Unreleased" entries under a new version heading with today's date.
2. Bump the version and commit both files:

   ```bash
   cd packages/llm-reranker && npm version patch --no-git-tag-version   # or minor / major
   ```

3. After the commit is on `main`, tag it and push the tag:

   ```bash
   git tag llm-reranker-v0.1.1
   git push origin llm-reranker-v0.1.1
   ```

The [workflow](.github/workflows/llm-reranker.yml) runs every check, confirms the tag matches `package.json`, and publishes to npm with provenance, using the `NPM_TOKEN` repository secret. It also publishes the same build to GitHub Packages as `@jus-a-dev/llm-reranker` (GitHub only accepts scoped names), using the built-in `GITHUB_TOKEN`. You can re-run that part from the Actions tab with **Run workflow**; it skips versions that already exist.

## Releasing the Python `llm-reranker` (maintainers)

The Python package has its own version number and follows the same versioning rules as the npm package.

1. In [`packages/llm-reranker-py/CHANGELOG.md`](packages/llm-reranker-py/CHANGELOG.md), move the "Unreleased" entries under a new version heading with today's date.
2. Set the same version in [`packages/llm-reranker-py/pyproject.toml`](packages/llm-reranker-py/pyproject.toml) and commit both files.
3. After the commit is on `main`, tag it and push the tag:

   ```bash
   git tag llm-reranker-py-v0.1.1
   git push origin llm-reranker-py-v0.1.1
   ```

The [workflow](.github/workflows/llm-reranker-py.yml) runs every check, confirms the tag matches `pyproject.toml`, and publishes to PyPI. It uses [Trusted Publishing](https://docs.pypi.org/trusted-publishers/), so no token is stored. The publisher on PyPI must name this repository, the workflow `llm-reranker-py.yml` and the environment `pypi`. PyPI never accepts the same version twice, so a mistake needs a new version number.

## License

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE) that covers this project.
