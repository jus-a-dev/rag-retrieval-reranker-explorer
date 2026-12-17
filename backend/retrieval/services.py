import json
import os
from functools import lru_cache

import numpy as np
from django.conf import settings


class ProviderError(Exception):
    pass


RERANK_UNAVAILABLE_MESSAGE = "Reranking is temporarily unavailable. Try again later or use cosine similarity."


@lru_cache(maxsize=1)
def embedding_model():
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(settings.HF_EMBEDDING_MODEL)
    except Exception as exc:
        raise ProviderError(f"Unable to load the embedding model: {exc}") from exc


def cosine_similarity(query_embedding, document_embeddings):
    query_norm = np.linalg.norm(query_embedding)
    document_norms = np.linalg.norm(document_embeddings, axis=1)
    denominators = document_norms * query_norm
    return np.divide(
        document_embeddings @ query_embedding,
        denominators,
        out=np.zeros_like(document_norms, dtype=float),
        where=denominators != 0,
    )


def project_to_2d(embeddings):
    count = len(embeddings)
    if count == 1:
        return [[0.0, 0.0]]
    centered = embeddings - np.mean(embeddings, axis=0)
    _, _, right_vectors = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ right_vectors[: min(2, right_vectors.shape[0])].T
    if projected.shape[1] == 1:
        projected = np.column_stack((projected, np.zeros(count)))
    return np.round(projected, 6).tolist()


def retrieve(documents, query, top_k, model=None):
    model = model or embedding_model()
    embeddings = np.asarray(model.encode([query, *documents], normalize_embeddings=True), dtype=float)
    query_embedding, document_embeddings = embeddings[0], embeddings[1:]
    similarities = cosine_similarity(query_embedding, document_embeddings)
    positions = project_to_2d(embeddings)
    ordered_indexes = sorted(range(len(documents)), key=lambda index: (-similarities[index], index))
    top_indexes = ordered_indexes[:top_k]

    results = [
        {
            "id": index,
            "document": documents[index],
            "cosine_similarity": round(float(similarities[index]), 6),
            "cosine_rank": rank,
            "position": positions[index + 1],
        }
        for rank, index in enumerate(top_indexes, start=1)
    ]
    return {"query_position": positions[0], "results": results, "total_documents": len(documents)}


_DEFAULT_RERANK_MODELS = {
    "groq": "openai/gpt-oss-20b",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
}


def _build_rerank_llm():
    provider = (os.environ.get("RERANK_PROVIDER") or getattr(settings, "RERANK_PROVIDER", "groq")).strip().lower()
    explicit_model = (os.environ.get("RERANK_MODEL") or getattr(settings, "RERANK_MODEL", "")).strip()

    if provider == "groq":
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ProviderError("Missing GROQ_API_KEY for rerank provider 'groq'.")
        model = explicit_model or os.environ.get("GROQ_RERANK_MODEL") or settings.GROQ_RERANK_MODEL
        try:
            from langchain_groq import ChatGroq
        except ImportError as exc:
            raise ProviderError("langchain-groq is not installed. Install it to use RERANK_PROVIDER=groq.") from exc
        return ChatGroq(
            model=model,
            api_key=api_key,
            temperature=0,
            model_kwargs={"response_format": {"type": "json_object"}},
        )

    if provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ProviderError("Missing OPENAI_API_KEY for rerank provider 'openai'.")
        model = explicit_model or _DEFAULT_RERANK_MODELS["openai"]
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise ProviderError("langchain-openai is not installed. Install it to use RERANK_PROVIDER=openai.") from exc
        return ChatOpenAI(
            model=model,
            api_key=api_key,
            temperature=0,
            model_kwargs={"response_format": {"type": "json_object"}},
        )

    if provider == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ProviderError("Missing ANTHROPIC_API_KEY for rerank provider 'anthropic'.")
        model = explicit_model or _DEFAULT_RERANK_MODELS["anthropic"]
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:
            raise ProviderError(
                "langchain-anthropic is not installed. Install it to use RERANK_PROVIDER=anthropic."
            ) from exc
        return ChatAnthropic(
            model=model,
            api_key=api_key,
            temperature=0,
        )

    raise ProviderError(f"Unsupported rerank provider: {provider!r}. Expected 'groq', 'openai', or 'anthropic'.")


def rerank(query, results, llm=None):
    if llm is None:
        llm = _build_rerank_llm()

    candidates = [{"id": item["id"], "document": item["document"]} for item in results]
    prompt = (
        "Rank the candidate documents by relevance to the query. Return only JSON shaped as "
        '{"rankings":[{"id": integer, "score": number}]}. Scores must be from 0 to 100 and each '
        "candidate id must appear exactly once.\n"
        f"Query: {query}\nCandidates: {json.dumps(candidates)}"
    )
    try:
        completion = llm.invoke(prompt)
        payload = json.loads(
            completion.content if isinstance(completion.content, str) else json.dumps(completion.content)
        )
    except Exception as exc:
        raise ProviderError(RERANK_UNAVAILABLE_MESSAGE) from exc

    rankings = payload.get("rankings")
    expected_ids = {item["id"] for item in results}
    if not isinstance(rankings, list) or len(rankings) != len(results):
        raise ProviderError("Reranker returned an incomplete reranking response.")
    scores = {}
    for ranking in rankings:
        if not isinstance(ranking, dict) or ranking.get("id") not in expected_ids or ranking["id"] in scores:
            raise ProviderError("Reranker returned invalid candidate identifiers.")
        score = ranking.get("score")
        if not isinstance(score, (int, float)) or isinstance(score, bool) or not 0 <= score <= 100:
            raise ProviderError("Reranker returned an invalid relevance score.")
        scores[ranking["id"]] = float(score)

    reranked = sorted(results, key=lambda item: (-scores[item["id"]], item["cosine_rank"]))
    return [
        {
            **item,
            "rerank_score": round(scores[item["id"]], 3),
            "rerank_rank": rank,
            "rank_change": item["cosine_rank"] - rank,
        }
        for rank, item in enumerate(reranked, start=1)
    ]
