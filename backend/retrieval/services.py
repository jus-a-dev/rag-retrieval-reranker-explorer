import json
import logging
import os
from functools import lru_cache

import numpy as np
from django.conf import settings

logger = logging.getLogger(__name__)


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
    "anthropic": "claude-haiku-5-5",
}

_RERANK_OUTPUT_SCHEMA = {
    "title": "RerankResponse",
    "description": "Ranked candidate document scores.",
    "type": "object",
    "properties": {
        "rankings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "score": {"type": "number"},
                },
                "required": ["id", "score"],
            },
        }
    },
    "required": ["rankings"],
}


def _build_rerank_llm():
    provider = os.environ.get("RERANK_PROVIDER", "groq").strip().lower() or "groq"
    explicit_model = os.environ.get("RERANK_MODEL", "").strip()

    if provider == "groq":
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            logger.warning("Missing GROQ_API_KEY for rerank provider 'groq'.")
            raise ProviderError(RERANK_UNAVAILABLE_MESSAGE)
        model = os.environ.get("GROQ_RERANK_MODEL", "").strip() or explicit_model or _DEFAULT_RERANK_MODELS["groq"]
        try:
            from langchain_groq import ChatGroq
        except ImportError as exc:
            logger.warning("langchain-groq is not installed for RERANK_PROVIDER=groq.")
            raise ProviderError(RERANK_UNAVAILABLE_MESSAGE) from exc
        return ChatGroq(
            model=model,
            api_key=api_key,
            temperature=0,
            model_kwargs={"response_format": {"type": "json_object"}},
        )

    if provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            logger.warning("Missing OPENAI_API_KEY for rerank provider 'openai'.")
            raise ProviderError(RERANK_UNAVAILABLE_MESSAGE)
        model = explicit_model or _DEFAULT_RERANK_MODELS["openai"]
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            logger.warning("langchain-openai is not installed for RERANK_PROVIDER=openai.")
            raise ProviderError(RERANK_UNAVAILABLE_MESSAGE) from exc
        return ChatOpenAI(
            model=model,
            api_key=api_key,
            temperature=0,
            model_kwargs={"response_format": {"type": "json_object"}},
        )

    if provider == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            logger.warning("Missing ANTHROPIC_API_KEY for rerank provider 'anthropic'.")
            raise ProviderError(RERANK_UNAVAILABLE_MESSAGE)
        model = explicit_model or _DEFAULT_RERANK_MODELS["anthropic"]
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:
            logger.warning("langchain-anthropic is not installed for RERANK_PROVIDER=anthropic.")
            raise ProviderError(RERANK_UNAVAILABLE_MESSAGE) from exc
        return ChatAnthropic(
            model=model,
            api_key=api_key,
        ).with_structured_output(_RERANK_OUTPUT_SCHEMA)

    logger.warning("Unsupported rerank provider %r; expected 'groq', 'openai', or 'anthropic'.", provider)
    raise ProviderError(RERANK_UNAVAILABLE_MESSAGE)


def _extract_completion_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif isinstance(block, str):
                parts.append(block)
        if parts:
            return "".join(parts)
    return json.dumps(content)


def rerank(query, results, llm=None):
    candidates = [{"id": item["id"], "document": item["document"]} for item in results]
    prompt = (
        "Rank the candidate documents by relevance to the query. Return only JSON shaped as "
        '{"rankings":[{"id": integer, "score": number}]}. Scores must be from 0 to 100 and each '
        "candidate id must appear exactly once.\n"
        f"Query: {query}\nCandidates: {json.dumps(candidates)}"
    )
    try:
        if llm is None:
            llm = _build_rerank_llm()
        completion = llm.invoke(prompt)
        if isinstance(completion, dict):
            payload = completion
        else:
            payload = json.loads(_extract_completion_text(completion.content))
        if not isinstance(payload, dict):
            raise ValueError("Reranker response must be a JSON object.")
    except ProviderError:
        raise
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
