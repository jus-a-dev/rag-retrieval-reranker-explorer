import json
import os
from unittest.mock import patch

import numpy as np
from django.conf import settings
from django.test import SimpleTestCase

from retrieval.services import RERANK_UNAVAILABLE_MESSAGE, ProviderError, rerank, retrieve


class FakeEmbeddingModel:
    def encode(self, texts, normalize_embeddings=True):
        return np.array([[1, 0], [1, 0], [0, 1], [0.8, 0.2]], dtype=float)


class FakeGroqClient:
    @staticmethod
    def invoke(prompt):
        content = json.dumps({"rankings": [{"id": 0, "score": 30}, {"id": 2, "score": 90}]})
        return type("Completion", (), {"content": content})()


class RetrievalServiceTests(SimpleTestCase):
    def test_retrieve_orders_by_cosine_similarity(self):
        response = retrieve(["same", "different", "close"], "query", 2, model=FakeEmbeddingModel())
        self.assertEqual([item["id"] for item in response["results"]], [0, 2])
        self.assertEqual(response["results"][0]["cosine_similarity"], 1.0)
        self.assertEqual(len(response["query_position"]), 2)

    def test_rerank_validates_and_reorders_results(self):
        results = [
            {"id": 0, "document": "first", "cosine_rank": 1, "cosine_similarity": 0.9},
            {"id": 2, "document": "second", "cosine_rank": 2, "cosine_similarity": 0.8},
        ]
        ranked = rerank("query", results, llm=FakeGroqClient())
        self.assertEqual([item["id"] for item in ranked], [2, 0])
        self.assertEqual(ranked[0]["rank_change"], 1)

    def test_rerank_requires_complete_scores(self):
        class InvalidClient(FakeGroqClient):
            @staticmethod
            def invoke(prompt):
                content = json.dumps({"rankings": [{"id": 0, "score": 10}]})
                return type("Completion", (), {"content": content})()

        with self.assertRaises(ProviderError):
            rerank(
                "query",
                [
                    {"id": 0, "document": "first", "cosine_rank": 1},
                    {"id": 1, "document": "second", "cosine_rank": 2},
                ],
                llm=InvalidClient(),
            )

    @patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}, clear=True)
    @patch("langchain_groq.ChatGroq")
    def test_rerank_uses_configured_groq_model(self, mock_chat_groq):
        mock_chat_groq.return_value.invoke.return_value.content = json.dumps(
            {"rankings": [{"id": 0, "score": 90}]}
        )

        rerank("query", [{"id": 0, "document": "first", "cosine_rank": 1}])

        mock_chat_groq.assert_called_once_with(
            model=settings.GROQ_RERANK_MODEL,
            api_key="test-key",
            temperature=0,
            model_kwargs={"response_format": {"type": "json_object"}},
        )

    def test_rerank_hides_provider_error_details(self):
        class FailingClient:
            @staticmethod
            def invoke(prompt):
                raise RuntimeError("model_not_found: unavailable-model")

        with self.assertRaisesRegex(ProviderError, RERANK_UNAVAILABLE_MESSAGE) as raised:
            rerank("query", [{"id": 0, "document": "first", "cosine_rank": 1}], llm=FailingClient())

        self.assertNotIn("unavailable-model", str(raised.exception))

    @patch.dict(os.environ, {"RERANK_PROVIDER": "openai", "OPENAI_API_KEY": "oa-key", "RERANK_MODEL": "gpt-4o-mini"}, clear=True)
    def test_rerank_supports_openai_provider(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        mock_chat_openai = MagicMock()
        mock_chat_openai.return_value.invoke.return_value.content = json.dumps({"rankings": [{"id": 0, "score": 88}]})
        fake_mod = SimpleNamespace(ChatOpenAI=mock_chat_openai)
        with patch.dict("sys.modules", {"langchain_openai": fake_mod}):
            ranked = rerank("query", [{"id": 0, "document": "first", "cosine_rank": 1}])

        self.assertEqual(ranked[0]["rerank_score"], 88.0)
        mock_chat_openai.assert_called_once_with(
            model="gpt-4o-mini",
            api_key="oa-key",
            temperature=0,
            model_kwargs={"response_format": {"type": "json_object"}},
        )

    @patch.dict(os.environ, {"RERANK_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "ant-key"}, clear=True)
    def test_rerank_supports_anthropic_provider_with_structured_output(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        mock_chat_anthropic = MagicMock()
        structured_llm = mock_chat_anthropic.return_value.with_structured_output.return_value
        structured_llm.invoke.return_value = {"rankings": [{"id": 0, "score": 77}]}
        fake_mod = SimpleNamespace(ChatAnthropic=mock_chat_anthropic)
        with patch.dict("sys.modules", {"langchain_anthropic": fake_mod}):
            ranked = rerank("query", [{"id": 0, "document": "first", "cosine_rank": 1}])

        self.assertEqual(ranked[0]["rerank_score"], 77.0)
        mock_chat_anthropic.assert_called_once_with(
            model="claude-haiku-5-5",
            api_key="ant-key",
        )
        mock_chat_anthropic.return_value.with_structured_output.assert_called_once()

    def test_rerank_handles_content_blocks_and_rejects_non_dict_json(self):
        class BlockClient:
            @staticmethod
            def invoke(prompt):
                content = [
                    {"type": "text", "text": json.dumps({"rankings": [{"id": 0, "score": 82}]})},
                ]
                return type("Completion", (), {"content": content})()

        ranked = rerank("query", [{"id": 0, "document": "first", "cosine_rank": 1}], llm=BlockClient())
        self.assertEqual(ranked[0]["rerank_score"], 82.0)

        class ListJsonClient:
            @staticmethod
            def invoke(prompt):
                return type("Completion", (), {"content": json.dumps([{"id": 0, "score": 82}])})()

        with self.assertRaisesRegex(ProviderError, RERANK_UNAVAILABLE_MESSAGE):
            rerank("query", [{"id": 0, "document": "first", "cosine_rank": 1}], llm=ListJsonClient())

    @patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}, clear=True)
    @patch("langchain_groq.ChatGroq", side_effect=ValueError("invalid client config"))
    def test_rerank_construction_error_raises_safe_provider_error(self, _mock_chat_groq):
        with self.assertRaisesRegex(ProviderError, RERANK_UNAVAILABLE_MESSAGE) as raised:
            rerank("query", [{"id": 0, "document": "first", "cosine_rank": 1}])
        self.assertNotIn("invalid client config", str(raised.exception))

    @patch.dict(os.environ, {"RERANK_PROVIDER": "openai"}, clear=True)
    def test_rerank_missing_api_key_raises_generic_provider_error(self):
        with self.assertLogs("retrieval.services", level="WARNING") as logs:
            with self.assertRaisesRegex(ProviderError, RERANK_UNAVAILABLE_MESSAGE) as raised:
                rerank("query", [{"id": 0, "document": "first", "cosine_rank": 1}])
        self.assertNotIn("OPENAI_API_KEY", str(raised.exception))
        self.assertTrue(any("OPENAI_API_KEY" in msg for msg in logs.output))

    @patch.dict(os.environ, {"RERANK_PROVIDER": "openai", "OPENAI_API_KEY": "oa-key"}, clear=True)
    def test_rerank_missing_optional_package_raises_generic_provider_error(self):
        with patch.dict("sys.modules", {"langchain_openai": None}):
            with self.assertLogs("retrieval.services", level="WARNING") as logs:
                with self.assertRaisesRegex(ProviderError, RERANK_UNAVAILABLE_MESSAGE) as raised:
                    rerank("query", [{"id": 0, "document": "first", "cosine_rank": 1}])
        self.assertNotIn("langchain-openai", str(raised.exception))
        self.assertTrue(any("langchain-openai" in msg for msg in logs.output))

    @patch.dict(os.environ, {"RERANK_PROVIDER": "unknown"}, clear=True)
    def test_rerank_unsupported_provider_raises_generic_provider_error(self):
        with self.assertLogs("retrieval.services", level="WARNING") as logs:
            with self.assertRaisesRegex(ProviderError, RERANK_UNAVAILABLE_MESSAGE) as raised:
                rerank("query", [{"id": 0, "document": "first", "cosine_rank": 1}])
        self.assertNotIn("unknown", str(raised.exception))
        self.assertTrue(any("unknown" in msg for msg in logs.output))
