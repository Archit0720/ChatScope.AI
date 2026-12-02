import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import rag


class FakeEmbeddingModel:
    def embed(self, documents, batch_size):
        for _ in documents:
            yield np.array([1.0, 0.0], dtype=np.float32)


class ChatRAGTests(unittest.TestCase):
    def test_long_messages_are_split_with_overlap(self):
        text = "message " * 180

        chunks = rag._split_message(text)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= rag.CHUNK_SIZE for chunk in chunks))
        self.assertTrue(chunks[0].startswith("message"))
        self.assertTrue(chunks[-1].endswith("message"))

    def test_retrieval_prioritizes_direct_mentions_and_adds_context(self):
        chat = pd.DataFrame(
            [
                {
                    "date": pd.Timestamp("2025-01-01 09:00"),
                    "user": "Alice",
                    "message": "We should plan the launch next week.",
                },
                {
                    "date": pd.Timestamp("2025-01-01 09:02"),
                    "user": "Bob",
                    "message": "Asha said the launch is Friday.",
                },
                {
                    "date": pd.Timestamp("2025-01-01 09:03"),
                    "user": "Alice",
                    "message": "Okay, Friday works for me.",
                },
            ]
        )
        with patch.object(
            rag,
            "_get_embedding_model",
            return_value=FakeEmbeddingModel(),
        ):
            search = rag.KnowledgeBaseRAG(chat)
            results = search.retrieve(
                "Who is Asha?",
                top_k=1,
                context_window=1,
            )

        self.assertEqual(
            [item["source_index"] for item in results],
            [0, 1, 2],
        )
        self.assertTrue(results[1]["direct_mention"])
        self.assertEqual(results[1]["message"], "Asha said the launch is Friday.")

    def test_quick_chat_uses_tfidf_without_loading_embeddings(self):
        chat = pd.DataFrame(
            [
                {
                    "date": pd.Timestamp("2025-01-01 09:00"),
                    "user": "Archit",
                    "message": "I organized the team dinner last Friday.",
                },
                {
                    "date": pd.Timestamp("2025-01-01 09:02"),
                    "user": "Bob",
                    "message": "The restaurant was excellent.",
                },
                {
                    "date": pd.Timestamp("2025-01-01 09:03"),
                    "user": "Alice",
                    "message": "We should plan another dinner soon.",
                },
            ]
        )
        with patch.object(
            rag,
            "_get_embedding_model",
            side_effect=AssertionError("Quick chat must not load embeddings"),
        ):
            search = rag.ChatRAG(chat)
            results = search.retrieve(
                "Who is Archit?",
                top_k=2,
                context_window=1,
            )

        self.assertTrue(results)
        self.assertTrue(any(item["direct_mention"] for item in results))
        self.assertEqual(
            next(item for item in results if item["direct_mention"])["user"],
            "Archit",
        )


if __name__ == "__main__":
    unittest.main()
