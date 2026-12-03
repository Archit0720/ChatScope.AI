import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

import rag


class FakeEmbeddingModel:
    def embed(self, documents, batch_size):
        for _ in documents[:batch_size]:
            yield np.array([1.0, 0.0], dtype=np.float32)


class PersistentFakeEmbeddingModel:
    def embed(self, documents, batch_size):
        for _ in documents[:batch_size]:
            yield np.ones(rag.EMBEDDING_DIMENSIONS, dtype=np.float32)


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


class SupabaseRAGTests(unittest.TestCase):
    def test_create_persistent_base_writes_messages_and_vectors(self):
        user_id = "user-123"
        database_client = MagicMock()
        tables = {
            "knowledge_bases": MagicMock(),
            "knowledge_base_messages": MagicMock(),
            "knowledge_base_chunks": MagicMock(),
        }
        database_client.table.side_effect = tables.__getitem__
        tables["knowledge_bases"].insert.return_value.execute.return_value = (
            SimpleNamespace(data=[])
        )
        tables["knowledge_base_messages"].insert.return_value.execute.return_value = (
            SimpleNamespace(data=[])
        )
        tables["knowledge_base_chunks"].insert.return_value.execute.return_value = (
            SimpleNamespace(data=[])
        )
        ready_query = (
            tables["knowledge_bases"].update.return_value.eq.return_value.eq
            .return_value.eq.return_value.select.return_value
        )
        ready_query.execute.return_value = SimpleNamespace(data=[{"id": "base"}])
        chat = pd.DataFrame(
            [
                {
                    "date": pd.Timestamp("2025-01-01 09:00"),
                    "user": "Alice",
                    "message": "The launch is Friday.",
                    "source": "family.txt",
                }
            ]
        )

        with (
            patch.object(
                rag,
                "_authenticated_supabase_client",
                return_value=database_client,
            ),
            patch.object(
                rag,
                "_get_embedding_model",
                return_value=PersistentFakeEmbeddingModel(),
            ),
        ):
            knowledge_base = rag.KnowledgeBaseRAG(
                chat,
                user_id=user_id,
                display_name="Family chat",
            )

        self.assertEqual(knowledge_base.df.iloc[0]["message"], "The launch is Friday.")
        base_record = tables["knowledge_bases"].insert.call_args.args[0]
        self.assertEqual(base_record["owner_id"], user_id)
        self.assertEqual(base_record["source_names"], ["family.txt"])
        message_records = (
            tables["knowledge_base_messages"].insert.call_args.args[0]
        )
        self.assertEqual(message_records[0]["message"], "The launch is Friday.")
        chunk_records = tables["knowledge_base_chunks"].insert.call_args.args[0]
        self.assertEqual(len(chunk_records[0]["embedding"]), rag.EMBEDDING_DIMENSIONS)
        self.assertEqual(chunk_records[0]["content"], "The launch is Friday.")

    def test_list_knowledge_bases_maps_supabase_rows(self):
        user_id = "user-123"
        database_client = MagicMock()
        query = (
            database_client.table.return_value.select.return_value.eq.return_value
            .eq.return_value.order.return_value.range.return_value
        )
        query.execute.return_value = SimpleNamespace(
            data=[
                {
                    "id": "base-123",
                    "name": "Family chat",
                    "message_count": 24,
                    "source_names": ["family.txt"],
                    "created_at": "2025-01-01T00:00:00+00:00",
                }
            ]
        )

        with patch.object(
            rag,
            "_authenticated_supabase_client",
            return_value=database_client,
        ):
            knowledge_bases = rag.list_knowledge_bases(user_id)

        self.assertEqual(
            knowledge_bases,
            [
                {
                    "id": "base-123",
                    "name": "Family chat",
                    "messages": 24,
                    "sources": ["family.txt"],
                    "created_at": "2025-01-01T00:00:00+00:00",
                }
            ],
        )
        database_client.table.assert_called_once_with("knowledge_bases")

    def test_persistent_retrieval_uses_supabase_vector_search(self):
        database_client = MagicMock()
        database_client.rpc.return_value.execute.return_value = SimpleNamespace(
            data=[{"source_index": 1, "similarity": 0.95}]
        )
        search = rag.KnowledgeBaseRAG.__new__(rag.KnowledgeBaseRAG)
        search.df = pd.DataFrame(
            [
                {
                    "date": pd.Timestamp("2025-01-01 09:00"),
                    "user": "Alice",
                    "message": "We should plan the launch next week.",
                    "source": "family.txt",
                },
                {
                    "date": pd.Timestamp("2025-01-01 09:02"),
                    "user": "Bob",
                    "message": "The launch is Friday.",
                    "source": "family.txt",
                },
            ]
        )
        search.documents = search.df["message"].tolist()
        search.embedding_model = FakeEmbeddingModel()
        search.is_persistent = True
        search.client = database_client
        search.knowledge_base_id = "base-123"
        search.memory_chunks = []

        with patch.object(
            search.embedding_model,
            "embed",
            return_value=iter([np.ones(rag.EMBEDDING_DIMENSIONS)]),
        ):
            results = search.retrieve(
                "What happened on Friday?",
                top_k=1,
                context_window=0,
            )

        self.assertEqual([item["source_index"] for item in results], [1])
        self.assertEqual(results[0]["message"], "The launch is Friday.")
        database_client.rpc.assert_called_once_with(
            "match_knowledge_base_chunks",
            {
                "p_query_embedding": np.ones(rag.EMBEDDING_DIMENSIONS).tolist(),
                "p_knowledge_base_id": "base-123",
                "p_match_count": 4,
            },
        )


if __name__ == "__main__":
    unittest.main()
