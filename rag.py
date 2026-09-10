import re

from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ChatRAG:
    """
    Retrieval-Augmented Generation for WhatsApp conversations.

    Workflow:
    1. Index chat messages locally using TF-IDF.
    2. Retrieve relevant messages for the question.
    3. Add nearby messages for conversational context.
    4. Send only the retrieved evidence to Groq.
    5. Generate a direct, grounded answer with citations.
    """

    PREFERRED_MODELS = [
        "openai/gpt-oss-20b",
        "llama-3.1-8b-instant",
        "openai/gpt-oss-120b",
        "llama-3.3-70b-versatile",
    ]

    def __init__(self, df):
        self.df = (
            df[df["user"] != "group_notification"]
            .copy()
            .sort_values("date")
            .reset_index(drop=True)
        )

        self.df["message"] = (
            self.df["message"]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        self.df = (
            self.df[self.df["message"] != ""]
            .reset_index(drop=True)
        )

        self.documents = self.df["message"].tolist()

        self.vectorizer = None
        self.matrix = None

        if self.documents:
            self.vectorizer = TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                max_features=30000,
                sublinear_tf=True,
                strip_accents="unicode",
            )

            self.matrix = self.vectorizer.fit_transform(
                self.documents
            )

    # -------------------------------------------------------------
    # Query understanding
    # -------------------------------------------------------------

    def _extract_target_name(self, question):
        """
        Extract a possible person's name from questions such as:

        Who is Aashish?
        Who exactly is Aashish in this chat?
        Tell me about Aashish
        What do we know about Aashish?
        """

        patterns = [
            r"\bwho\s+is\s+([a-zA-Z][\w@.+-]*)",
            r"\bwho\s+was\s+([a-zA-Z][\w@.+-]*)",
            r"\btell\s+me\s+about\s+([a-zA-Z][\w@.+-]*)",
            r"\bwhat\s+do\s+we\s+know\s+about\s+([a-zA-Z][\w@.+-]*)",
            r"\bwhat\s+can\s+you\s+tell\s+me\s+about\s+([a-zA-Z][\w@.+-]*)",
        ]

        for pattern in patterns:
            match = re.search(
                pattern,
                question,
                flags=re.IGNORECASE,
            )

            if match:
                return match.group(1).strip(
                    " ?.,!:-"
                ).lower()

        return None

    def _direct_mention_indices(self, target_name):
        """
        Find every message directly mentioning the target name.
        """

        if not target_name:
            return []

        return [
            index
            for index, message in enumerate(self.documents)
            if target_name in message.lower()
        ]

    # -------------------------------------------------------------
    # Retrieval
    # -------------------------------------------------------------

    def _semantic_indices(self, question):
        """
        Rank messages using local TF-IDF cosine similarity.
        """

        if self.matrix is None or self.vectorizer is None:
            return [], []

        query_vector = self.vectorizer.transform(
            [question]
        )

        scores = cosine_similarity(
            query_vector,
            self.matrix,
        ).ravel()

        ranked_indices = scores.argsort()[::-1].tolist()

        return ranked_indices, scores

    def _add_conversation_context(
        self,
        selected_indices,
        context_window=1,
    ):
        """
        Add messages immediately before and after retrieved messages.

        This helps because WhatsApp replies often make sense only when
        viewed alongside nearby messages.
        """

        contextual_indices = []

        total_messages = len(self.df)

        for index in selected_indices:
            start_index = max(
                0,
                index - context_window,
            )

            end_index = min(
                total_messages,
                index + context_window + 1,
            )

            for nearby_index in range(
                start_index,
                end_index,
            ):
                if nearby_index not in contextual_indices:
                    contextual_indices.append(
                        nearby_index
                    )

        return contextual_indices

    def retrieve(
        self,
        question,
        top_k=12,
        context_window=1,
    ):
        """
        Retrieve direct mentions, semantically relevant messages,
        and their nearby conversational context.
        """

        if self.df.empty or self.matrix is None:
            return []

        target_name = self._extract_target_name(
            question
        )

        direct_indices = self._direct_mention_indices(
            target_name
        )

        ranked_indices, scores = self._semantic_indices(
            question
        )

        selected_indices = []

        # Direct name mentions receive first priority.
        for index in direct_indices:
            if index not in selected_indices:
                selected_indices.append(index)

            if len(selected_indices) >= top_k:
                break

        # Fill remaining positions with semantic matches.
        if len(selected_indices) < top_k:
            for index in ranked_indices:
                if index not in selected_indices:
                    selected_indices.append(index)

                if len(selected_indices) >= top_k:
                    break

        # Add surrounding messages so short replies retain context.
        contextual_indices = self._add_conversation_context(
            selected_indices,
            context_window=context_window,
        )

        results = []

        for index in contextual_indices:
            row = self.df.iloc[index]

            score = (
                float(scores[index])
                if len(scores) > index
                else 0.0
            )

            is_direct_mention = (
                target_name is not None
                and target_name
                in str(row["message"]).lower()
            )

            results.append(
                {
                    "date": row["date"].strftime(
                        "%Y-%m-%d %H:%M"
                    ),
                    "user": str(row["user"]),
                    "message": str(row["message"]),
                    "score": score,
                    "direct_mention": is_direct_mention,
                    "source_index": int(index),
                }
            )

        # Keep results in conversation order.
        results.sort(
            key=lambda item: item["source_index"]
        )

        return results

    # -------------------------------------------------------------
    # Groq model handling
    # -------------------------------------------------------------

    def get_available_models(self, api_key):
        """
        Retrieve models accessible through the supplied Groq API key.
        """

        if not api_key or not api_key.strip():
            return []

        client = Groq(
            api_key=api_key.strip()
        )

        response = client.models.list()

        available_model_ids = [
            model.id
            for model in response.data
        ]

        ordered_models = []

        for model_id in self.PREFERRED_MODELS:
            if model_id in available_model_ids:
                ordered_models.append(model_id)

        remaining_models = sorted(
            model_id
            for model_id in available_model_ids
            if model_id not in ordered_models
        )

        return ordered_models + remaining_models

    def select_model(
        self,
        api_key,
        requested_model=None,
    ):
        """
        Select a model that the current API key can access.

        If the requested model is unavailable, choose the first
        preferred model that is available.
        """

        available_models = self.get_available_models(
            api_key
        )

        if not available_models:
            raise ValueError(
                "No Groq models are available for this API key."
            )

        if (
            requested_model
            and requested_model in available_models
        ):
            return requested_model

        return available_models[0]

    # -------------------------------------------------------------
    # Answer generation
    # -------------------------------------------------------------

    def _build_evidence(self, contexts):
        """
        Convert retrieved messages into numbered evidence blocks.
        """

        evidence_blocks = []

        for number, item in enumerate(
            contexts,
            start=1,
        ):
            evidence_blocks.append(
                (
                    f"[{number}]\n"
                    f"Date: {item['date']}\n"
                    f"Sender: {item['user']}\n"
                    f"Message: {item['message']}"
                )
            )

        return "\n\n".join(evidence_blocks)

    def answer(
        self,
        question,
        contexts,
        api_key,
        model=None,
    ):
        """
        Generate a useful answer grounded only in retrieved messages.
        """

        if not question or not question.strip():
            raise ValueError(
                "Question cannot be empty."
            )

        if not contexts:
            return (
                "I could not find enough relevant messages "
                "in this chat to answer the question."
            )

        selected_model = self.select_model(
            api_key=api_key,
            requested_model=model,
        )

        evidence = self._build_evidence(
            contexts
        )

        system_prompt = """
You are a careful WhatsApp conversation research assistant.

Your task is to answer the user's question using only the supplied
chat evidence.

Rules:

1. Give a direct synthesized answer first.
2. Do not simply repeat or list the retrieved messages.
3. Explain what the messages collectively establish.
4. Cite claims using evidence numbers such as [1] and [3].
5. Never invent a person's identity, profession, location,
   relationship, personality, intentions, or background.
6. Separate explicit facts from reasonable but uncertain context.
7. If the evidence only contains mentions of a name, clearly say
   that the person's exact identity cannot be determined.
8. Do not treat insults, jokes, teasing, or slang as verified facts
   about a person.
9. Messages may contain Hindi, Hinglish, abbreviations, spelling
   mistakes, or informal language. Interpret them carefully.
10. Answer in the same language as the user's question unless the
    user requests another language.
11. End with a short confidence statement:
    Confidence: High, Medium, or Low.
"""

        user_prompt = f"""
QUESTION

{question.strip()}

CHAT EVIDENCE

{evidence}

RESPONSE FORMAT

Direct answer:
Provide a concise and natural answer to the question.

What the chat establishes:
Summarize the strongest evidence-supported points.

What remains unclear:
Mention any identity or context that cannot be verified.

Confidence:
State High, Medium, or Low and briefly explain why.
"""

        client = Groq(
            api_key=api_key.strip()
        )

        response = client.chat.completions.create(
            model=selected_model,
            temperature=0.1,
            max_completion_tokens=900,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt.strip(),
                },
                {
                    "role": "user",
                    "content": user_prompt.strip(),
                },
            ],
        )

        answer_text = (
            response.choices[0]
            .message
            .content
        )

        if not answer_text:
            raise ValueError(
                "Groq returned an empty response."
            )

        return {
            "answer": answer_text.strip(),
            "model": selected_model,
            "evidence_count": len(contexts),
        }