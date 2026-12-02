# ChatScope AI

ChatScope AI turns a WhatsApp text export into an interactive analytics
dashboard and a private, evidence-grounded chat assistant.

## What it does

- Explore message, participant, timeline, language, and activity insights.
- Search and filter messages, then download the filtered results as CSV.
- Ask questions in natural language and inspect the messages used to answer.
- Run embeddings and vector retrieval locally; no hosted vector database is
  required.

## Knowledge-base RAG pipeline

1. The uploaded TXT export is parsed and filtered in the app session.
2. Messages are split into overlapping chunks and embedded locally with the
   Apache-2.0 multilingual `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
   model through FastEmbed.
3. ChromaDB stores the vectors in an in-memory, per-session collection and
   retrieves relevant messages with cosine similarity.
4. Only the question and selected evidence are sent to Groq when an answer is
   requested. The model is instructed to cite evidence, treat chat messages as
   untrusted data, and say when the evidence is insufficient.

The approximately 220 MB embedding model downloads on first use and is cached
by FastEmbed/Streamlit. Model files use Hugging Face's standard HTTPS transfer
path for compatibility with networks where Xet range downloads fail. Chat
messages and vectors are not written to a shared persistent database. As with
any hosted app, the uploaded export is present in the Streamlit server's memory
for the duration of the session.

In **Ask AI**, **Ask this chat** uses lightweight TF-IDF search over the
currently uploaded conversation, so it does not download or initialize the
embedding model. Choose **Create a knowledge base** to combine the current
export with up to four additional exports and reuse a Chroma index with local
embeddings across questions. The knowledge base is held in memory for the
active browser session; it is not a permanent archive and is discarded when
that session ends.

On Windows, FastEmbed uses the system certificate store for model downloads so
trusted machine/proxy certificates can validate HTTPS connections. Do not
disable certificate verification to work around a network certificate issue.

## Run locally

Use Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

Add your Groq key to `.env` for local development:

```dotenv
GROQ_API_KEY=your_groq_api_key
SHARED_KEY_SESSION_LIMIT=5
SHARED_KEY_DAILY_LIMIT=100
```

The app also lets a visitor enter their own Groq API key. It is held in that
browser session and is not saved by ChatScope AI. Never commit `.env` or paste a
real key into source control.

## Deploy to Streamlit Community Cloud

1. Push the project to a GitHub repository.
2. Create a Streamlit Community Cloud app pointing to `app.py`.
3. Add deployment secrets in **App settings → Secrets**:

   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   SHARED_KEY_SESSION_LIMIT = "5"
   SHARED_KEY_DAILY_LIMIT = "100"
   ```

4. Deploy. The first AI request downloads and initializes the local embedding
   model, so allow extra time for the initial indexing step.

The app must be able to download the public model over HTTPS on first use. If
initialization fails, check outbound network access and the host's trusted
certificate configuration.

Visitors using the deployment key are limited per browser session and by a
deployment-wide daily request cap. The default limits are 5 requests per
session and 100 requests per day; configure them with the secrets above. If
Groq rate-limits the deployment key or either app limit is reached, a visitor
can switch to their own key in the sidebar.

The daily counter is in process memory and resets when the app restarts or at
the next local date boundary. This protects a small single-instance deployment
from casual overuse; it is not an identity-backed quota and should not be
treated as a billing or abuse-prevention boundary. For enforceable per-user
limits or multi-replica hosting, add authentication and a shared rate-limit
store before exposing a shared key publicly.

## Privacy

- Parsing, analytics, embeddings, and vector search run in the app process.
- Chroma uses an ephemeral in-memory collection for each browser session.
- Groq is called only after a visitor asks a question; only the question and
  retrieved evidence are sent for generation.
- A visitor can use their own Groq key instead of the deployment key.

## Tech stack

Python, Streamlit, Pandas, Plotly, ChromaDB, FastEmbed, multilingual MiniLM
embeddings, and the Groq API.
