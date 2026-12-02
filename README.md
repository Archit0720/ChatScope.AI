# ChatScope AI

ChatScope AI turns WhatsApp text exports into an interactive analytics
dashboard and a private, evidence-grounded chat assistant. Accounts use
Supabase Auth, while saved knowledge bases persist in ChromaDB on a Render
persistent disk.

## What it does

- Explore message, participant, timeline, language, and activity insights.
- Search and filter messages, then download the filtered results as CSV.
- Ask questions in natural language and inspect the messages used to answer.
- Ask quick questions with lightweight local TF-IDF retrieval.
- Create persistent, per-account knowledge bases with local embeddings and
  ChromaDB.

## Knowledge-base RAG pipeline

1. The uploaded TXT export is parsed in the app process.
2. Messages are split into overlapping chunks and embedded locally with the
   Apache-2.0 multilingual `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
   model through FastEmbed.
3. ChromaDB stores vectors, message metadata, and source names in a
   persistent, per-user collection on the configured disk.
4. Only the question and selected evidence are sent to Groq when an answer is
   requested. The model is instructed to cite evidence, treat chat messages as
   untrusted data, and say when the evidence is insufficient.

The approximately 220 MB embedding model downloads on first use and is cached
by FastEmbed/Streamlit. Model files use Hugging Face's standard HTTPS transfer
path for compatibility with networks where Xet range downloads fail. Chroma
stores each knowledge base in its owner's collection; the app checks collection
ownership before listing, opening, or deleting a base. Deleting a saved base
permanently deletes its stored vectors and message metadata.

In **Ask AI**, **Ask this chat** uses lightweight TF-IDF search over the
currently uploaded conversation, so it does not initialize the embedding
model. Choose **Create a knowledge base** to combine the current export (or a
previously saved base) with up to four additional exports. Saved bases remain
available after signing out, closing the browser, and redeploying, as long as
the Render persistent disk remains attached.

On Windows, FastEmbed uses the system certificate store for model downloads so
trusted machine/proxy certificates can validate HTTPS connections. Do not
disable certificate verification to work around a network certificate issue.

## Authentication and data storage

- Supabase Auth manages email/password accounts and password verification.
  ChatScope does not store user passwords.
- Email confirmation behavior is controlled in the Supabase project's
  Authentication settings. If confirmation is enabled, new users must confirm
  their email before signing in.
- The app uses only the Supabase project URL and public anon/publishable key.
  Never put a Supabase `service_role` key in this app.
- Chroma is a local persistent database on the app host's mounted disk, not a
  managed vector database. Each user's collection is identified and checked
  against their authenticated Supabase user ID.
- A Render disk is attached to one service instance. Do not horizontally scale
  this deployment across multiple app instances unless Chroma is moved to a
  shared, supported database service.

## Run locally

Use Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

Set these values in `.env` for local development:

```dotenv
GROQ_API_KEY=your_groq_api_key
SHARED_KEY_SESSION_LIMIT=5
SHARED_KEY_DAILY_LIMIT=100
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_ANON_KEY=your_supabase_anon_key
CHROMA_PERSIST_DIRECTORY=.chroma
```

Create a Supabase project, enable the Email provider, and use its project URL
and anon/publishable key. Local Chroma data is written to `.chroma/`, which is
git-ignored. The app also lets a signed-in user enter their own Groq API key;
it is held only in that browser session.

Never commit `.env`, Supabase secrets, or real API keys.

## Deploy to Render

1. Create a Supabase project and enable email/password sign-in. Configure its
   Authentication URL settings with the deployed Render URL as the Site URL.
2. Push the project to GitHub and create a Render **Web Service** using the
   repository.
3. Set the build command to `pip install -r requirements.txt` and the start
   command to:

   ```text
   streamlit run app.py --server.address 0.0.0.0 --server.port $PORT
   ```

4. Attach a Render persistent disk to the web service. Set its mount path to
   `/var/data`, then set `CHROMA_PERSIST_DIRECTORY` to
   `/var/data/chroma`.
5. Add these environment variables in Render's service settings:

   ```text
   SUPABASE_URL
   SUPABASE_ANON_KEY
   CHROMA_PERSIST_DIRECTORY=/var/data/chroma
   GROQ_API_KEY
   SHARED_KEY_SESSION_LIMIT=5
   SHARED_KEY_DAILY_LIMIT=100
   ```

6. Deploy. The first knowledge-base build downloads the embedding model; later
   builds reuse the model cache where the host permits it. The Chroma database
   remains on the mounted disk across app restarts and deploys.

Render persistent disks require a paid service plan; Render's free service
filesystem is ephemeral and cannot provide durable Chroma storage. Do not
deploy with a free ephemeral filesystem and expect saved bases to survive.

Visitors using the deployment Groq key are limited per browser session and by
a deployment-wide in-process daily cap. The default limits are 5 requests per
session and 100 requests per day. The daily counter resets when the app
restarts or at the next local date boundary; it is a fair-use guard, not a
billing or abuse-prevention boundary.

## Privacy

- Parsing, analytics, embeddings, and vector search run in the app process.
- Saved knowledge bases persist on the Render disk and are separated by the
  signed-in account.
- Uploaded files remain in server memory while the session is active; a saved
  knowledge base also stores its indexed message text and metadata on disk.
- Groq is called only after a visitor asks a question; only the question and
  retrieved evidence are sent for generation.
- Users can permanently delete a saved knowledge base from the Ask AI tab.

## Tech stack

Python, Streamlit, Supabase Auth, Pandas, Plotly, persistent ChromaDB, FastEmbed,
multilingual MiniLM embeddings, and the Groq API.
