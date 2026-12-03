# ChatScope AI

ChatScope AI turns WhatsApp text exports into an interactive analytics
dashboard and a private, evidence-grounded chat assistant. Accounts and saved
knowledge bases use Supabase Auth and Supabase PostgreSQL with pgvector.

## What it does

- Explore message, participant, timeline, language, and activity insights.
- Search and filter messages, then download the filtered results as CSV.
- Ask questions in natural language and inspect the messages used to answer.
- Ask quick questions with lightweight local TF-IDF retrieval.
- Create persistent, per-account knowledge bases with local embeddings and
  Supabase pgvector.

## Knowledge-base RAG pipeline

1. The uploaded TXT export is parsed in the app process.
2. Messages are split into overlapping chunks and embedded locally with the
   Apache-2.0 multilingual `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
   model through FastEmbed.
3. Supabase PostgreSQL stores vectors, messages, and source names in
   per-user tables protected by row-level security.
4. Only the question and selected evidence are sent to Groq when an answer is
   requested. The model is instructed to cite evidence, treat chat messages as
   untrusted data, and say when the evidence is insufficient.

The approximately 220 MB embedding model downloads on first use and is cached
by FastEmbed/Streamlit. Model files use Hugging Face's standard HTTPS transfer
path for compatibility with networks where Xet range downloads fail. Supabase
row-level security and app-side owner checks restrict each knowledge base to
its signed-in owner. Deleting a saved base permanently deletes its vectors and
message data.

In **Ask AI**, **Ask this chat** uses lightweight TF-IDF search over the
currently uploaded conversation, so it does not initialize the embedding
model. Choose **Create a knowledge base** to combine the current export (or a
previously saved base) with up to four additional exports. Saved bases remain
available after signing out, closing the browser, and redeploying, as long as
the Supabase project and its database remain available.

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
- Supabase PostgreSQL stores the messages and pgvector embeddings. The SQL
  schema enables row-level security; never disable it on these tables.
- The app uses Supabase's public anon/publishable key with the signed-in user's
  session. Do not add a service-role key to the app.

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
```

Create a Supabase project, enable the Email provider, and use its project URL
and anon/publishable key. In Supabase's SQL Editor, run
[`supabase/schema.sql`](./supabase/schema.sql) to create the pgvector tables,
search function, and user-specific row-level security policies. The app also
lets a signed-in user enter their own Groq API key; it is held only in that
browser session.

Never commit `.env`, Supabase secrets, or real API keys.

## Free deployment to Streamlit Community Cloud

This deployment avoids a paid Render disk: Streamlit Community Cloud hosts the
app, and Supabase stores persistent user data. Both services have free-tier
quotas and availability limits that may change. Supabase Free projects can
pause after inactivity; verify the current provider limits and keep backups of
important data.

1. In Supabase, enable the Email provider. Open **SQL Editor**, paste the
   contents of [`supabase/schema.sql`](./supabase/schema.sql), and run it.
   The app cannot list or save knowledge bases until the schema is installed.
2. Push the project to a GitHub repository and make sure `app.py`,
   `requirements.txt`, and `supabase/schema.sql` are committed.
3. Open [Streamlit Community Cloud](https://share.streamlit.io/), sign in with
   GitHub, choose **Create app**, then select the repository, branch, and
   `app.py` as the main file. Deploy the app.
4. In the app's **Settings → Secrets**, add the following TOML values. Groq is
   optional if every user will enter their own key in the app.

   ```toml
   SUPABASE_URL = "https://your-project.supabase.co"
   SUPABASE_ANON_KEY = "your_supabase_anon_or_publishable_key"
   GROQ_API_KEY = "your_groq_api_key"
   SHARED_KEY_SESSION_LIMIT = "5"
   SHARED_KEY_DAILY_LIMIT = "100"
   ```

   Never use or publish a Supabase `service_role` or secret key.
5. After deployment, copy the app's `https://<app-name>.streamlit.app` URL.
   In Supabase, open **Authentication → URL Configuration**:
   - Set **Site URL** to the Streamlit app URL.
   - Add that URL with `/**` to **Redirect URLs**.
6. Restart/redeploy the app, then sign up and test it. If email confirmation
   is enabled, configure custom SMTP for reliable delivery; Supabase's default
   sender is restricted.

Knowledge bases created in an older Render/Chroma deployment are not migrated
automatically. Recreate them by uploading the original exports in the new app.
The Streamlit app's local filesystem is temporary; the Supabase database is the
persistent store.

Visitors using the deployment Groq key are limited per browser session and by
a deployment-wide in-process daily cap. The default limits are 5 requests per
session and 100 requests per day. The daily counter resets when the app
restarts or at the next local date boundary; it is a fair-use guard, not a
billing or abuse-prevention boundary.

## Privacy

- Parsing, analytics, embeddings, and vector search run in the app process.
- Saved knowledge bases persist in Supabase and are separated by the
  signed-in account.
- Uploaded files remain in server memory while the session is active; a saved
  knowledge base stores indexed message text and vectors in Supabase.
- Groq is called only after a visitor asks a question; only the question and
  retrieved evidence are sent for generation.
- Users can permanently delete a saved knowledge base from the Ask AI tab.

## Tech stack

Python, Streamlit, Supabase Auth/PostgreSQL/pgvector, Pandas, Plotly, FastEmbed,
multilingual MiniLM embeddings, and the Groq API.
