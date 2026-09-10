# ChatScope AI

A Streamlit WhatsApp chat analyzer with local TF-IDF retrieval and optional Groq generation.

## Setup (PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

Add your Groq key to `.env`, or paste it into the app sidebar. Do not commit `.env`.

## Free-first design

Analytics, parsing, search, word clouds, and TF-IDF retrieval run locally. Groq is optional and subject to the limits of your Groq account.
