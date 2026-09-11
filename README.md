🚀 ChatScope AI

ChatScope AI is an intelligent WhatsApp Chat Analyzer built with Streamlit, featuring detailed chat analytics, local semantic search, TF-IDF-based retrieval, and optional AI-powered insights using Groq LLMs.

Transform exported WhatsApp conversations into actionable insights, discover conversation patterns, explore participant behavior, and chat with your chat history using Retrieval-Augmented Generation (RAG).

✨ Features
📊 Advanced Chat Analytics
Total messages, words, media, and links
Most active users analysis
Daily and monthly activity trends
Busiest days and hours
Conversation heatmaps
Emoji usage statistics
Message frequency visualizations
☁️ Word Cloud Generation
Most frequently used words
Stopword removal support
Beautiful word cloud visualization
🔍 Semantic Chat Search
Local TF-IDF retrieval engine
Search conversations using natural language queries
No external API required
Fast and privacy-friendly
🤖 AI-Powered Chat Assistant (Optional)
Powered by Groq LLMs
Ask questions about your chat history
Summarization of conversations
Context-aware responses using retrieved chat messages
🔒 Privacy First
Runs entirely on your machine
Chat data never leaves your system
Analytics and retrieval work completely offline
Groq integration is optional
⚡ Free by Default
Core analytics: ✅ Free
Word clouds: ✅ Free
Search & retrieval: ✅ Free
Chat exploration: ✅ Free
AI summaries: Optional Groq API
🏗️ Tech Stack
Category	TechnologyFrontend	Streamlit
Language	Python
Retrieval	TF-IDF
NLP	NLTK
Visualization	Matplotlib, Seaborn, Plotly
Word Clouds	WordCloud
AI (Optional)	Groq API
Data Processing	Pandas
📸 Key Use Cases
Personal Analytics

Understand your messaging habits, activity patterns, and communication style.

Group Chat Insights

Analyze engagement levels, active participants, and discussion trends.

Chat Search Engine

Instantly retrieve relevant messages from large conversations.

AI Chat Memory

Ask questions like:

"What did we discuss about the internship project?"

"Summarize conversations from January."

"Who talks the most in this group?"

"What were the key decisions made?"

🚀 Installation
Clone Repository
Shell
1
git clone https://github.com/your-username/chatscope-ai.git
2
cd chatscope-ai
Show more lines
Create Virtual Environment
PowerShell
PowerShell
1
python -m venv venv
2
.\venv\Scripts\Activate.ps1
Show more lines
Install Dependencies
PowerShell
1
python -m pip install -r requirements.txt
Show more lines
Configure Environment
PowerShell
1
Copy-Item .env.example .env
Show more lines

Add your Groq API key inside .env:

PowerShell
env isn’t fully supported. Syntax highlighting is based on PowerShell.
1
GROQ_API_KEY=your_api_key_here
Show more lines

You can also provide the API key directly from the app sidebar.

Run Application
PowerShell
1
streamlit run app.py
Show more lines
📂 Exporting WhatsApp Chats
Open WhatsApp
Select any chat or group
Click Export Chat
Choose Without Media
Save the .txt file
Upload it into ChatScope AI
🧠 How Retrieval Works

ChatScope AI uses a lightweight local Retrieval-Augmented Generation (RAG) pipeline:

Plain Text
1
WhatsApp Chat
2
│
3
▼
4
Text Cleaning
5
│
6
▼
7
TF-IDF Vectorization
8
│
9
▼
10
Similarity Search
11
│
12
▼
13
Relevant Messages
14
│
15
▼
16
(Optional)
17
Groq LLM Response
Show more lines

This approach keeps search fast, inexpensive, and privacy-friendly.

🔐 Security & Privacy
No data is stored permanently.
Chat files remain local to your machine.
No third-party database required.
Groq API is only used when explicitly enabled.
Never commit your .env file to GitHub.

Add the following to .gitignore:

.ignore
1
.env
2
venv/
3
__pycache__/
4
.streamlit/
Show more lines
🎯 Future Roadmap
 Hybrid Search (TF-IDF + Embeddings)
 Multi-chat analysis
 Sentiment analysis
 Relationship insights
 Topic modeling
 PDF report export
 Advanced RAG with vector database
 Voice-based chat interaction
🤝 Contributing

Contributions, feature requests, and suggestions are welcome.

Fork the repository
Create a feature branch
Commit changes
Submit a Pull Request
⭐ Why ChatScope AI?

Most WhatsApp analyzers stop at basic charts.

ChatScope AI combines Analytics + Search + RAG + AI Insights into a single privacy-friendly application that helps you understand and interact with your chat history in a smarter way.

👨‍💻 Author
Archit Dogra

AI Engineer | Agentic AI Developer | Full Stack AI Enthusiast

GitHub: Archit0720
LinkedIn: ad0720
