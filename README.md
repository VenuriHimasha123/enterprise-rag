# Enterprise RAG

Chat with your own documents. Upload PDFs, Markdown or text files, ask questions in plain English, and get answers that point to the exact file, page and section they came from.

## What it does

1. **You upload documents**, for example company policies, manuals or reports.
2. **You ask a question**, such as *"How many annual leave days do I get?"*
3. **The system finds the most relevant parts** of your documents.
4. **An AI model writes the answer** using only those parts, with numbered sources like `[1]`.
5. **You can click a source** to see the original text it came from.

If the answer isn't in your documents, it says *"I don't have enough information"* instead of making something up.

## Why it's useful

- **Saves time.** No need to search through long PDFs by hand.
- **Trustworthy answers.** Every answer shows its sources, so you can check it.
- **Fewer made-up answers.** It refuses when the documents don't cover the question, and it flags any sentence that may not be supported.
- **Private.** It can run fully on your own computer with a local AI model (Ollama), so your documents never leave your machine.
- **Flexible.** It works with local models or hosted ones like OpenAI or Groq.

Example uses: an HR policy assistant, an IT helpdesk bot, searching internal knowledge, or studying from lecture notes.

## How it works (simply)

- **Search by meaning and by keyword.** It finds text that means the same thing as your question, and also exact matches like policy codes (`POL-2024-07`).
- **Re-ranking.** A second model picks the best 5 matches out of the top 20.
- **Answer with citations.** The AI is told to use only those passages and to cite them.
- **Safety checks.** The answer is checked against the sources and shown with a "Grounded %" badge.

## How to use it

You need Python 3.11+, Node.js 20+, and [Ollama](https://ollama.com) (run `ollama pull llama3` once).

**1. Start the backend**
```bash
cd backend
python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
pip install -e ".[ml,dev]"
copy ..\.env.example .env         # Mac/Linux: cp ../.env.example .env
uvicorn rag.api.main:app --port 8000
```

**2. Start the frontend** (in a new terminal)
```bash
cd frontend
npm install
npm run dev
```

**3. Open http://localhost:5173**, upload the files in `backend/sample_docs/`, and ask a question.

**Or run everything with Docker:**
```bash
docker compose up --build         # then open http://localhost:3000
```

To use OpenAI instead of Ollama, edit `.env`:
```
RAG_LLM_BASE_URL=https://api.openai.com/v1
RAG_LLM_API_KEY=sk-...
RAG_LLM_MODEL=gpt-4o-mini
```

## Built with

Python · FastAPI · Qdrant · BM25 · Sentence-Transformers · React · TypeScript · Tailwind CSS · Docker · GitHub Actions
