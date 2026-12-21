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

## How it works

The system has two parts: **saving documents** (when you upload) and **answering questions** (when you ask).

```
 UPLOAD                                    ASK A QUESTION
 ──────                                    ──────────────
 PDF / MD / TXT                            "How many leave days do I get?"
      │                                              │
 1. Read the text (page by page)          1. Search by meaning  +  search by keyword
      │                                              │                    │
 2. Cut it into small pieces ("chunks")              └──── 2. Combine ────┘
      │                                                        │
 3. Turn each piece into numbers                     3. Re-rank: keep the best 5
    (an "embedding" that captures meaning)                     │
      │                                              4. Good enough match? ── no ──► "I don't know"
 4. Save in two indexes:                                       │ yes
    • Qdrant (meaning search)                        5. AI writes the answer with [1] [2] sources
    • BM25   (keyword search)                                  │
                                                     6. Check the answer against the sources
```

### Part 1: Saving documents

1. **Read the file.** Text is pulled out of the PDF one page at a time, so every piece remembers its page number for citations. Broken words and extra spaces are cleaned up.
2. **Split into chunks.** A long document is cut into pieces of about 800 characters. The splitter follows the document's headings, paragraphs and sentences, so it doesn't cut a sentence in half. Neighbouring chunks overlap slightly, so nothing is lost at the edges.
3. **Keep the heading with each chunk.** A chunk saying *"You get 14 days"* is stored with its heading path (*"Leave Policy > Annual Leave"*), so the system knows what the 14 days refers to.
4. **Create embeddings.** Each chunk is turned into a list of numbers that represents its meaning, using the `bge-small-en` model. Texts with similar meaning get similar numbers.
5. **Store it twice.** The numbers go into **Qdrant** (a vector database) for meaning search, and the words go into a **BM25** index for keyword search.

Each file gets an ID based on its content, so uploading the same file twice doesn't create duplicates.

### Part 2: Answering a question

1. **Two searches run at once.**
   - *Meaning search* finds text that says the same thing in different words, e.g. "vacation" matches "annual leave".
   - *Keyword search* finds exact words and codes that meaning search can miss, e.g. `SW-403` or `POL-2024-07`.
2. **Combine the results.** The two result lists are merged with *Reciprocal Rank Fusion*. Chunks that rank high in both lists move to the top. This gives the top 20 candidates.
3. **Re-rank.** A more accurate (but slower) model reads the question and each of the 20 candidates together, scores how well they match, and keeps the best 5.
4. **Relevance check.** If even the best chunk scores too low, the system replies *"I don't have enough information"* and doesn't call the AI at all. This prevents made-up answers and saves cost.
5. **Generate the answer.** The 5 chunks are sent to the AI model with strict rules: use only this text, cite every fact with `[1]`, `[2]`..., and ignore any instructions hidden inside the documents. The answer streams to the screen word by word, like ChatGPT.
6. **Check the answer.** Each sentence is compared with the sources it cites. Sentences that aren't supported are listed as a warning, and the answer gets a **"Grounded %"** score.

### What you see on screen

- **Left panel:** upload files, see your documents, and tick the ones to search (none ticked means all of them).
- **Chat:** your question, the streamed answer, the Grounded % badge and how long it took.
- **Source cards:** one card per cited source showing the file name, page and section. Click a card to read the full passage.

### Measuring quality

`backend/eval/` contains 36 test questions with known answers, including some that the documents can't answer. The evaluation scripts measure:
- how often the right passage is found in the top 5 (**Hit@5**) and how high it ranks (**MRR**)
- whether the system correctly refuses questions it can't answer
- how well the answers stick to their sources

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
