# 🔍 RAG Project with LangChain + Gemini + FAISS

A complete, beginner-friendly Retrieval-Augmented Generation (RAG)
pipeline built with LangChain, Google Gemini, and FAISS.

---

## 📁 Project Structure

```
rag_gemini/
│
├── .env               ← Your secret API key (never commit this!)
├── requirements.txt   ← Python packages to install
│
├── documents.py       ← Your knowledge base (text chunks)
├── embedder.py        ← Converts text → vectors (Google embedding-001)
├── vector_store.py    ← Stores vectors in FAISS, creates retriever
├── llm.py             ← Gemini 1.5 Flash language model setup
├── prompt.py          ← RAG prompt template for Gemini
├── rag_chain.py       ← Wires all components into one pipeline
│
├── main.py            ← Run this! Interactive chatbot
└── inspect_rag.py     ← Debug tool: see each step in detail
```

---

## ⚙️ Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get your Gemini API key
1. Go to https://aistudio.google.com/app/apikey
2. Click **"Create API Key"**
3. Copy the key

### 3. Add the key to `.env`
```
GOOGLE_API_KEY=your_actual_key_here
```

### 4. Run the chatbot
```bash
python main.py
```

---

## 🧠 How RAG Works (The Big Picture)

```
Your Documents
    │
    │  (1) INDEXING — done once at startup
    ▼
[Embedding Model]  →  converts each text chunk into a vector
    │
    ▼
[FAISS Vector Store]  →  stores all vectors for fast search
    │
    │  (2) RETRIEVAL — done for every question
    │
User Question  →  [Embedding Model]  →  question vector
                         │
                         ▼
                  [FAISS] finds top-3 most similar document vectors
                         │
                         ▼
                  Retrieved Document Chunks (the context)
    │
    │  (3) GENERATION — done for every question
    ▼
[Prompt Template]  →  fills {context} and {question}
    │
    ▼
[Gemini LLM]  →  reads context + question, writes answer
    │
    ▼
Final Answer ✅
```

---

## 📄 File-by-File Explanation

### `documents.py`
Your **knowledge base** — the text the chatbot knows about.
In a real project, replace this with PDF/web loaders.

### `embedder.py`
Creates a **Google embedding model** that converts any text
into a 768-dimensional float vector. Similar texts → similar vectors.

### `vector_store.py`
- Wraps documents in LangChain `Document` objects
- Calls the embedder to vectorize all chunks
- Stores vectors in **FAISS** (an in-memory vector database)
- Returns a **retriever** that finds top-k relevant chunks

### `llm.py`
Sets up **Gemini 1.5 Flash** via LangChain's `ChatGoogleGenerativeAI`.
`temperature=0.2` keeps answers factual and grounded.

### `prompt.py`
Defines the **prompt template** sent to Gemini.
Instructs it to ONLY use the retrieved context to answer.
This prevents hallucinations.

### `rag_chain.py`
Connects everything with **LCEL** (LangChain Expression Language):
```python
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt_template
    | llm
    | StrOutputParser()
)
```
One `.invoke(question)` call runs the entire pipeline.

### `main.py`
Assembles all components and starts an **interactive chatbot** loop.

### `inspect_rag.py`
Shows you every intermediate step for debugging — what was retrieved,
what the prompt looked like, and what Gemini returned.

---

## 💡 Common Customizations

| Goal | What to change |
|------|---------------|
| Use your own documents | Edit `documents.py` or use PDF/web loaders |
| Return more context | Change `k=3` to `k=5` in `vector_store.py` |
| Smarter answers | Change to `gemini-1.5-pro` in `llm.py` |
| More creative answers | Increase `temperature` (0.5–0.8) in `llm.py` |
| Save FAISS index to disk | Use `vector_store.save_local("index")` |

---

## 🔑 Key Concepts

| Term | Meaning |
|------|---------|
| **RAG** | Retrieve relevant docs before generating an answer |
| **Embedding** | A list of numbers representing text meaning |
| **FAISS** | Fast similarity search over embeddings |
| **Retriever** | Component that finds relevant docs for a query |
| **LLM** | Large Language Model (here: Gemini) |
| **LCEL** | LangChain's pipe `\|` syntax for chaining components |
| **PromptTemplate** | A reusable prompt with `{variable}` placeholders |
