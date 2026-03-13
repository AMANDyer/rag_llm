# ============================================================
# FILE: documents.py
# PURPOSE: This file holds all the "knowledge" your RAG system
#          will search through when answering questions.
#
# In a real project, you might load this from:
#   - PDF files       → PyPDFLoader
#   - Web pages       → WebBaseLoader
#   - CSV/Excel       → CSVLoader
#   - Databases       → SQLDatabaseLoader
#
# For this tutorial, we hardcode the text directly.
# ============================================================

# Each string below is one "document chunk".
# Think of these as paragraphs from a textbook.
# The RAG system will find the MOST RELEVANT chunks
# for each question, and give them to Gemini as context.

DOCUMENTS = [
    # ── Python Basics ─────────────────────────────────────
    """Python is a high-level, interpreted programming language
    created by Guido van Rossum and first released in 1991.
    Python emphasizes code readability and uses indentation to
    define code blocks instead of curly braces.""",

    """Python supports multiple programming paradigms including
    procedural, object-oriented, and functional programming.
    It has a large standard library and a massive ecosystem
    of third-party packages available via pip.""",

    """Python is widely used in web development, data science,
    artificial intelligence, machine learning, automation,
    and scripting. Popular frameworks include Django and Flask
    for web development.""",

    # ── RAG Explanation ───────────────────────────────────
    """Retrieval-Augmented Generation (RAG) is an AI technique
    that combines a retrieval system with a language model.
    Instead of relying solely on the model's training data,
    RAG first searches a knowledge base for relevant documents,
    then feeds those documents as context to the LLM.""",

    """The main benefit of RAG is that it allows language models
    to answer questions about information they were never trained
    on. It also reduces hallucinations because the model is
    grounded in retrieved facts rather than guessing.""",

    """A RAG pipeline has 3 main steps:
    1. INDEXING  – Split documents into chunks, convert them to
                   vector embeddings, store in a vector database.
    2. RETRIEVAL – Convert the user's question into an embedding,
                   find the most similar document chunks.
    3. GENERATION – Feed the retrieved chunks + question to an
                    LLM to generate a grounded answer.""",

    # ── LangChain ─────────────────────────────────────────
    """LangChain is a Python framework for building applications
    powered by language models. It provides abstractions for
    document loaders, text splitters, embeddings, vector stores,
    and chains, making it easy to build RAG pipelines.""",

    """LangChain chains allow you to connect multiple components
    together. For example, a RetrievalQA chain automatically
    retrieves relevant documents and passes them to an LLM
    to generate an answer in one simple call.""",

    # ── Gemini ────────────────────────────────────────────
    """Google Gemini is a family of large language models (LLMs)
    developed by Google DeepMind. Gemini models are multimodal,
    meaning they can understand text, images, audio, and video.
    Gemini 1.5 Pro has a very large context window of 1 million tokens.""",

    """Gemini Flash is a lightweight, fast, and cost-efficient
    version of the Gemini family. It is ideal for RAG tasks
    where speed and cost matter. It is accessed via the
    Google Generative AI API.""",

    # ── Vector Databases ──────────────────────────────────
    """FAISS (Facebook AI Similarity Search) is an open-source
    library for efficient similarity search of dense vectors.
    It stores your document embeddings and lets you find
    the nearest neighbors to a query embedding very quickly.""",

    """Vector embeddings are numerical representations of text.
    Similar pieces of text will have similar embeddings
    (their vectors will be close together in space).
    This is how retrieval finds semantically related documents.""",

    # ── Machine Learning ──────────────────────────────────
    """Machine learning is a subset of artificial intelligence
    where systems learn patterns from data without being
    explicitly programmed. There are three main types:
    supervised, unsupervised, and reinforcement learning.""",
]
