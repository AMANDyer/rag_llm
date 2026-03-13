# ============================================================
# FILE: vector_store.py
# PURPOSE: Build a FAISS vector store from our documents.
#
# WHAT IS A VECTOR STORE?
#   A vector store is a special database designed to store
#   and search vectors (embeddings) efficiently.
#
#   Think of it like this:
#   Normal DB:  "Find rows WHERE topic = 'Python'"   (exact match)
#   Vector DB:  "Find chunks SIMILAR TO this question" (semantic match)
#
# WHAT IS FAISS?
#   FAISS = Facebook AI Similarity Search.
#   It's a free library that runs locally (no server needed).
#   It stores all vectors in memory and uses math (cosine similarity
#   or dot product) to find the nearest vectors to a query.
#
# FLOW:
#   documents (text)
#       ↓  embedder converts each to a vector
#   vectors stored in FAISS index
#       ↓  later, when user asks a question:
#   question → vector → FAISS finds closest document vectors
#       ↓
#   top-k matching documents returned
# ============================================================

from langchain_community.vectorstores import FAISS
from langchain.schema import Document


def build_vector_store(raw_texts: list[str], embedding_model):
    """
    Takes a list of plain strings + an embedding model,
    and returns a FAISS vector store ready for searching.

    Parameters:
        raw_texts      – list of text strings (our knowledge base)
        embedding_model – the Google embedding model from embedder.py

    Returns:
        A FAISS vector store object with a .as_retriever() method.
    """

    # ── Step 1: Wrap strings in LangChain Document objects ──────
    #
    # LangChain's FAISS expects a list of Document objects,
    # not plain strings.
    #
    # A Document has:
    #   .page_content  → the actual text
    #   .metadata      → a dict for extra info (source, page, etc.)
    #
    # We give each document a "chunk" number as metadata.
    # In a real app you'd store filename, page number, URL, etc.
    documents = [
        Document(
            page_content=text,              # the actual text chunk
            metadata={"chunk": i}           # which chunk number it is
        )
        for i, text in enumerate(raw_texts)
    ]

    # ── Step 2: Build the FAISS index ───────────────────────────
    #
    # FAISS.from_documents() does THREE things at once:
    #   1. Calls embedding_model.embed_documents() on every Document
    #      → converts all text chunks to float vectors
    #   2. Stores those vectors in a FAISS index (in memory)
    #   3. Returns the FAISS object so we can search it later
    #
    # This is the most "expensive" step – it calls the Google
    # Embedding API once per document chunk.
    print(f"  → Embedding {len(documents)} document chunks...")
    vector_store = FAISS.from_documents(
        documents=documents,
        embedding=embedding_model,
    )
    print(f"  → FAISS index built successfully!")

    return vector_store


def get_retriever(vector_store, k: int = 3):
    """
    Converts the FAISS vector store into a LangChain Retriever.

    A Retriever is an object with a .invoke(question) method
    that returns the top-k most relevant Document objects.

    Parameters:
        vector_store – the FAISS object from build_vector_store()
        k            – how many chunks to retrieve per question
                       (3 means "get the 3 most relevant chunks")
    """

    # .as_retriever() wraps FAISS with the standard Retriever interface.
    # search_kwargs={"k": k} means "return top k results"
    retriever = vector_store.as_retriever(
        search_kwargs={"k": k}
    )
    return retriever
