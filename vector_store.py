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
    documents = [
        Document(
            page_content=text,              # the actual text chunk
            metadata={"chunk": i}           # which chunk number it is
        )
        for i, text in enumerate(raw_texts)
    ]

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

    retriever = vector_store.as_retriever(
        search_kwargs={"k": k}
    )
    return retriever
