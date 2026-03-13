# ============================================================
# FILE: rag_chain.py
# PURPOSE: Wire all components together into a RAG pipeline.
#
# THE FULL FLOW:
#
#   User question: "What is RAG?"
#         │
#         ▼
#   [Embedder] converts question → vector
#         │
#         ▼
#   [FAISS] finds top-k most similar document vectors
#         │
#         ▼
#   [Retrieved Docs] e.g. 3 text chunks about RAG
#         │
#         ▼
#   [PromptTemplate] inserts docs as {context} + question as {question}
#         │
#         ▼
#   [Gemini LLM] reads the prompt and generates an answer
#         │
#         ▼
#   Final answer returned to user ✅
#
# LCEL (LangChain Expression Language):
#   LangChain uses the | (pipe) operator to connect components.
#   It works like Unix pipes:
#       input → component_1 → component_2 → output
#
#   The chain below: retriever | prompt | llm | output_parser
# ============================================================

from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser


def format_docs(docs):
    """
    Helper function to convert a list of Document objects
    into a single plain-text string.

    The retriever returns: [Document("text1"), Document("text2"), ...]
    The prompt needs:       "text1\n\ntext2\n\n..."

    Parameters:
        docs – list of LangChain Document objects

    Returns:
        A single string with all document texts joined by newlines.
    """
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(retriever, prompt_template, llm):
    """
    Builds and returns the full RAG chain using LCEL (pipe syntax).

    Parameters:
        retriever       – FAISS retriever (from vector_store.py)
        prompt_template – PromptTemplate (from prompt.py)
        llm             – Gemini LLM (from llm.py)

    Returns:
        A runnable chain. Call it with: chain.invoke("your question")
    """

    # ── UNDERSTANDING THE CHAIN ──────────────────────────────────
    #
    # The chain is built with the | (pipe) operator.
    # Each step's output becomes the next step's input.
    #
    # Step 1: {"context": retriever | format_docs,
    #          "question": RunnablePassthrough()}
    #
    #   This is a PARALLEL step that builds a dict with two keys:
    #
    #   "context":
    #     - retriever.invoke(question)  → finds top-k Documents
    #     - format_docs(documents)      → joins them into one string
    #     - result stored as "context"
    #
    #   "question":
    #     - RunnablePassthrough() means "just pass the input as-is"
    #     - so the original question string is stored as "question"
    #
    #   After this step we have:
    #   {
    #     "context":  "RAG is... FAISS is... embeddings are...",
    #     "question": "What is RAG?"
    #   }
    #
    # Step 2: | prompt_template
    #   Takes the dict above and fills in {context} and {question}
    #   in the prompt template string.
    #   Result: a fully formed prompt string ready for the LLM.
    #
    # Step 3: | llm
    #   Sends the prompt to Gemini.
    #   Result: an AIMessage object containing Gemini's response.
    #
    # Step 4: | StrOutputParser()
    #   Extracts just the text string from the AIMessage object.
    #   Result: a plain string — the final answer! ✅

    rag_chain = (
        {
            # Retrieve relevant docs and format them as a string
            "context": retriever | format_docs,

            # Pass the user question through unchanged
            "question": RunnablePassthrough(),
        }
        | prompt_template      # Fill the prompt template
        | llm                  # Send to Gemini
        | StrOutputParser()    # Extract text from the response
    )

    return rag_chain
