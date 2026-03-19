from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser


def format_docs(docs):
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
