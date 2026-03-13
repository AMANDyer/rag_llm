# ============================================================
# FILE: prompt.py
# PURPOSE: Define the PROMPT TEMPLATE sent to Gemini.
#
# WHY DO WE NEED A CUSTOM PROMPT?
#   Without a prompt template, the LLM just gets raw text
#   and may ignore the context or make things up.
#
#   A good RAG prompt tells the model:
#     1. "You are a helpful assistant."
#     2. "Here are relevant facts I found for you." (context)
#     3. "Answer ONLY based on these facts." (grounding instruction)
#     4. "Here is the user's question." (the actual question)
#
# HOW DOES {context} AND {question} GET FILLED?
#   LangChain automatically replaces:
#     {context}  → the retrieved document chunks (joined as text)
#     {question} → the user's actual question
#   This happens inside the RAG chain (see rag_chain.py).
# ============================================================

from langchain.prompts import PromptTemplate


def get_prompt_template():
    """
    Returns a LangChain PromptTemplate for RAG.

    The template has two variables:
        {context}  – filled with the retrieved document chunks
        {question} – filled with the user's question
    """

    # This is the exact text that gets sent to Gemini.
    # The {context} and {question} are placeholders.
    TEMPLATE = """You are a helpful and knowledgeable assistant.
Use ONLY the following retrieved context to answer the question.
If the answer is not found in the context, say:
"I don't have enough information to answer that question."

Do NOT make up information or use knowledge outside of the context below.

---- CONTEXT ----
{context}
-----------------

Question: {question}

Answer:"""

    # PromptTemplate wraps the string and knows which variables
    # to look for ({context} and {question}).
    prompt = PromptTemplate(
        template=TEMPLATE,
        input_variables=["context", "question"],
    )

    return prompt
