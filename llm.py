# ============================================================
# FILE: llm.py
# PURPOSE: Set up the Gemini LLM (Large Language Model).
#
# ROLE IN RAG:
#   The LLM is the "brain" that WRITES the final answer.
#   It receives:
#       1. The retrieved document chunks (context)
#       2. The user's original question
#   And it generates a coherent, grounded answer.
#
# WHAT MODEL ARE WE USING?
#   "gemini-1.5-flash" — Google's fast, lightweight model.
#   It's free-tier friendly and great for RAG tasks.
#   Alternatives:
#       "gemini-1.5-pro"  → smarter, slower, higher cost
#       "gemini-2.0-flash" → newest fast model
#
# PARAMETERS EXPLAINED:
#   temperature=0.2
#     → Controls randomness/creativity of the output.
#     → Range: 0.0 (very focused, deterministic)
#              to 1.0 (very creative, random)
#     → For RAG (factual Q&A), low temperature (0.0–0.3)
#        is best so the model sticks to the retrieved facts.
# ============================================================

import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


def get_llm():
    """
    Returns a LangChain-compatible Gemini LLM instance.

    This object can be used directly in LangChain chains.
    It wraps the Google Generative AI API.
    """

    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",           # which Gemini model to use
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.2,                    # low = more factual answers
        max_output_tokens=1024,             # max length of the response
    )

    return llm
