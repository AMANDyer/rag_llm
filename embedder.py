# ============================================================
# FILE: embedder.py
# PURPOSE: Create the "embedding model" — the component
#          that converts text into vectors (lists of numbers).
#
# WHY DO WE NEED THIS?
#   Computers can't compare "meaning" of sentences directly.
#   But they CAN compare numbers.
#   An embedding model converts:
#       "What is Python?" → [0.12, -0.45, 0.87, ...]
#   Two sentences with similar meaning will produce
#   vectors that are numerically close to each other.
#   This is how we find relevant documents for a question.
#
# WHAT MODEL ARE WE USING?
#   "models/embedding-001" from Google.
#   This is Google's text embedding model, available
#   for free through the Gemini API.
# ============================================================

import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# load_dotenv() reads your .env file and sets GOOGLE_API_KEY
# as an environment variable so libraries can access it.
load_dotenv()


def get_embedding_model():
    """
    Returns a LangChain-compatible embedding model.

    This object has a method .embed_documents(list_of_texts)
    and .embed_query(single_text) that return vectors.
    """

    # GoogleGenerativeAIEmbeddings is LangChain's wrapper
    # around Google's embedding API.
    #
    # model="models/embedding-001"
    #   → This is the specific Google embedding model name.
    #   → It converts text → a 768-dimensional float vector.
    #
    # google_api_key=os.getenv("GOOGLE_API_KEY")
    #   → Reads the API key from the environment (set by .env).
    embedding_model = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )

    return embedding_model
