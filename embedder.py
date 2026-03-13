
import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()


def get_embedding_model():
    """
    Returns a LangChain-compatible embedding model.

    This object has a method .embed_documents(list_of_texts)
    and .embed_query(single_text) that return vectors.
    """


    embedding_model = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )

    return embedding_model
