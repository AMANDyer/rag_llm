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
