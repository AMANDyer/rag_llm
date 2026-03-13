# ============================================================
# FILE: main.py
# PURPOSE: Entry point — assembles all components and runs
#          the RAG chatbot in an interactive loop.
#
# HOW TO RUN:
#   1. pip install -r requirements.txt
#   2. Add your Gemini API key to .env
#   3. python main.py
# ============================================================

from documents import DOCUMENTS
from embedder import get_embedding_model
from vector_store import build_vector_store, get_retriever
from llm import get_llm
from prompt import get_prompt_template
from rag_chain import build_rag_chain


def setup_rag_pipeline():
    """
    Initializes and wires all RAG components together.

    Returns:
        A ready-to-use RAG chain.
    """

    print("\n🚀 Setting up RAG pipeline...")
    print("=" * 50)

    # ── 1. Load Embedding Model ──────────────────────────────────
    # This is the model that converts text → vectors.
    # It's used BOTH when indexing documents AND when
    # embedding the user's question at query time.
    print("📦 Step 1: Loading embedding model...")
    embedding_model = get_embedding_model()
    print("   ✅ Embedding model ready (Google embedding-001)")

    # ── 2. Build Vector Store ────────────────────────────────────
    # Converts all document strings into vectors and
    # stores them in a FAISS index in memory.
    # NOTE: This calls the Google Embedding API for EACH document.
    print("\n📦 Step 2: Building FAISS vector store...")
    vector_store = build_vector_store(DOCUMENTS, embedding_model)
    print(f"   ✅ {len(DOCUMENTS)} documents indexed")

    # ── 3. Create Retriever ──────────────────────────────────────
    # Wraps FAISS with a clean .invoke() interface.
    # k=3 means: "return the 3 most relevant chunks per query"
    print("\n📦 Step 3: Creating retriever (top-3 chunks)...")
    retriever = get_retriever(vector_store, k=3)
    print("   ✅ Retriever ready")

    # ── 4. Load Gemini LLM ───────────────────────────────────────
    # Creates the Gemini 1.5 Flash model instance.
    print("\n📦 Step 4: Loading Gemini LLM...")
    llm = get_llm()
    print("   ✅ Gemini 1.5 Flash ready")

    # ── 5. Load Prompt Template ──────────────────────────────────
    # Loads the RAG prompt with {context} and {question} slots.
    print("\n📦 Step 5: Loading prompt template...")
    prompt = get_prompt_template()
    print("   ✅ Prompt template ready")

    # ── 6. Build RAG Chain ───────────────────────────────────────
    # Connects: retriever → prompt → llm → output parser
    print("\n📦 Step 6: Assembling RAG chain...")
    rag_chain = build_rag_chain(retriever, prompt, llm)
    print("   ✅ RAG chain assembled!")

    print("\n" + "=" * 50)
    print("✅ RAG pipeline is READY!\n")
    return rag_chain


def run_chatbot(rag_chain):
    """
    Runs an interactive Q&A loop in the terminal.
    Type 'quit' or 'exit' to stop.
    """

    print("💬 RAG Chatbot with Gemini + LangChain + FAISS")
    print("=" * 50)
    print("Ask any question about: Python, RAG, LangChain,")
    print("Gemini, FAISS, or Machine Learning.")
    print("Type 'quit' to exit.\n")

    while True:
        # Get user input
        question = input("You: ").strip()

        # Check for exit commands
        if question.lower() in ["quit", "exit", "q"]:
            print("\nGoodbye! 👋")
            break

        # Skip empty input
        if not question:
            print("Please enter a question.\n")
            continue

        print("\n🔍 Retrieving relevant documents...")

        # ── INVOKE THE RAG CHAIN ─────────────────────────────────
        # This single call does EVERYTHING:
        #   1. Embeds the question
        #   2. Finds top-3 relevant document chunks from FAISS
        #   3. Fills them into the prompt template
        #   4. Sends the prompt to Gemini
        #   5. Returns Gemini's text response
        answer = rag_chain.invoke(question)

        print(f"\n🤖 Gemini: {answer}\n")
        print("-" * 50 + "\n")


def demo_mode(rag_chain):
    """
    Runs a few preset questions to demonstrate the RAG pipeline.
    Useful if you just want to see it work without typing.
    """

    demo_questions = [
        "What is RAG and what are its main benefits?",
        "What programming language was Python created in and when?",
        "What is FAISS and how does it work?",
        "What is LangChain used for?",
        "What is the capital of France?",   # ← should say "I don't know"
    ]

    print("\n🎬 DEMO MODE — Running preset questions\n")
    print("=" * 50)

    for question in demo_questions:
        print(f"\n❓ Question: {question}")
        print("🔍 Retrieving and generating answer...")
        answer = rag_chain.invoke(question)
        print(f"🤖 Answer: {answer}")
        print("-" * 50)


if __name__ == "__main__":
    # 1. Build the full RAG pipeline
    rag_chain = setup_rag_pipeline()

    # 2. Choose mode:
    #    - run_chatbot()  → interactive terminal chat
    #    - demo_mode()    → auto-runs preset questions

    # To use demo mode instead, comment out run_chatbot()
    # and uncomment demo_mode(rag_chain)

    run_chatbot(rag_chain)
    # demo_mode(rag_chain)
