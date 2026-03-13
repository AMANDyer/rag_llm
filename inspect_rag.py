# ============================================================
# FILE: inspect_rag.py
# PURPOSE: A transparency tool — shows you EXACTLY what
#          the RAG system is doing at each step.
#
# Run this to see:
#   - What documents got retrieved for a question
#   - What the final prompt to Gemini looks like
#   - The raw answer from Gemini
#
# HOW TO RUN:  python inspect_rag.py
# ============================================================

from documents import DOCUMENTS
from embedder import get_embedding_model
from vector_store import build_vector_store, get_retriever
from llm import get_llm
from prompt import get_prompt_template
from rag_chain import format_docs


def inspect_retrieval(question: str, retriever):
    """Shows which documents were retrieved for a question."""

    print(f"\n{'='*60}")
    print(f"❓ QUESTION: {question}")
    print(f"{'='*60}")

    # Manually call the retriever (same as what the chain does)
    retrieved_docs = retriever.invoke(question)

    print(f"\n📄 TOP {len(retrieved_docs)} RETRIEVED CHUNKS:")
    for i, doc in enumerate(retrieved_docs, 1):
        print(f"\n  Chunk #{i} (index {doc.metadata['chunk']}):")
        print(f"  {'-'*50}")
        print(f"  {doc.page_content.strip()}")

    return retrieved_docs


def inspect_prompt(question: str, retrieved_docs, prompt_template):
    """Shows the exact prompt that gets sent to Gemini."""

    context_text = format_docs(retrieved_docs)

    # Manually fill in the prompt template
    filled_prompt = prompt_template.format(
        context=context_text,
        question=question,
    )

    print(f"\n📝 FINAL PROMPT SENT TO GEMINI:")
    print(f"{'='*60}")
    print(filled_prompt)
    print(f"{'='*60}")

    return filled_prompt


def inspect_answer(question: str, llm, filled_prompt):
    """Shows Gemini's raw response."""

    print(f"\n🤖 GEMINI'S ANSWER:")
    print(f"{'='*60}")
    response = llm.invoke(filled_prompt)

    # response is an AIMessage; .content gives the text
    print(response.content)
    print(f"{'='*60}")


if __name__ == "__main__":
    # ── Setup ────────────────────────────────────────────────────
    print("🔧 Setting up components...")
    embedding_model = get_embedding_model()
    vector_store = build_vector_store(DOCUMENTS, embedding_model)
    retriever = get_retriever(vector_store, k=3)
    llm = get_llm()
    prompt_template = get_prompt_template()

    # ── Inspect a question step by step ─────────────────────────
    question = "How does RAG work and what are its steps?"

    # Step 1: See what was retrieved
    retrieved_docs = inspect_retrieval(question, retriever)

    # Step 2: See the final prompt
    filled_prompt = inspect_prompt(question, retrieved_docs, prompt_template)

    # Step 3: See the answer
    inspect_answer(question, llm, filled_prompt)
