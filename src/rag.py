"""
src/rag.py
──────────
LangChain RAG pipeline with FAISS in-memory vector store.
Wraps all LLM calls with Langfuse callback for observability.
"""

from __future__ import annotations

import os
import logging
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langfuse.callback import CallbackHandler as LangfuseCallbackHandler

load_dotenv()

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
DOCS_PATH = Path(__file__).parent.parent / "docs" / "employee_handbook.txt"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
TOP_K = 3

# ── Prompt ───────────────────────────────────────────────────────────────────
RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a helpful HR assistant for Scraper. "
                "Answer the user's question using ONLY the context provided below. "
                "If the answer is not in the context, say you don't know. "
                "Keep answers concise and conversational (2–4 sentences max) "
                "because your response will be spoken aloud.\n\n"
                "Context:\n{context}"
            ),
        ),
        ("human", "{question}"),
    ]
)


# ── Vector store – built once at startup ────────────────────────────────────
@lru_cache(maxsize=1)
def _build_vector_store() -> FAISS:
    """Load document, chunk it, embed with OpenAI, store in FAISS."""
    logger.info("Building FAISS vector store from %s …", DOCS_PATH)

    loader = TextLoader(str(DOCS_PATH), encoding="utf-8")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    logger.info("Split into %d chunks.", len(chunks))

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = FAISS.from_documents(chunks, embeddings)

    logger.info("FAISS vector store ready ✓")
    return vector_store


def _get_langfuse_handler() -> LangfuseCallbackHandler | None:
    """Return a Langfuse callback if keys are configured, else None."""
    secret = os.getenv("LANGFUSE_SECRET_KEY")
    public = os.getenv("LANGFUSE_PUBLIC_KEY")
    host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

    if not (secret and public):
        logger.warning("Langfuse keys not set — tracing disabled.")
        return None

    return LangfuseCallbackHandler(
        secret_key=secret,
        public_key=public,
        host=host,
    )


def _format_docs(docs) -> str:
    return "\n\n---\n\n".join(d.page_content for d in docs)


# ── Public API ───────────────────────────────────────────────────────────────
def init_rag() -> None:
    """Pre-warm the vector store. Call once at server startup."""
    _build_vector_store()


async def retrieve_context(query: str) -> str:
    """
    Run a RAG query and return the LLM answer as a plain string.

    Parameters
    ----------
    query : str
        The user's transcribed question.

    Returns
    -------
    str
        A concise, spoken-friendly answer grounded in the knowledge base.
    """
    try:
        vector_store = _build_vector_store()
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": TOP_K},
        )

        llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.2,
            streaming=True,
        )

        chain = (
            {"context": retriever | _format_docs, "question": RunnablePassthrough()}
            | RAG_PROMPT
            | llm
            | StrOutputParser()
        )

        callbacks = []
        langfuse_handler = _get_langfuse_handler()
        if langfuse_handler:
            callbacks.append(langfuse_handler)

        logger.info("Running RAG chain for query: %r", query)
        answer: str = await chain.ainvoke(query, config={"callbacks": callbacks})
        logger.info("RAG answer: %r", answer[:120])
        return answer

    except Exception as exc:  # noqa: BLE001
        logger.exception("RAG pipeline error for query %r: %s", query, exc)
        return (
            "I'm sorry, I encountered an error retrieving that information. "
            "Please try again."
        )
