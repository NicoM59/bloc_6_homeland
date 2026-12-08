from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.app.openrouter_client import ask_llm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAG_PATH = PROJECT_ROOT / "rag_source"


@dataclass
class NumpyFallbackRetriever:
    documents: list[Any]
    embeddings_matrix: np.ndarray
    embeddings_model: Any
    k: int = 4

    def invoke(self, query: str) -> list[Any]:
        if not self.documents or self.embeddings_matrix.size == 0:
            return []

        query_vec = np.asarray(
            self.embeddings_model.embed_query(query),
            dtype=np.float32,
        )
        query_norm = np.linalg.norm(query_vec)
        if query_norm == 0.0:
            return self.documents[: self.k]

        doc_norms = np.linalg.norm(self.embeddings_matrix, axis=1)
        denom = np.maximum(doc_norms * query_norm, 1e-12)
        scores = (self.embeddings_matrix @ query_vec) / denom

        top_indices = np.argsort(scores)[::-1][: self.k]
        return [self.documents[int(idx)] for idx in top_indices]


@dataclass
class FallbackVectorStore:
    documents: list[Any]
    embeddings_matrix: np.ndarray
    embeddings_model: Any

    def as_retriever(self, search_kwargs: dict[str, Any] | None = None) -> NumpyFallbackRetriever:
        k = 4
        if search_kwargs and "k" in search_kwargs:
            k = int(search_kwargs["k"])
        return NumpyFallbackRetriever(
            documents=self.documents,
            embeddings_matrix=self.embeddings_matrix,
            embeddings_model=self.embeddings_model,
            k=k,
        )


def load_documents() -> list[Any]:
    docs: list[Any] = []

    if not RAG_PATH.exists():
        return docs

    for file in RAG_PATH.glob("**/*.txt"):
        loader = TextLoader(str(file), encoding="utf-8")
        docs.extend(loader.load())

    for file in RAG_PATH.glob("**/*.md"):
        loader = TextLoader(str(file), encoding="utf-8")
        docs.extend(loader.load())

    return docs


@dataclass
class SimpleLocalRAG:
    vectorstore: Any

    def invoke(self, inputs: dict[str, str]) -> dict[str, Any]:
        query = inputs.get("query", "").strip()

        if not query:
            return {
                "result": "Please provide a question.",
                "source_documents": [],
            }

        retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4})
        source_documents = retriever.invoke(query)

        if not source_documents:
            return {
                "result": "I could not find relevant project information in the local knowledge base.",
                "source_documents": [],
            }

        context_blocks = []
        for i, doc in enumerate(source_documents, start=1):
            text = doc.page_content.strip().replace("\n", " ")
            context_blocks.append(f"[Source {i}] {text}")

        context_text = "\n\n".join(context_blocks)

        fallback_answer = (
            "Based on the local project knowledge base, here is the most relevant information:\n\n"
            f"{context_text}\n\n"
            "Summary:\n"
            "This project is framed as a non-diagnostic mental health triage system. "
            "It is intended to support early signal detection from text, prioritize potentially higher-risk cases, "
            "and assist human review rather than replace clinical judgment."
        )

        system_prompt = (
            "You are a helpful assistant for a non-diagnostic mental health NLP triage project. "
            "Answer clearly, concisely, and accurately using ONLY the provided context. "
            "Briefly note that this is a non-diagnostic screening/triage tool rather than clinical diagnosis."
        )

        user_prompt = f"Context:\n{context_text}\n\nQuestion:\n{query}"

        try:
            llm_answer = ask_llm(user_prompt, system_prompt=system_prompt).strip()
            answer = llm_answer if llm_answer else fallback_answer
        except Exception:
            answer = fallback_answer

        return {
            "result": answer,
            "source_documents": source_documents,
        }


def build_qa_chain() -> SimpleLocalRAG | None:
    docs = load_documents()

    if not docs:
        return None

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
    )

    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    try:
        vectorstore: Any = FAISS.from_documents(chunks, embeddings)
    except (ImportError, OSError):
        chunk_texts = [chunk.page_content for chunk in chunks]
        matrix = np.asarray(embeddings.embed_documents(chunk_texts), dtype=np.float32)
        vectorstore = FallbackVectorStore(
            documents=chunks,
            embeddings_matrix=matrix,
            embeddings_model=embeddings,
        )

    return SimpleLocalRAG(vectorstore=vectorstore)