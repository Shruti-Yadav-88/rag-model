import os
import numpy as np
import pymupdf4llm
from mistralai.client import Mistral
from sentence_transformers import SentenceTransformer, CrossEncoder

# ---------------------------------------------------------------------------
# 1. DOCUMENT EXTRACTION (PyMuPDF4LLM)
# ---------------------------------------------------------------------------
def load_and_parse_pdf(pdf_path: str) -> str:
    # Converts PDF layout directly into LLM-optimized Markdown
    return pymupdf4llm.to_markdown(pdf_path)


# ---------------------------------------------------------------------------
# 2. CHUNKING
# ---------------------------------------------------------------------------
def chunk_text(text: str, chunk_size: int = 400, overlap: int = 50) -> list[str]:
    words = text.split()
    chunks = []t
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks


# ---------------------------------------------------------------------------
# 3. FIRST-STAGE RETRIEVAL (Dense Embedding Vector Search)
# ---------------------------------------------------------------------------
class VectorRetriever:
    def __init__(self, chunks: list[str]):
        self.chunks = chunks
        self.model = SentenceTransformer("BAAI/bge-small-en-v1.5")
        self.embeddings = self.model.encode(chunks, normalize_embeddings=True)

    def retrieve(self, query: str, top_k: int = 10) -> list[str]:
        query_vec = self.model.encode(query, normalize_embeddings=True)
        scores = np.dot(self.embeddings, query_vec)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [self.chunks[i] for i in top_indices]


# ---------------------------------------------------------------------------
# 4. SECOND-STAGE RETRIEVAL (Reranker)
# ---------------------------------------------------------------------------
class Reranker:
    def __init__(self):
        self.model = CrossEncoder("BAAI/bge-reranker-base")

    def rank(self, query: str, docs: list[str], top_n: int = 3) -> list[str]:
        pairs = [[query, doc] for doc in docs]
        scores = self.model.predict(pairs)
        ranked_indices = np.argsort(scores)[::-1][:top_n]
        return [docs[i] for i in ranked_indices]


# ---------------------------------------------------------------------------
# 5. RAG PIPELINE (Mistral AI Generation)
# ---------------------------------------------------------------------------
class RAGPipeline:
    def __init__(self, pdf_path: str, mistral_api_key: str):
        print("Parsing PDF...")
        raw_text = load_and_parse_pdf(pdf_path)
        chunks = chunk_text(raw_text)

        print(f"Indexing {len(chunks)} chunks...")
        self.retriever = VectorRetriever(chunks)
        self.reranker = Reranker()
        self.client = Mistral(api_key=mistral_api_key)

    def query(self, question: str) -> str:
        # Step A: Coarse Dense Retrieval
        initial_docs = self.retriever.retrieve(question, top_k=10)

        # Step B: Fine Cross-Encoder Reranking
        reranked_docs = self.reranker.rank(question, initial_docs, top_n=3)

        # Step C: Construct Augmented Context
        context = "\n\n---\n\n".join(reranked_docs)
        prompt = f"""You are an academic assistant. Answer the question accurately using only the provided context.

Context:
{context}

Question: {question}
Answer:"""

        # Step D: Mistral Generation
        response = self.client.chat.complete(
            model="mistral-small-latest",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        return response.choices[0].message.content


# ---------------------------------------------------------------------------
# EXECUTION EXAMPLE
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pdf_path = "6. Physics Grade 12_hlufw8m.pdf"
    mistral_api_key = os.environ.get("MISTRAL_API_KEY")

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if not mistral_api_key:
        raise RuntimeError("Set MISTRAL_API_KEY before running this script.")

    rag = RAGPipeline(pdf_path=pdf_path, mistral_api_key=mistral_api_key)
    answer = rag.query("What is the difference between scalar and vector quantities in physics?")
    print("\nAnswer:\n", answer)