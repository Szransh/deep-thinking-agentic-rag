from typing import List
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document

def build_reranker(model_name, top_n):

    reranker = CrossEncoder(model_name)

    def rerank_documents_function(query: str, documents: List[Document]) -> List[Document]:
        if not documents:
            return []

        pairs = [(query, doc.page_content) for doc in documents]
        scores = reranker.predict(pairs)

        doc_scores = list(zip(documents, scores))
        doc_scores.sort(key=lambda x: x[1], reverse=True)

        reranked_docs = [doc for doc, score in doc_scores[:top_n]]
        return reranked_docs

    return rerank_documents_function