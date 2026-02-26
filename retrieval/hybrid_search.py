import re
import uuid
import numpy as np
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from rank_bm25 import BM25Okapi

def build_hybrid_retrieval(documents, text_splitter, embedding_function, clean_path):

    section_pattern = r"(?im)^\s*(ITEM\s+\d+[A-Z]?\.?\s+.*)$"
    raw_text = documents[0].page_content

    section_titles = re.findall(section_pattern, raw_text)
    sections_content = re.split(r"(?im)^\s*ITEM\s+\d+[A-Z]?\.?.*$", raw_text)
    final_contents = [c.strip() for c in sections_content if c.strip()]

    doc_chunks_with_metadata = []

    for title, content in zip(section_titles, final_contents[1:]):
        section_chunks = text_splitter.split_text(content)

        for chunk in section_chunks:
            doc_chunks_with_metadata.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "section": title,
                        "source_doc": clean_path,
                        "id": str(uuid.uuid4())
                    }
                )
            )

    advanced_vector_store = Chroma.from_documents(
        documents=doc_chunks_with_metadata,
        embedding=embedding_function
    )

    tokenized_corpus = [
        re.findall(r"\b\w+\b",(doc.metadata["section"]+" "+doc.page_content).lower())
        for doc in doc_chunks_with_metadata
    ]

    doc_ids = [doc.metadata["id"] for doc in doc_chunks_with_metadata]
    doc_map = {doc.metadata["id"]: doc for doc in doc_chunks_with_metadata}

    bm25 = BM25Okapi(tokenized_corpus)

    def vector_search_only(query, section_filter=None, k=10):
        filter_dict = {"section":section_filter} if section_filter else None
        return advanced_vector_store.similarity_search(query,k=k,filter=filter_dict)

    def bm25_search_only(query,k=10):
        tokenized_query = re.findall(r"\b\w+\b", query.lower())
        scores = bm25.get_scores(tokenized_query)
        top_idx = np.argsort(scores)[::-1][:k]
        return [doc_map[doc_ids[i]] for i in top_idx]

    def hybrid_search(query, section_filter=None, k=10):
        bm25_docs = bm25_search_only(query,k)
        semantic_docs = vector_search_only(query,section_filter,k)

        ranked_lists = [
            [d.metadata["id"] for d in bm25_docs],
            [d.metadata["id"] for d in semantic_docs]
        ]

        rrf_scores={}
        for lst in ranked_lists:
            for i,doc_id in enumerate(lst):
                rrf_scores.setdefault(doc_id,0)
                rrf_scores[doc_id]+=1/(i+61)

        sorted_ids=sorted(rrf_scores.keys(),key=lambda x:rrf_scores[x],reverse=True)
        return [doc_map[i] for i in sorted_ids[:k]]

    return hybrid_search, vector_search_only, bm25_search_only