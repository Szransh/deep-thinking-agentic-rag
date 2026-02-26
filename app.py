# ---------------- MAIN APP ENTRY ----------------

import os
from rich.console import Console
from rich.markdown import Markdown

from config import config
from ingestion.download_10k import download_and_parse_10k

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from retrieval.hybrid_search import build_hybrid_retrieval
from retrieval.reranker import build_reranker

from graph.build_graph import build_graph
from graph.nodes import inject_retrieval_functions

console = Console()

# ---------------- DOWNLOAD DATA ----------------

data_dir = config["data_dir"]
url_10k = "https://www.sec.gov/Archives/edgar/data/1045810/000104581023000017/nvda-20230129.htm"

raw_path = os.path.join(data_dir, "nvda_10k_2023_raw.html")
clean_path = os.path.join(data_dir, "nvda_10k_2023_clean.txt")

download_and_parse_10k(url_10k, raw_path, clean_path)

# ---------------- LOAD DOCUMENT ----------------

loader = TextLoader(clean_path, encoding="utf-8")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)

doc_chunks = text_splitter.split_documents(documents)

embedding_function = OpenAIEmbeddings(
    model=config["embedding_model"]
)

# ---------------- BASELINE RAG ----------------

baseline_vector_store = Chroma.from_documents(
    documents=doc_chunks,
    embedding=embedding_function
)

baseline_retriever = baseline_vector_store.as_retriever(
    search_kwargs={"k": 3}
)

template = """You are an AI financial analyst. Answer based only on context:
{context}

Question: {question}
"""

prompt = ChatPromptTemplate.from_template(template)

llm = ChatOpenAI(
    model=config["fast_llm"],
    temperature=0
)

def format_docs(docs):
    return "\n\n---\n\n".join(doc.page_content for doc in docs)

baseline_rag_chain = (
    {"context": baseline_retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

complex_query_adv = (
    "Based on NVIDIA's 2023 10-K filing, identify their key risks related to competition. "
    "Then, find recent news (post-filing, from 2024) about AMD's AI chip strategy "
    "and explain how this new strategy addresses NVIDIA's risks."
)

# baseline_result = baseline_rag_chain.invoke(complex_query_adv)

# console.print("--- BASELINE RAG OUTPUT ---")
# console.print(Markdown(baseline_result))

# ---------------- HYBRID RETRIEVAL BUILD ----------------

hybrid_search, vector_search_only, bm25_search_only = build_hybrid_retrieval(
    documents,
    text_splitter,
    embedding_function,
    clean_path
)

rerank_documents_function = build_reranker(
    config["reranker_model"],
    config["top_n_rerank"]
)

# Inject functions into graph nodes
inject_retrieval_functions(
    hybrid_search,
    vector_search_only,
    bm25_search_only,
    rerank_documents_function,
    format_docs
)

# ---------------- BUILD GRAPH ----------------

deep_thinking_rag_graph = build_graph()

# ---------------- EXECUTION ----------------

final_state = None
graph_input = {"original_question": complex_query_adv}

print("--- Invoking Deep Thinking RAG Graph ---")

for chunk in deep_thinking_rag_graph.stream(
    graph_input,
    stream_mode="values"
):
    final_state = chunk

print("\n--- Graph Stream Finished ---")

console.print("--- FINAL ANSWER ---")
console.print(Markdown(final_state["final_answer"]))

# ---------------- EVALUATION ----------------

# from evaluation.ragas_eval import run_ragas_evaluation

# run_ragas_evaluation(
#     baseline_retriever,
#     complex_query_adv,
#     baseline_result,
#     final_state
# )