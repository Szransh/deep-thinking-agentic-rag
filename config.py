# ---------------- ENV SETUP + CONFIG ----------------

import os
from getpass import getpass
from pprint import pprint
from dotenv import load_dotenv


load_dotenv()



os.getenv("OPENAI_API_KEY")
os.getenv("LANGSMITH_API_KEY")
os.getenv("TAVILY_API_KEY")

os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "Advanced-Deep-Thinking-RAG-v2"

config = {
    "data_dir": "./data",
    "vector_store_dir": "./vector_store",
    "llm_provider": "openai",
    "reasoning_llm": "gpt-4o",
    "fast_llm": "gpt-4o-mini",
    "embedding_model": "text-embedding-3-small",
    "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "max_reasoning_iterations": 7,
    "top_k_retrieval": 10,
    "top_n_rerank": 3,
}

os.makedirs(config["data_dir"], exist_ok=True)
os.makedirs(config["vector_store_dir"], exist_ok=True)

print("Environment and configuration set up successfully.")
pprint(config)