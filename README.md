```md
# 🧠 DeepThinking Agentic RAG
![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![LangGraph](https://img.shields.io/badge/Agent%20Framework-LangGraph-purple)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-Research%20Prototype-orange)
![Embeddings](https://img.shields.io/badge/Embeddings-OpenAI-blue)
![Retrieval](https://img.shields.io/badge/Retrieval-Hybrid%20RRF-red)

---

## ✨ Overview

**DeepThinking Agentic RAG** is a research-oriented implementation of a **planner-driven, multi-step Retrieval-Augmented Generation system** designed for deep analytical reasoning across structured financial filings and live web intelligence.

Unlike traditional single-pass RAG pipelines, this system introduces:

- Structured planning agents
- Adaptive retrieval supervision
- Hybrid semantic + keyword search
- Cross-encoder reranking
- Iterative reasoning with reflection
- Policy-based termination
- Automated evaluation using RAGAs

The goal is to explore how agentic reasoning architectures can improve **multi-hop retrieval, evidence grounding, and analytical synthesis**.

---

## 🔬 Research Motivation

Standard RAG systems often struggle with:

- multi-step reasoning
- dynamic context selection
- query reformulation
- retrieval drift
- structured documents (e.g., SEC filings)

This project proposes a **Deep Thinking Loop** where the agent behaves like a research analyst:

1. Decompose a complex question into sub-questions  
2. Choose appropriate tools dynamically  
3. Retrieve and refine evidence iteratively  
4. Reflect on findings  
5. Decide whether to continue or finalize  

---

## 🧱 Architecture Overview

```

User Query
│
▼
🧠 Planner Agent
│
▼
🔀 Tool Router
├── Internal 10-K Retrieval
└── Web Search (Tavily)
│
▼
🎯 Cross-Encoder Reranker
│
▼
✂️ Context Distiller
│
▼
🤔 Reflection Agent
│
▼
🚦 Policy Agent (Continue / Finish)
│
▼
✅ Final Answer Generator

```

---

## ⚙️ Core Components

### 🧠 Planner Agent
Creates a structured multi-step research plan.

Each step defines:
- sub-question
- keywords
- target tool
- likely document section

---

### 🔎 Retrieval Layer

Hybrid retrieval combines:

| Method | Purpose |
|---|---|
| Vector Search (Chroma) | semantic similarity |
| BM25 | exact keyword retrieval |
| RRF Fusion | robust ranking |

Financial filings contain both structured headers and dense narrative text — hybrid retrieval ensures recall and precision.

---

### 🎯 Cross-Encoder Reranking

Model:
```

cross-encoder/ms-marco-MiniLM-L-6-v2

```

Used to:

- score semantic relevance at the sentence level
- improve grounding before generation

---

### 🤖 Adaptive Retrieval Supervisor

A reasoning agent decides whether to use:

- vector search
- keyword search
- hybrid search

based on query structure.

---

### 🔁 Reflection Loop

Maintains structured research memory:

```

PastStep:

* sub_question
* summary
* retrieved_docs

```

Each iteration improves future retrieval context.

---

### 🚦 Policy Agent

Evaluates research progress and decides:

```

CONTINUE_PLAN
or
FINISH

```

Prevents infinite loops and ensures efficient reasoning.

---

## 📊 Evaluation Framework

Evaluation is performed using **RAGAs**, measuring:

- Context Precision
- Context Recall
- Faithfulness
- Answer Correctness

The system compares:

```

Baseline RAG vs DeepThinking Agentic RAG

```

to quantify improvements.

---

## 📁 Project Structure

```

deepthinking-agentic-rag/
│
├── app.py
├── config.py
├── requirements.txt
├── .env.example
│
├── agents/
├── ingestion/
├── retrieval/
├── graph/
└── evaluation/

````

---

## 🚀 Quick Start

### 1️⃣ Clone Repository

```bash
git clone https://github.com/<your-username>/deepthinking-agentic-rag.git
cd deepthinking-agentic-rag
````

---

### 2️⃣ Create Virtual Environment (Python 3.11+)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

---

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 4️⃣ Add API Keys

Create `.env` in project root:

```
OPENAI_API_KEY=
LANGSMITH_API_KEY=
TAVILY_API_KEY=
```

Keys are automatically loaded via environment variables.

---

### 5️⃣ Run the System

```bash
python app.py
```

The system will:

* download NVIDIA 10-K filing
* build vector and hybrid retrieval indexes
* execute multi-step reasoning graph
* generate final grounded answer
* run RAGAs evaluation

---

## 🧪 Example Query

```
Based on NVIDIA's 2023 10-K filing, identify their key risks related to competition.
Then analyze AMD's 2024 AI chip strategy and explain how it impacts NVIDIA.
```

---

## 🧠 Design Principles

* Explicit reasoning over implicit chain-of-thought
* Retrieval as a decision-making process
* Iterative evidence synthesis
* Modular agent architecture
* Research reproducibility

---

## 📈 Why Hybrid Retrieval?

Financial documents mix:

* structured headings (`ITEM 1A`)
* narrative analysis
* exact terminology

Hybrid retrieval mitigates:

```
semantic drift
+
keyword blindness
```

---

## 🔐 Security

API keys are never stored in code.

They are loaded from:

```
.env
```

Ensure `.env` is listed in `.gitignore`.

---

## 🧩 Key Dependencies

* LangGraph
* LangChain
* OpenAI
* ChromaDB
* Sentence Transformers
* RAGAs
* Tavily Search
* BeautifulSoup

---

## 🧑‍🔬 Future Research Directions

Potential enhancements:

* multi-document planning agents
* financial knowledge graph augmentation
* retrieval confidence weighting
* self-critique and verification loops
* streaming reasoning traces
* long-term agent memory

---

## 📄 License

MIT License.

---

## ⭐ Acknowledgements

This project builds upon:

* LangChain ecosystem
* OpenAI APIs
* Tavily Search
* RAGAs evaluation framework

---

## 💡 Author Notes

This repository represents an exploration into **deep-thinking agentic RAG architectures**, bridging structured reasoning with adaptive retrieval and iterative synthesis.

The system is designed as a research prototype demonstrating how modern LLM agents can move beyond single-shot retrieval into **multi-step analytical workflows**.

```
```
