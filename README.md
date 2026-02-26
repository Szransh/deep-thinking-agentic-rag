![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![LangGraph](https://img.shields.io/badge/Agent%20Framework-LangGraph-purple)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-Research%20Prototype-orange)
![Embeddings](https://img.shields.io/badge/Embeddings-OpenAI-blue)
![Retrieval](https://img.shields.io/badge/Retrieval-Hybrid%20RRF-red)
![Architecture](https://img.shields.io/badge/Design-Agentic%20RAG-black)

# 🧠 DeepThinking Agentic RAG — Elite Architecture Edition

DeepThinking Agentic RAG is a research-grade implementation of a **planner-driven, multi-step Retrieval-Augmented Generation (RAG)** system designed for deep analytical reasoning across structured financial filings and live web intelligence.

Unlike traditional single-pass RAG pipelines, this architecture introduces structured planning, adaptive routing, hybrid retrieval, precision reranking, and iterative reflection to support complex analytical workflows.

---

# ✨ Overview

DeepThinking Agentic RAG moves beyond basic question-answering systems.

Instead of performing a single retrieval and generation step, the system behaves more like a research analyst:

Plan → Retrieve → Reflect → Decide → Iterate → Synthesize

The architecture is designed to support multi-hop reasoning, structured research tasks, and grounded analytical outputs.

---

# 🧭 Philosophy

Traditional RAG answers questions.

DeepThinking Agentic RAG conducts research.

The system decomposes complex problems into smaller analytical steps, retrieves targeted evidence, evaluates progress, and produces a final grounded synthesis.

---

# 🔬 Research Motivation

Standard RAG pipelines often struggle with:

* Multi-hop reasoning across documents
* Context fragmentation in long filings
* Retrieval drift and irrelevant passages
* Highly structured financial documents
* Dynamic external information sources

DeepThinking Agentic RAG introduces a **Deep Thinking Loop**, allowing an agent to:

1. Decompose complex questions into logical sub-steps
2. Dynamically select tools (internal filings or web intelligence)
3. Retrieve and refine evidence iteratively
4. Reflect on intermediate findings
5. Decide when sufficient grounding has been achieved

---

# 🧱 Architecture Overview

The system is organized into layered components:

User Query → Planner Agent → Tool Router → Retrieval Layer → Reranker → Context Distiller → Reflection Agent → Policy Agent → Final Answer Generator

Key architectural layers include:

* Planning Layer
* Retrieval Layer
* Semantic Precision Layer
* Reflection and Policy Layer
* Output Synthesis Layer

---

# ⚙️ Core System Components

## 🧠 Planner Agent

The Planner Agent creates a structured research plan by:

* Defining sequential sub-questions
* Selecting the appropriate tool for each step
* Suggesting relevant filing sections

This transforms an ambiguous user request into an executable analytical pipeline.

---

## 🔎 Hybrid Retrieval Layer

Financial filings require both semantic and lexical retrieval.

The hybrid retrieval system combines:

* Vector Search (ChromaDB with OpenAI embeddings) for semantic recall
* BM25 ranking for exact terminology matching
* Reciprocal Rank Fusion (RRF) to merge results

This reduces both semantic drift and keyword blindness.

---

## 🎯 Cross-Encoder Reranking

Model used:

cross-encoder/ms-marco-MiniLM-L-6-v2

Vector retrieval gathers broad candidates, while the cross-encoder performs deep semantic scoring to select only high-signal passages for downstream reasoning.

---

## ✂️ Context Distiller

The Context Distiller compresses retrieved passages into a concise structured narrative:

* Removes redundancy
* Preserves critical signals
* Reduces prompt overload

---

## 🤔 Reflection Agent

After each reasoning step, the system records structured memory:

PastStep:

* sub_question
* summary
* retrieved_docs

Reflection enables cumulative reasoning rather than isolated retrieval events.

---

## 🚦 Policy Agent

The Policy Agent determines whether the system should continue researching or finalize the answer.

Possible outcomes:

* CONTINUE_PLAN
* FINISH

This prevents infinite loops and simulates analytical judgment.

---

## ✅ Final Answer Generator

The final stage synthesizes findings into:

* Multi-paragraph grounded analysis
* Cross-source reasoning
* Evidence-based conclusions

---

# 📊 Evaluation Framework

The system uses the RAGAs evaluation suite with the following metrics:

* Faithfulness
* Context Precision
* Context Recall
* Answer Correctness

Evaluation compares:

Baseline RAG vs DeepThinking Agentic RAG

---

# 📁 Repository Structure

```
deepthinking-agentic-rag/
│
├── app.py
├── config.py
├── requirements.txt
├── .env.example
│
├── agents/        # Planner, Policy, Reflection, Supervisor
├── ingestion/     # 10-K parsing pipeline
├── retrieval/     # Hybrid search + reranker
├── graph/         # LangGraph orchestration
└── evaluation/    # RAGAs evaluation
```

---

# 🚀 Quick Start

## 1️⃣ Clone Repository

```
git clone https://github.com/Szransh/deepthinking-agentic-rag.git
cd deepthinking-agentic-rag
```

## 2️⃣ Create Environment (Python 3.11+)

```
python3.11 -m venv .venv
source .venv/bin/activate
```

## 3️⃣ Install Dependencies

```
pip install -r requirements.txt
```

## 4️⃣ Configure API Keys

Create a `.env` file:

```
OPENAI_API_KEY=
LANGSMITH_API_KEY=
TAVILY_API_KEY=
```

## 5️⃣ Run Application

```
python app.py
```

Execution pipeline:

1. Downloads NVIDIA 10-K filing
2. Builds hybrid retrieval index
3. Executes reasoning graph
4. Generates grounded analytical answer
5. Runs RAGAs evaluation

---

# 🧪 Example Analytical Query

Based on NVIDIA's 2023 10-K filing, identify competition risks.
Then analyze AMD's 2024 AI chip strategy and explain how it impacts NVIDIA.

---

# 🧩 Design Principles

* Retrieval as decision-making
* Explicit structured reasoning
* Iterative synthesis over single-pass generation
* Modular agent architecture
* Research reproducibility

---

# 🔐 Security

API keys are loaded through environment variables.

Never commit secrets or `.env` files to version control.

---

# 📦 Key Dependencies

* LangGraph
* LangChain
* ChromaDB
* Sentence Transformers
* RAGAs
* Tavily Search
* BeautifulSoup

---

# 📈 Future Research Directions

* Multi-document planning graphs
* Long-term reasoning memory
* Knowledge-graph augmentation
* Retrieval confidence calibration
* Self-critique loops
* Streaming reasoning traces

---

# 📄 License

MIT License.

---

# ⭐ Acknowledgements

This project builds upon:

* LangChain ecosystem
* OpenAI APIs
* Tavily Search
* RAGAs evaluation framework

---

# 🧑‍🔬 Closing Note

DeepThinking Agentic RAG demonstrates how modern LLM systems can evolve from passive retrieval pipelines into structured analytical research agents by combining planning, adaptive retrieval, and iterative reasoning to produce grounded, high-confidence synthesis.
