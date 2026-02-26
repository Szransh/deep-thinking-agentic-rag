import json
from typing import Dict, List
from rich.console import Console
from rich.pretty import pprint as rprint
from langchain_core.documents import Document

from agents.planner import planner_agent
from agents.query_rewriter import query_rewriter_agent
from agents.distiller import distiller_agent
from agents.reflection import reflection_agent
from agents.policy import policy_agent
from agents.retrieval_supervisor import retrieval_supervisor_agent

from retrieval.web_search import web_search_function
from graph.state import RAGState, PastStep
from config import config

console = Console()

# These will be injected later from build_graph
hybrid_search = None
vector_search_only = None
bm25_search_only = None
rerank_documents_function = None
format_docs = None


def inject_retrieval_functions(hybrid, vector_only, bm25_only, reranker, formatter):
    global hybrid_search, vector_search_only, bm25_search_only, rerank_documents_function, format_docs
    hybrid_search = hybrid
    vector_search_only = vector_only
    bm25_search_only = bm25_only
    rerank_documents_function = reranker
    format_docs = formatter


def get_past_context_str(past_steps: List[PastStep]) -> str:
    return "\n\n".join([
        f"Step {s['step_index']}: {s['sub_question']}\nSummary: {s['summary']}"
        for s in past_steps
    ])


def plan_node(state: RAGState) -> Dict:
    if state.get("plan") is not None and state.get("current_step_index", 0) > 0:
        console.print(f"--- 🧠: Proceeding to Step {state['current_step_index'] + 1} ---")
        return {}

    console.print("--- 🧠: Generating Initial Research Plan ---")
    plan = planner_agent.invoke({"question": state["original_question"]})
    rprint(plan)

    return {"plan": plan, "current_step_index": 0, "past_steps": []}


def retrieval_node(state: RAGState) -> Dict:
    current_step_index = state["current_step_index"]
    current_step = state["plan"].steps[current_step_index]

    console.print(f"--- 🔍: Retrieving from 10-K (Step {current_step_index + 1}) ---")

    past_context = get_past_context_str(state["past_steps"])
    rewritten_query = query_rewriter_agent.invoke({
        "sub_question": current_step.sub_question,
        "keywords": current_step.keywords,
        "past_context": past_context
    })

    retrieval_decision = retrieval_supervisor_agent.invoke({"sub_question": rewritten_query})

    if retrieval_decision.strategy == "vector_search":
        retrieved_docs = vector_search_only(
            rewritten_query,
            section_filter=current_step.document_section,
            k=config["top_k_retrieval"]
        )
    elif retrieval_decision.strategy == "keyword_search":
        retrieved_docs = bm25_search_only(rewritten_query, k=config["top_k_retrieval"])
    else:
        retrieved_docs = hybrid_search(
            rewritten_query,
            section_filter=current_step.document_section,
            k=config["top_k_retrieval"]
        )

    return {"retrieved_docs": retrieved_docs}


def web_search_node(state: RAGState) -> Dict:
    current_step_index = state["current_step_index"]
    current_step = state["plan"].steps[current_step_index]

    console.print(f"--- 🌐: Searching Web (Step {current_step_index + 1}) ---")

    past_context = get_past_context_str(state["past_steps"])
    rewritten_query = query_rewriter_agent.invoke({
        "sub_question": current_step.sub_question,
        "keywords": current_step.keywords,
        "past_context": past_context
    })

    retrieved_docs = web_search_function(rewritten_query)
    return {"retrieved_docs": retrieved_docs}


def rerank_node(state: RAGState) -> Dict:
    console.print("--- 🎯: Reranking Documents ---")

    current_step_index = state["current_step_index"]
    current_step = state["plan"].steps[current_step_index]

    reranked_docs = rerank_documents_function(
        current_step.sub_question,
        state["retrieved_docs"]
    )

    return {"reranked_docs": reranked_docs}


def compression_node(state: RAGState) -> Dict:
    console.print("--- ✂️: Distilling Context ---")

    current_step_index = state["current_step_index"]
    current_step = state["plan"].steps[current_step_index]

    context = format_docs(state["reranked_docs"])

    synthesized_context = distiller_agent.invoke({
        "question": current_step.sub_question,
        "context": context
    })

    return {"synthesized_context": synthesized_context}


def reflection_node(state: RAGState) -> Dict:
    console.print("--- 🤔: Reflecting on Findings ---")

    current_step_index = state["current_step_index"]
    current_step = state["plan"].steps[current_step_index]

    summary = reflection_agent.invoke({
        "sub_question": current_step.sub_question,
        "context": state["synthesized_context"]
    })

    new_past_step = {
        "step_index": current_step_index + 1,
        "sub_question": current_step.sub_question,
        "retrieved_docs": state["reranked_docs"],
        "summary": summary
    }

    return {
        "past_steps": state["past_steps"] + [new_past_step],
        "current_step_index": current_step_index + 1
    }


from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from agents.planner import reasoning_llm


def final_answer_node(state: RAGState) -> Dict:
    console.print("--- ✅: Generating Final Answer with Citations ---")

    final_context = ""

    for i, step in enumerate(state["past_steps"]):
        final_context += f"\n--- Findings from Research Step {i+1} ---\n"

        for doc in step["retrieved_docs"]:
            source = doc.metadata.get("section") or doc.metadata.get("source")
            final_context += f"Source: {source}\nContent: {doc.page_content}\n\n"

    final_answer_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert financial analyst."),
        ("human", "Original Question: {question}\n\nContext:\n{context}")
    ])

    final_answer_agent = final_answer_prompt | reasoning_llm | StrOutputParser()

    final_answer = final_answer_agent.invoke({
        "question": state["original_question"],
        "context": final_context
    })

    return {"final_answer": final_answer}