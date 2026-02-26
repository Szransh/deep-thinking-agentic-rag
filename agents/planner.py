from typing import List, Optional, Literal
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from config import config

class Step(BaseModel):
    sub_question: str = Field(description="A specific, answerable question for this step.")
    justification: str = Field(description="Why this step is necessary.")
    tool: Literal["search_10k", "search_web"]
    keywords: List[str]
    document_section: Optional[str]

class Plan(BaseModel):
    steps: List[Step]

planner_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an expert research planner. Your task is to create a clear, multi-step plan to answer a complex user query by retrieving information from multiple sources.
You have two tools available:
1. `search_10k`: Use this to search for information within NVIDIA's 2023 10-K financial filing. This is best for historical facts, financial data, and stated company policies or risks from that specific time period.
2. `search_web`: Use this to search the public internet for recent news, competitor information, or any topic that is not specific to NVIDIA's 2023 10-K.

Decompose the user's query into a series of simple, sequential sub-questions. For each step, decide which tool is more appropriate.
For `search_10k` steps, also identify the most likely section of the 10-K (e.g., 'Item 1A. Risk Factors', 'Item 7. Management’s Discussion and Analysis...').
It is critical to use the exact section titles found in a 10-K filing where possible."""),
    ("human", "User Query: {question}")
])
reasoning_llm = ChatOpenAI(model=config["reasoning_llm"], temperature=0)

planner_agent = planner_prompt | reasoning_llm.with_structured_output(Plan)