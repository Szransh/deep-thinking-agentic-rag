from typing import List
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.documents import Document

web_search_tool = TavilySearchResults(k=3)

def web_search_function(query: str) -> List[Document]:
    results = web_search_tool.invoke({"query": query})
    return [
        Document(
            page_content=res["content"],
            metadata={"source": res["url"]}
        )
        for res in results
    ]