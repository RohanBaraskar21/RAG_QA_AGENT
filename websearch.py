import requests
import os

def web_search(query, max_results=3, tavily_key=None):
    """
    Perform a web search using the Tavily API and return a list of results.
    Each result is a dict with 'title', 'snippet', and 'url'.
    """
    api_key = tavily_key or os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("Tavily API key is required.")
    url = "https://api.tavily.com/search"
    payload = {
        "query": query,
        "max_results": max_results,
        "api_key": api_key
    }
    response = requests.post(url, json=payload)
    response.raise_for_status()
    data = response.json()
    results = []
    for item in data.get("results", []):
        results.append({
            "title": item.get("title", ""),
            "snippet": item.get("snippet", ""),
            "url": item.get("url", "")
        })
    return results
