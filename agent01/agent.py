from google.adk.agents import LlmAgent
from google.adk.tools import google_search

root_agent = LlmAgent(
     name="paper_search",
    model="gemini-2.0-flash",
    description=(
        "An agent that searches for papers by keyword from google search."
    ),
    instruction=(
        "When provided with a keyword, search for academic papers with titles containing that keyword in google. If not, then ask about what we want to find."
    ),
    tools=[google_search]
)
