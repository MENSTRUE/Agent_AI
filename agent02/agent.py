from google.adk.agents import LlmAgent
import arxiv
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
import asyncio
from dotenv import load_dotenv

load_dotenv() 

APP_NAME = "APP_DOCUMENT" # New App Name
USER_ID = "user01"
SESSION_ID_BASE = "session01" # New Base Session ID

def get_paper_with_keyword(keyword: str, limit: int) -> dict:
    """
    Retrieves a list of paper name that is contain the keyword based on the title of the paper only.

    Args:
        kerword (str): The keyword for the title's paper that want to be searched.
        limit (int): The limit of the list that want to be queried. The recommendation is 10.

    Returns:
        dict: status and the list of paper or error message.
    """
    try:
        search = arxiv.Search(
                query=f'ti:{keyword}',
                max_results=limit
            )
        
        papers = []

        for result in search.results():
            papers.append(result.title)

        return {"status": "success", "list_of_papers": papers}
    
    except Exception as e:
        return {
            "status": "error",
            "error_message": f"An unexpected error occurred: {e}"
        }

#print(get_paper_with_keyword('cybersecurity',10))


root_agent = LlmAgent(
     name="paper_search",
    model="gemini-2.0-flash",
    description=(
        "An agent that searches for academic papers by keyword from arxiv"
    ),
    instruction=(
        "When provided with a keyword, search for academic papers with titles containing that keyword using 'get_paper_with_keyword' for most recent papers with 10 as limit. If not, then ask about what we want to find."
    ),
    tools=[get_paper_with_keyword]
)

async def session_declaration():
    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=SESSION_ID_BASE
    )
    runner = Runner(
        agent=root_agent, # The agent we want to run
        app_name=APP_NAME,   # Associates runs with our app
        session_service=session_service # Uses our session manager
    )
    return session, runner

async def call_agent_async(query: str):
    sess, run = await session_declaration()
    """Sends a query to the agent and prints the final response."""
    print(f"\n>>> User Query: {query}")

    # Prepare the user's message in ADK format
    content = types.Content(role='user', parts=[types.Part(text=query)])

    final_response_text = "Agent did not produce a final response." # Default

    # Key Concept: run_async executes the agent logic and yields Events.
    # We iterate through events to find the final answer.
    async for event in run.run_async(user_id=USER_ID, session_id=SESSION_ID_BASE, new_message=content):
        # You can uncomment the line below to see *all* events during execution
        print(f"  [Event] Author: {event.author}, Type: {type(event).__name__}, Final: {event.is_final_response()}, Content: {event.content}")

        # Key Concept: is_final_response() marks the concluding message for the turn.
        ''''''
        if event.is_final_response():
            if event.content and event.content.parts:
                # Assuming text response in the first part
                print(event.content.parts)
                final_response_text = event.content.parts[0].text
            elif event.actions and event.actions.escalate: # Handle potential errors/escalations
                final_response_text = f"Agent escalated: {event.error_message or 'No specific message.'}"
            # Add more checks here if needed (e.g., specific error codes)
            break # Stop processing events once the final response is found
    
    print(f"<<< Agent Response: {final_response_text}")
    

if __name__ == "__main__":
    # This allows the async main function to be run
    asyncio.run(call_agent_async('Find me a paper about Natural Language Processing'))
