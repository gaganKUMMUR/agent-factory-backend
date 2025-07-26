import os
import operator
from typing import TypedDict, Annotated, List
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor

# 1. Tool Definition
@tool
def write_story_section(prompt: str) -> str:
    '''Writes a section of a story based on a prompt.'''
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        raise ValueError("Missing GEMINI_API_KEY environment variable.")
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=gemini_key)
    return llm.invoke(prompt).content

@tool
def summarize_story(story: str) -> str:
    '''Summarizes a story.'''
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        raise ValueError("Missing GEMINI_API_KEY environment variable.")
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=gemini_key)
    return llm.invoke(f"Summarize the following story: {story}").content

# 2. Agent State
class AgentState(TypedDict):
    messages: Annotated[List[dict], operator.add]
    story_prompt: str
    story_section: str
    full_story: str
    summary: str

# 3. Create Story Writing Agent
def create_story_agent(llm):
    return create_react_agent(
        model=llm,
        tools=[write_story_section],
        prompt='''
You are a story writing assistant. Your task is to write a section of a story based on the given prompt.
Use the 'write_story_section' tool to write the section.
''',
        name="story_writer"
    )

def create_summary_agent(llm):
    return create_react_agent(
        model=llm,
        tools=[summarize_story],
        prompt='''
You are a summary assistant. Your task is to summarize story.
Use the 'summarize_story' tool to write the section.
''',
        name="summary_writer"
    )
# 4. Define required environment variables
def get_required_env_vars() -> list[str]:
    return ["GEMINI_API_KEY"]

# 5. Run Supervisor Graph
def run_graph(inputs: dict) -> dict:
    # Load environment variables
    for var in get_required_env_vars():
        if not os.getenv(var):
            raise ValueError(f"Missing environment variable: {var}")
    gemini_key = os.getenv("GEMINI_API_KEY")
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=gemini_key)

    # Create the agents
    story_writer = create_story_agent(llm)
    summary_writer = create_summary_agent(llm)

    # Create the supervisor using raw prompt string
    supervisor = create_supervisor(
        agents=[story_writer, summary_writer],
        model=llm,
        prompt='''
You are acting as a supervisor managing a story writing agent and a summary writing agent. 
The story writing agent can write sections of stories using the 'write_story_section' tool.
The summary writing agent can summarize stories using the 'summarize_story' tool.
You must guide the story writing agent by providing prompts to build a story with a beginning, rising action, climax, and resolution.
Once the story is complete, use the summary writing agent to summarize the story.
After the story is summarized, say 'finished'.
''',
    )
    graph = supervisor.compile()
    png_bytes = graph.get_graph().draw_mermaid_png()
    with open("graph.png","wb") as file:
        file.write(png_bytes)
    # Compile and run the graph
    return graph.invoke(inputs)

if __name__ == "__main__":
    # Example Usage
    inputs = {
    "messages": [
        {
        "role": "user",
        "content": "write a story on mickey mouse"
    }]}
    # inputs = {"story_prompt": "Write a beginning for a story about a dragon."}
    result = run_graph(inputs)
    print(result)