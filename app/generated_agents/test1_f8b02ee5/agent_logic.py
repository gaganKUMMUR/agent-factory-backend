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
    """Writes a section of a story based on a prompt."""
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        raise ValueError("Missing GEMINI_API_KEY environment variable.")
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=gemini_key)
    return llm.invoke(prompt).content

# 2. Agent State
class AgentState(TypedDict):
    messages: Annotated[List[dict], operator.add]
    story_prompt: str
    story_section: str
    full_story: str

# 3. Create Story Writing Agent
def create_story_agent(llm):
    return create_react_agent(
        model=llm,
        tools=[write_story_section],
        prompt="""
You are a story writing assistant. Your task is to write a section of a story based on the given prompt.
Use the 'write_story_section' tool to write the section.
Prompt: {story_prompt}
""",
        name="story_writer"
    )

# 4. Run Supervisor Graph
def run_graph(inputs: dict) -> dict:
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        raise ValueError("Missing GEMINI_API_KEY environment variable.")
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=gemini_key)

    # Create the agent
    story_writer = create_story_agent(llm)

    # Create the supervisor using raw prompt string
    supervisor = create_supervisor(
        agents=[story_writer],
        model=llm,
        prompt="""
You are acting as a supervisor managing a story writing agent. 
The agent can write sections of stories using the 'write_story_section' tool.
You must guide it by providing prompts to build a story with a beginning, rising action, climax, and resolution.
Once the story is complete, say 'finished'.
""",
    )

    # Compile and run the graph
    graph = supervisor.compile()
    png_bytes = graph.get_graph().draw_mermaid_png()
    with open("graph.png","wb") as file:
        file.write(png_bytes)
    return graph.invoke(inputs)

# 5. Run Script
if __name__ == "__main__":
    initial_prompt = "Write a story about a lone astronaut exploring a newly discovered planet."
    inputs = {
        "messages": [{"role": "user", "content": initial_prompt}],
        "story_prompt": initial_prompt,
        "story_section": "",
        "full_story": ""
    }
    output = run_graph(inputs)
    print(output)
