import os
import operator
from typing import TypedDict, Annotated, List
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor
import json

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

@tool
def analyze_characters(story: str) -> str:
    '''Analyze the characters in the story'''
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        raise ValueError("Missing GEMINI_API_KEY environment variable.")
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=gemini_key)
    return llm.invoke(f"Analyze the main characters of the following story: {story}").content

# 2. Agent State
class AgentState(TypedDict):
    messages: Annotated[List[dict], operator.add]
    story_prompt: str
    story_section: str
    full_story: str
    summary: str
    character_analysis: str

# 3. Create Story Writing Agent
def create_story_agent(llm):
    return create_react_agent(
        model=llm,
        tools=[write_story_section],
        prompt='''
You are a story writing assistant. Your task is to write a section of a story based on the given prompt.
Use the 'write_story_section' tool to write the section.
Prompt: {story_prompt}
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
Story: {full_story}
''',
        name="summary_writer"
    )

def create_character_analysis_agent(llm):
    return create_react_agent(
        model=llm,
        tools=[analyze_characters],
        prompt='''
You are a character analysis expert. Your task is to analyze the characters in a story.
Use the 'analyze_characters' tool to analyze the characters.
Story: {full_story}
''',
        name="character_analyzer"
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
    character_analyzer = create_character_analysis_agent(llm)

    # Create the supervisor using raw prompt string
    supervisor = create_supervisor(
        agents=[story_writer, summary_writer, character_analyzer],
        model=llm,
        prompt='''
You are acting as a supervisor managing a story writing agent, a summary writing agent and a character analysis agent. 
The story writing agent can write sections of stories using the 'write_story_section' tool.
The summary writing agent can summarize stories using the 'summarize_story' tool.
The character analysis agent can analyze the characters using the 'analyze_characters' tool.
You must guide the story writing agent by providing prompts to build a story with a beginning, rising action, climax, and resolution.
Once the story is complete, use the summary writing agent to summarize the story.
After the story is summarized, use the character analysis agent to analyze the characters in the story.
After the character analysis is complete, say 'finished'.
''',
    )

    # Compile and run the graph
    graph = supervisor.compile()
    return graph.invoke(inputs)

if __name__ == "__main__":
    # Example usage
    inputs = {
        "messages": [
            {
                "role": "user",
                "content": "Write a story about a young wizard who discovers a powerful artifact."
            }
        ],
        "story_prompt": "Start the story with the young wizard discovering the artifact in an ancient library."
    }
    result = run_graph(inputs)
    print(json.dumps(result, indent=4))