import os
import operator
from typing import TypedDict, Annotated, List
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor
from langchain_core.prompts import ChatPromptTemplate

# 1. Tool Definition
@tool
def write_story_section(prompt: str) -> str:
    '''Writes a section of a story based on a prompt.'''
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        raise ValueError("Missing GEMINI_API_KEY environment variable.")
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=gemini_key)
    return llm.invoke(prompt).content

@tool
def brainstorm_ideas(topic: str) -> str:
    '''Brainstorms ideas related to a given topic.'''
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        raise ValueError("Missing GEMINI_API_KEY environment variable.")
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=gemini_key)
    prompt = f"Generate 3 story ideas related to the topic: {topic}."
    return llm.invoke(prompt).content

# 2. Agent State
class AgentState(TypedDict):
    messages: Annotated[List[dict], operator.add]
    story_prompt: str
    story_section: str
    full_story: str
    topic: str

# 3. Create Story Writing Agent
def create_story_agent(llm):
    prompt = ChatPromptTemplate.from_template('''
You are a story writing assistant. Your task is to write a section of a story based on the given prompt.
Use the 'write_story_section' tool to write the section.
Prompt: {story_prompt}
''')
    return create_react_agent(
        model=llm,
        tools=[write_story_section],
        prompt=prompt,
        name="story_writer"
    )

# 4. Define Required Environment Variables
def get_required_env_vars() -> list[str]:
    return ["GEMINI_API_KEY"]

# 5. Run Supervisor Graph
def run_graph(inputs: dict) -> dict:
    # Load environment variables
    for var in get_required_env_vars():
        if not os.getenv(var):
            raise ValueError(f"Missing environment variable: {var}")
    gemini_key = os.getenv("GEMINI_API_KEY")

    # Initialize the Gemini LLM
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=gemini_key)

    # Create the agent
    story_writer = create_story_agent(llm)

    # Create the supervisor using raw prompt string
    supervisor_prompt = ChatPromptTemplate.from_template('''
You are acting as a supervisor managing a story writing agent. 
The agent can write sections of stories using the 'write_story_section' tool.
You must guide it by providing prompts to build a story with a beginning, rising action, climax, and resolution related to the topic: {topic}.
Break the story into logical sections (introduction, rising action, climax, falling action, resolution).
Once the story is complete and has a satisfying conclusion, say 'finished'.
If you are unsure what to write next, ask the agent to brainstorm ideas.
''')

    supervisor = create_supervisor(
        agents=[story_writer],
        model=llm,
        prompt=supervisor_prompt,
    )

    # Compile and run the graph
    graph = supervisor.compile()
    
    return graph.invoke(inputs)

if __name__ == "__main__":
    # Example usage
    inputs = {
        "topic": "A knight's quest for a dragon's treasure",
        "messages": [],
    }
    result = run_graph(inputs)
    print(result)