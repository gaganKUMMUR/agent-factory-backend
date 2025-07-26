import os
import operator
from typing import TypedDict, Annotated, List

from langchain_core.tools import tool
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor
from langgraph.graph import StateGraph, END


# 1. Tool
@tool
def write_story_section(prompt: str) -> str:
    """Generate a story section using Gemini from a prompt."""
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=os.environ["GEMINI_API_KEY"]
    )
    return llm.invoke(prompt).content


# 2. AgentState Definition
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    story_title: str
    story_section_prompt: str
    story_section: str
    full_story: str


# 3. React Agent Constructor
def create_story_writer_agent(llm):
    prompt = ChatPromptTemplate.from_template("""
    You are a creative story writer. Use the tool to write a section of a story.

    Story Title: {story_title}
    Section Prompt: {story_section_prompt}
    """)
    return create_react_agent(
        model=llm,
        tools=[write_story_section],
        name="StoryWriterAgent",
        prompt=prompt
    )


# 4. Main LangGraph Executor
def run_graph(inputs: dict) -> dict:
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        raise ValueError("❌ Missing GEMINI_API_KEY in environment variables.")

    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=gemini_key
    )

    story_writer_agent = create_story_writer_agent(llm)

    supervisor = create_supervisor(
        agents=[story_writer_agent],
        model=llm,
        prompt=(
            "You are the supervisor for a creative writing pipeline. "
            "Delegate the section-writing task to the StoryWriterAgent. "
            "Your job is to ensure the prompt is passed properly and story sections are generated."
        )
    )

    builder = StateGraph(AgentState)
    builder.add_node("Supervisor", supervisor)
    builder.set_entry_point("Supervisor")
    builder.add_edge("Supervisor", END)
    graph = builder.compile()

    return graph.invoke(inputs)


# 5. Entry Point
if __name__ == "__main__":
    inputs = {
        "messages": [],
        "story_title": "The Lost City of Eldoria",
        "story_section_prompt": (
            "Write the opening scene where the main character, Alex, a young archaeologist, "
            "discovers a hidden entrance to an ancient temple in the Amazon. "
            "Describe the atmosphere, sounds, and Alex’s initial reaction."
        ),
        "story_section": "",
        "full_story": ""
    }

    result = run_graph(inputs)

    print("\n✅ Generated Story Section:\n")
    print(result["messages"][-1].content)
