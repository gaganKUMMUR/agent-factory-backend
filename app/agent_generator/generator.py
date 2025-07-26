from app.core.config import settings
from app.agent_generator.prompts import SYSTEM_PROMPT
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

def generate_agent_code(user_prompt: str) -> str:
    """
    Uses an LLM to generate the Python code for a langgraph agent team.
    """
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", api_key= settings.GOOGLE_API_KEY)
    
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"User Request: '{user_prompt}'")
    ]
    
    response = llm.invoke(messages)
    
    # The response content should be the Python code block
    code = response.content
    
    # Clean up the code if it's wrapped in markdown backticks
    if code.startswith("```python"):
        code = code[9:]
    if code.endswith("```"):
        code = code[:-3]
        
    return code.strip()