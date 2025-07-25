from typing import Dict, List, Callable, Any
from pydantic import BaseModel, Field, validator
from langgraph.graph import StateGraph

# --------------------------------------------------------------------------- #
# JSON payload & registry models                                              #
# --------------------------------------------------------------------------- #

class ToolSpec(BaseModel):
    name: str = Field(..., regex=r"^[a-zA-Z_]\w+$")
    description: str
    args_schema: Dict[str, str] = Field(
        ..., description="arg name → python type (str, int, float, bool)"
    )
    implementation: str | None = None          # optional python source


class AgentCreatePayload(BaseModel):
    agent_name: str = Field(..., regex=r"^[a-zA-Z_]\w+$")
    llm_model: str
    system_prompt: str = "You are a helpful assistant."
    tools: List[ToolSpec]

    @validator("tools")
    def max_20_tools(cls, v):            # safety cap
        if len(v) > 20:
            raise ValueError("Limit each agent to ≤ 20 tools.")
        return v


class AgentRecord(BaseModel):
    graph: StateGraph
    endpoint: str
    tools: List[Callable[..., Any]]
