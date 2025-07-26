from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class AgentCreate(BaseModel):
    name: str
    prompt: str

class AgentResponse(BaseModel):
    id: int
    agent_id: str
    name: str
    prompt: str
    module_path: str
    required_env_vars: List[str]

    class Config:
        from_attributes = True

class AgentInvokeRequest(BaseModel):
    input_data: Dict[str, Any]
    env_vars: Optional[Dict[str, str]] = None