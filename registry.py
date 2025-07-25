from typing import Dict, Optional
from .models import AgentRecord
from langgraph.graph import StateGraph

# In-memory, per-process registry.
AGENTS: Dict[str, AgentRecord] = {}      # agent_name → AgentRecord
SUPERVISOR: Optional[StateGraph] = None  # rebuilt on every CRUD op
