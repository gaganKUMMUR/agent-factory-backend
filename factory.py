import os, uuid, textwrap
from typing import List, Dict, Any

from dotenv import load_dotenv
from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

from .models import ToolSpec, AgentCreatePayload
from .registry import AGENTS, SUPERVISOR, AgentRecord

# --------------------------------------------------------------------------- #
# Secret helpers                                                              #
# --------------------------------------------------------------------------- #
def load_user_env(user_id: str, env_bytes: bytes) -> None:
    """Store a user-scoped .env file and load it (non-overwriting)."""
    path = f".secrets/{user_id}.env"
    os.makedirs(".secrets", exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(env_bytes)
    load_dotenv(path, override=False)

# --------------------------------------------------------------------------- #
# Dynamic tool & agent builders                                               #
# --------------------------------------------------------------------------- #
PY_PRIMITIVES: Dict[str, type] = {"str": str, "int": int, "float": float, "bool": bool}

def build_tools(specs: List[ToolSpec]):
    """Compile ToolSpec → LangChain tools (runtime code generation)."""
    compiled = []
    for spec in specs:
        args = ", ".join(f"{k}: {spec.args_schema[k]}" for k in spec.args_schema)
        doc  = f'"""{spec.description}"""'
        body = spec.implementation or "    return f'Tool {__name__} executed!'"

        fn_src = textwrap.dedent(f"""
            def {spec.name}({args}):
                {doc}
{body if body.startswith('    ') else '    ' + body}
        """)
        scope: Dict[str, Any] = {"os": os, "uuid": uuid}
        exec(fn_src, scope)
        compiled.append(tool(name=spec.name, description=spec.description)(scope[spec.name]))
    return compiled


def build_agent(payload: AgentCreatePayload):
    """Return (compiled_graph, tool_list)."""
    llm    = ChatOpenAI(model=payload.llm_model)
    tools  = build_tools(payload.tools)
    graph  = create_react_agent(
        model=llm,
        tools=tools,
        prompt=payload.system_prompt,
        name=payload.agent_name
    ).compile()
    return graph, tools


def rebuild_supervisor():
    """Re-compile supervisor whenever agents change."""
    from .registry import SUPERVISOR   # late import to avoid circular refs
    if not AGENTS:
        SUPERVISOR = None
        return

    SUPERVISOR = create_supervisor(
        agents=[rec.graph for rec in AGENTS.values()],
        model=ChatOpenAI(model="openai:gpt-4o"),
        prompt="You are the master dispatcher.",
        add_handoff_back_messages=True,
        output_mode="last_message"
    ).compile()
