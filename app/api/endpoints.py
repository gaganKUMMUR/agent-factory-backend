import uuid
import os
import importlib.util
import sys
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, Body
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List, Dict, Any

from app.database import crud, session
from app.schemas.agent import AgentCreate, AgentResponse, AgentInvokeRequest
from app.agent_generator.generator import generate_agent_code
from app.core.config import settings

router = APIRouter()

@router.post("/agents/create", response_model=AgentResponse, status_code=201)
async def create_new_agent(
    agent_in: AgentCreate, db: AsyncSession = Depends(session.get_db)
):
    """
    Generates a new LangGraph agent team based on a prompt.
    - Generates Python code for the agent team.
    - Saves the code to a new file.
    - Determines required environment variables.
    - Stores agent metadata in the database.
    """
    try:
        # 1. Generate the agent code
        agent_code = generate_agent_code(agent_in.prompt)

        # 2. Create a unique ID and path for the new agent
        agent_id = f"{agent_in.name.lower().replace(' ', '_')}_{uuid.uuid4().hex[:8]}"
        agent_dir = settings.GENERATED_AGENTS_DIR / agent_id
        agent_dir.mkdir(parents=True, exist_ok=True)
        module_path = agent_dir / "agent_logic.py"
        
        # Add __init__.py to make it a package
        (settings.GENERATED_AGENTS_DIR / "__init__.py").touch(exist_ok=True)
        (agent_dir / "__init__.py").touch(exist_ok=True)

        # 3. Save the generated code
        with open(module_path, "w") as f:
            f.write(agent_code)

        # 4. Dynamically import the module to get required env vars
        spec = importlib.util.spec_from_file_location(f"app.generated_agents.{agent_id}.agent_logic", module_path)
        agent_module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = agent_module
        spec.loader.exec_module(agent_module)

        required_vars = []
        if hasattr(agent_module, "get_required_env_vars"):
            required_vars = agent_module.get_required_env_vars()

        # 5. Save agent info to the database
        db_agent = await crud.create_agent(
            db=db,
            agent=agent_in,
            agent_id=agent_id,
            module_path=str(module_path),
            required_vars=required_vars,
        )
        return db_agent

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create agent: {str(e)}")


@router.post("/agents/{agent_id}/invoke")
async def invoke_agent(
    agent_id: str,
    request: AgentInvokeRequest,
    db: AsyncSession = Depends(session.get_db),
):
    """
    Invokes a previously generated agent team.
    - Loads agent metadata from the database.
    - Sets the required environment variables for the execution context.
    - Calls the agent's main execution function.
    """
    agent = await crud.get_agent_by_id(db, agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")

    # Set environment variables for this invocation
    if request.env_vars:
        for key, value in request.env_vars.items():
            os.environ[key] = value
            
    try:
        # Dynamically import the agent's module
        module_path = Path(agent.module_path)
        spec = importlib.util.spec_from_file_location(f"app.generated_agents.{agent_id}.agent_logic", module_path)
        agent_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(agent_module)

        if not hasattr(agent_module, "run_graph"):
            raise HTTPException(status_code=500, detail="Agent module does not have a 'run_graph' function.")

        # Run the agent's graph
        input_data = {
            "messages": [
                {
                    "role": "user",
                    "content": request.input_data["query"]
                }]}
        print(input_data)
        result = agent_module.run_graph(input_data)
        
        # Clean up env vars if they were set
        if request.env_vars:
            for key in request.env_vars.keys():
                del os.environ[key]

        return result

    except ValueError as ve: # Specifically catch missing env vars
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to invoke agent: {str(e)}")

@router.get("/agents", response_model=List[AgentResponse])
async def list_agents(db: AsyncSession = Depends(session.get_db)):
    """
    Lists all created agent teams.
    """
    agents = await crud.get_all_agents(db)
    return agents

@router.delete("/delete/{agent_id}", response_model=str)
async def delete_agent(agent_id:str, db :AsyncSession= Depends(session.get_db)):
    """
    Deletes the Agent with Agent ID 
    """
    try:

        result = await crud.delete_agent(agent_id=agent_id, db=db)
        if result == True:
            return  "Successfully deleted the agent"
        else:
            return "No agent found with the specifed id"
        
    except ValueError as ve: # Specifically catch missing env vars
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to invoke agent: {str(e)}")
