from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from . import models
from app.schemas.agent import AgentCreate
import uuid
import os
from app.core.config import settings
import shutil

async def create_agent(db: AsyncSession, agent: AgentCreate, agent_id: str, module_path: str, required_vars: list):
    db_agent = models.Agent(
        name=agent.name,
        prompt=agent.prompt,
        agent_id=agent_id,
        module_path=module_path,
        required_env_vars=required_vars
    )
    db.add(db_agent)
    await db.commit()
    await db.refresh(db_agent)
    return db_agent

async def get_agent_by_id(db: AsyncSession, agent_id: str):
    result = await db.execute(select(models.Agent).filter(models.Agent.agent_id == agent_id))
    return result.scalars().first()

async def get_all_agents(db: AsyncSession):
    result = await db.execute(select(models.Agent))
    return result.scalars().all()

async def delete_agent(db: AsyncSession, agent_id: str):
    result = await db.execute(select(models.Agent).filter(models.Agent.agent_id == agent_id))
    agent = result.scalars().first()
    if agent:
        path = settings.GENERATED_AGENTS_DIR / agent.agent_id
        if path.exists():
            shutil.rmtree(path)
        await db.delete(agent)
        await db.commit()
        return True
    return False

