from fastapi import FastAPI
from app.api import endpoints
from app.database.models import Base
from app.database.session import engine

# This function will be called at startup to create DB tables
async def create_db_and_tables():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

app = FastAPI(
    title="AI Agent Builder API",
    description="Dynamically build and run multi-agent teams with LangGraph.",
    version="1.0.0"
)

@app.on_event("startup")
async def on_startup():
    await create_db_and_tables()

app.include_router(endpoints.router, prefix="/api/v1", tags=["Agents"])

@app.get("/", tags=["Root"])
async def read_root():
    return {"message": "Welcome to the AI Agent Builder API. Go to /docs for API documentation."}
