import os
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from .models    import AgentCreatePayload
from .registry  import AGENTS, AgentRecord, SUPERVISOR
from .factory   import build_agent, rebuild_supervisor, load_user_env

app = FastAPI(title="Dynamic LangGraph Agent Factory")

# --------------------------------------------------------------------------- #
# 1. Agent CRUD                                                               #
# --------------------------------------------------------------------------- #
@app.post("/agents", status_code=201)
def create_agent(payload: AgentCreatePayload):
    if payload.agent_name in AGENTS:
        raise HTTPException(409, f"Agent {payload.agent_name!r} already exists")

    graph, tools = build_agent(payload)
    endpoint = f"/agents/{payload.agent_name}/invoke"

    AGENTS[payload.agent_name] = AgentRecord(
        graph=graph, endpoint=endpoint, tools=tools
    )

    # hot-register new invoke route
    async def _invoke(req: dict):
        return StreamingResponse(graph.stream(req), media_type="text/event-stream")

    app.add_api_route(
        endpoint,
        _invoke,
        methods=["POST"],
        name=f"invoke_{payload.agent_name}"
    )

    rebuild_supervisor()
    return {"msg": "created", "invoke_url": endpoint}


@app.get("/agents")
def list_agents():
    return [{"name": n, "invoke": rec.endpoint} for n, rec in AGENTS.items()]


@app.delete("/agents/{name}")
def delete_agent(name: str):
    rec = AGENTS.pop(name, None)
    if not rec:
        raise HTTPException(404, f"Agent {name!r} not found")

    # remove its route
    app.router.routes = [r for r in app.router.routes if r.path != rec.endpoint]
    rebuild_supervisor()
    return {"msg": f"Agent {name} removed"}


# --------------------------------------------------------------------------- #
# 2. Supervisor inference                                                     #
# --------------------------------------------------------------------------- #
@app.post("/supervisor")
def ask_supervisor(req: dict):
    if not SUPERVISOR:
        raise HTTPException(400, "No agents registered yet")
    return StreamingResponse(
        SUPERVISOR.stream(req), media_type="text/event-stream"
    )


# --------------------------------------------------------------------------- #
# 3. Secret upload                                                            #
# --------------------------------------------------------------------------- #
@app.post("/users/{user_id}/secrets")
def upload_env(user_id: str, env_file: UploadFile):
    if not env_file.filename.endswith(".env"):
        raise HTTPException(400, "Expecting a *.env* file")
    load_user_env(user_id, env_file.file.read())
    return {"msg": "Secrets stored"}
