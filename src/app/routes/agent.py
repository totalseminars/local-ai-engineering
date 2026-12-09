# FastAPI integration: adds to Module 06 service
# src/app/routes/agent.py
import asyncio
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from openai import OpenAI
from agents.agent import Agent
from agents.tools.practical import registry   # The ToolRegistry with all tools
from src.app.config import get_settings, Settings

router = APIRouter(tags=["Agent"])


class AgentRequest(BaseModel):
    task: str = Field(..., min_length=1, max_length=8192)
    model: str | None = None
    max_iterations: int = Field(default=10, ge=1, le=25)
    use_native_tools: bool = True
    history: list[dict] = Field(default_factory=list)


class AgentStepOut(BaseModel):
    thought: str = ""
    action: str = ""
    observation: str = ""
    is_final: bool = False
    final_answer: str = ""
    duration_ms: float = 0.0


class AgentResponse(BaseModel):
    answer: str
    steps: list[AgentStepOut]
    total_steps: int
    success: bool
    total_duration_ms: float
    model: str


def get_agent(app_state, settings: Settings, model: str, max_iterations: int, use_native_tools: bool) -> Agent:
    """Build the Agent once per configuration and cache it on app.state.

    Agent holds no per-run state (history is passed into run()), so one instance can
    serve every request that uses the same model / iteration cap / tool mode. The first
    request pays the construction cost; every later one reuses the cached instance.
    """
    if not hasattr(app_state, "agents"):
        app_state.agents = {}
        app_state.agent_client = OpenAI(
            base_url=f"{settings.ollama_base_url}/v1",
            api_key="local",
            timeout=settings.llm_timeout,
        )
    key = (model, max_iterations, use_native_tools)
    if key not in app_state.agents:
        app_state.agents[key] = Agent(
            registry=registry,
            client=app_state.agent_client,
            model=model,
            max_iterations=max_iterations,
            use_native_tools=use_native_tools,
            temperature=0.1,
        )
    return app_state.agents[key]


@router.post("/agent/run", response_model=AgentResponse)
async def run_agent(
    request: AgentRequest,
    http_request: Request,
    settings: Settings = Depends(get_settings),
):
    agent = get_agent(
        http_request.app.state,
        settings,
        model=request.model or settings.default_model,
        max_iterations=request.max_iterations,
        use_native_tools=request.use_native_tools,
    )
    try:
        # agent.run is synchronous (blocking LLM + tool calls): run it in a worker
        # thread so the event loop stays free for other requests.
        result = await asyncio.to_thread(agent.run, request.task, history=request.history)
        return AgentResponse(
            answer=result.answer,
            steps=[AgentStepOut(**vars(s)) for s in result.steps],
            total_steps=result.total_steps,
            success=result.success,
            total_duration_ms=result.total_duration_ms,
            model=result.model,
        )
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


# ─────────────────────────────────────────────────────────────────────────────
# AGENTIC PATTERNS: a brief map of where to go next
# 1. PLANNER / EXECUTOR
#    A planning LLM first decomposes the task into a list of subtasks.
#    An executor LLM (or the same LLM) then executes each subtask in order.
#    Good for: complex, multi-part tasks. More reliable than pure ReAct for known tasks.
#    plan = planner_llm("Break this task into steps: " + task)
#    for step in parse_plan(plan):
#        result = executor_agent.run(step)
# 2. MULTI-AGENT
#    Specialized agents for different domains. An orchestrator routes tasks.
#    research_agent: has web_search, rag_search tools
#    code_agent: has run_shell, read_file, calculator tools
#    orchestrator: routes to the right specialist
# 3. REFLECTION
#    After producing an answer, a second LLM call critiques it.
#    The agent revises based on the critique.
#    Expensive but significantly improves answer quality on complex tasks.
#    answer = agent.run(task)
#    critique = llm("Critique this answer for accuracy: " + answer)
#    revised = agent.run(task + " Consider this critique: " + critique)
