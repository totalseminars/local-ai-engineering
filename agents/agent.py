# agents/agent.py
from __future__ import annotations
import logging, time
from dataclasses import dataclass, field
from openai import OpenAI
from agents.tools.base import ToolRegistry
from agents.executor import ToolExecutor

logger = logging.getLogger(__name__)

REACT_SYSTEM = """You are a helpful AI assistant with access to tools.
Use this format for EVERY response:
Thought: [Reason about what to do]
Action: tool_name({{"arg": "value"}})
OR when ready to give the final answer:
Thought: [I have what I need]
Final Answer: [Complete answer to the user's question]
Available tools:
{tools}"""


@dataclass
class AgentStep:
    thought: str = ""
    action: str = ""
    observation: str = ""
    is_final: bool = False
    final_answer: str = ""
    error: str = ""
    duration_ms: float = 0.0


@dataclass
class AgentResult:
    answer: str
    steps: list[AgentStep]
    total_steps: int
    success: bool
    total_duration_ms: float
    model: str


class Agent:
    """
    A local AI agent with tool use.
    Supports native function calling (Llama 3.1+, Qwen 2.5+)
    and text-based ReAct (any model).
    """

    def __init__(
        self,
        registry: ToolRegistry,
        client: OpenAI,
        model: str = "llama3.1:8b",
        max_iterations: int = 10,
        use_native_tools: bool = True,   # False = ReAct text mode
        temperature: float = 0.1,        # Low temp for tool calling: less randomness
    ):
        self.registry = registry
        self.executor = ToolExecutor(registry)
        self.client = client
        self.model = model
        self.max_iterations = max_iterations
        self.use_native = use_native_tools
        self.temperature = temperature

    def run(self, task: str, history: list[dict] | None = None) -> AgentResult:
        """Run the agent on a task. Returns structured result with all steps."""
        start = time.perf_counter()
        steps = []
        messages = list(history or [])
        if self.use_native:
            answer, steps = self._run_native(task, messages)
        else:
            answer, steps = self._run_react(task, messages)
        # Success means the model produced a Final Answer, not that the loop
        # ran out of iterations and returned the fallback message.
        success = bool(steps) and steps[-1].is_final
        return AgentResult(
            answer=answer,
            steps=steps,
            total_steps=len(steps),
            success=success,
            total_duration_ms=(time.perf_counter() - start) * 1000,
            model=self.model,
        )

    def _run_native(self, task: str, messages: list[dict]) -> tuple[str, list[AgentStep]]:
        """Native function calling loop (Llama 3.1+, Qwen 2.5+)."""
        tools = self.registry.to_openai_schemas()
        messages = messages + [{"role": "user", "content": task}]   # history first, then the new task
        steps = []
        for i in range(self.max_iterations):
            step_start = time.perf_counter()
            step = AgentStep()
            logger.info("Agent iteration %d/%d", i + 1, self.max_iterations)
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=self.temperature,
            )
            msg = response.choices[0].message
            messages.append(msg)
            if msg.tool_calls:
                # Execute all tool calls in this turn
                observations = []
                for tc in msg.tool_calls:
                    step.action = f"{tc.function.name}({tc.function.arguments})"
                    obs = self.executor.execute_openai_tool_call(tc)
                    step.observation = obs
                    observations.append(obs)
                    logger.info("Tool: %s -> %s", tc.function.name, obs[:100])
                    # Add tool result to message history
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": obs,
                    })
            elif msg.content:
                # Final answer
                step.is_final = True
                step.final_answer = msg.content
                step.duration_ms = (time.perf_counter() - step_start) * 1000
                steps.append(step)
                return msg.content, steps
            step.duration_ms = (time.perf_counter() - step_start) * 1000
            steps.append(step)
        return "I was unable to complete the task within the iteration limit.", steps

    def _run_react(self, task: str, messages: list[dict]) -> tuple[str, list[AgentStep]]:
        """ReAct text-based loop: works with any LLM."""
        import re, json as _json
        system = REACT_SYSTEM.format(tools=self.registry.to_text_descriptions())
        messages = ([{"role": "system", "content": system}]
                    + messages                                   # prior conversation history
                    + [{"role": "user", "content": task}])
        steps = []
        for i in range(self.max_iterations):
            step_start = time.perf_counter()
            step = AgentStep()
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, temperature=self.temperature,
            )
            output = response.choices[0].message.content
            messages.append({"role": "assistant", "content": output})
            # Parse ReAct output
            thought_m = re.search(r"Thought:\s*(.+?)(?=Action:|Final Answer:|$)", output, re.DOTALL)
            step.thought = thought_m.group(1).strip() if thought_m else ""
            final_m = re.search(r"Final Answer:\s*(.+)", output, re.DOTALL)
            if final_m:
                step.is_final = True
                step.final_answer = final_m.group(1).strip()
                step.duration_ms = (time.perf_counter() - step_start) * 1000
                steps.append(step)
                return step.final_answer, steps
            action_m = re.search(r"Action:\s*(.+?)$", output, re.MULTILINE)
            if action_m:
                step.action = action_m.group(1).strip()
                obs = self.executor.execute_react_text(step.action)
                step.observation = obs
                messages.append({"role": "user", "content": f"Observation: {obs}"})
                logger.info("ReAct: %s -> %s", step.action[:60], obs[:100])
            step.duration_ms = (time.perf_counter() - step_start) * 1000
            steps.append(step)
        return "Task incomplete: iteration limit reached.", steps
