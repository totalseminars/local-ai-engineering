# tests/test_agents.py
"""
Testing Agents: Tools, Loop, Error Recovery (Module 11.06).

Three separate concerns:
  1. Tools are pure functions: test independently, no mocking required.
  2. The executor contract: it must return strings, never raise.
  3. The agent loop: termination, max_iterations, tool error recovery,
     driven by a sequence mock (pre-scripted LLM conversation).
"""
import pytest
from unittest.mock import MagicMock
from agents.tools.base import ToolRegistry
from agents.executor import ToolExecutor
from agents.agent import Agent
from agents.tools.practical import registry as practical_registry

from tests.conftest import make_sequence_mock

pytestmark = pytest.mark.unit


# ── Fixtures ───────────────────────────────────────────────────────────────────
@pytest.fixture
def registry() -> ToolRegistry:
    return practical_registry


@pytest.fixture
def executor(registry) -> ToolExecutor:
    return ToolExecutor(registry)


def _mock_seq(responses: list[str]) -> MagicMock:
    return make_sequence_mock(responses)


def _make_agent(mock_client, registry, max_iterations: int = 5) -> Agent:
    # ReAct text mode so the scripted responses are plain text
    return Agent(registry, mock_client, model='llama3.1:8b',
                 max_iterations=max_iterations, use_native_tools=False)


# ── Tools are pure functions: test independently ───────────────────────────────
def test_calculator_sqrt(executor):
    assert executor.execute('calculator', {'expression': 'sqrt(144)'}) == '12.0'


def test_calculator_arithmetic(registry):
    calculator = registry.get('calculator').function
    assert calculator('15 * 7 + 3') == '108'
    assert calculator('2 ** 10') == '1024'


def test_calculator_division_by_zero_returns_error_string(registry):
    calculator = registry.get('calculator').function
    result = calculator('1/0')
    assert isinstance(result, str) and 'error' in result.lower()


def test_calculator_blocks_builtins(registry):
    calculator = registry.get('calculator').function
    result = calculator('__import__("os").system("echo pwned")')
    assert 'error' in result.lower()


# ── Executor contract: returns strings, never raises ───────────────────────────
def test_unknown_tool_returns_error_string_not_exception(executor):
    result = executor.execute('nonexistent', {})
    assert 'not found' in result.lower()  # Returns string, never raises!


def test_executor_wraps_raising_tool():
    reg = ToolRegistry()

    @reg.register
    def explode(x: str) -> str:
        """Always raises."""
        raise RuntimeError('boom')

    result = ToolExecutor(reg).execute('explode', {'x': '1'})
    assert isinstance(result, str)
    assert 'boom' in result or 'error' in result.lower()


def test_executor_bad_arguments_return_string(executor):
    result = executor.execute('calculator', {'wrong_arg': '1'})
    assert isinstance(result, str)


@pytest.mark.parametrize('exc', [ValueError, KeyError, TypeError, ZeroDivisionError, OSError])
def test_executor_returns_string_for_every_exception_type(exc):
    reg = ToolRegistry()

    @reg.register
    def bad_tool(x: str) -> str:
        """Raises the parametrized exception."""
        raise exc('failure')

    result = ToolExecutor(reg).execute('bad_tool', {'x': '1'})
    assert isinstance(result, str) and result


def test_executor_react_text_parses_and_runs(executor):
    result = executor.execute_react_text('calculator({"expression": "sqrt(144)"})')
    assert result == '12.0'


# ── Test loop termination ──────────────────────────────────────────────────────
def test_immediate_final_answer(registry):
    mock = _mock_seq(['Thought: I know.\nFinal Answer: Paris.'])
    agent = _make_agent(mock, registry)
    result = agent.run('Capital of France?')
    assert 'Paris' in result.answer and result.total_steps == 1
    assert result.steps[0].is_final


def test_tool_call_then_final_answer(registry):
    mock = _mock_seq([
        'Thought: Calculate.\nAction: calculator({"expression": "sqrt(144)"})',
        'Thought: Done.\nFinal Answer: 12.',
    ])
    agent = _make_agent(mock, registry)
    result = agent.run('What is the square root of 144?')
    assert result.total_steps == 2
    assert result.steps[0].action.startswith('calculator')
    assert result.steps[0].observation == '12.0'
    assert '12' in result.answer
    assert mock.chat.completions.create.call_count == 2


def test_observation_is_fed_back_to_model(registry):
    mock = _mock_seq([
        'Action: calculator({"expression": "sqrt(144)"})',
        'Final Answer: 12.',
    ])
    agent = _make_agent(mock, registry)
    agent.run('sqrt 144?')
    second_call_messages = mock.chat.completions.create.call_args_list[1].kwargs['messages']
    assert any('Observation: 12.0' in m['content'] for m in second_call_messages)


def test_max_iterations_stops_loop(registry):
    mock = _mock_seq(['Action: calculator({"expression": "1"})'] * 10)
    agent = _make_agent(mock, registry, max_iterations=5)
    result = agent.run('Never-ending task')
    assert result.total_steps == 5  # max_iterations=5
    assert mock.chat.completions.create.call_count == 5


# ── Critical: tool errors must be passed back as observations ──────────────────
def test_tool_error_recovered_not_crashed(registry):
    mock = _mock_seq(['Action: calculator({"expression": "1/0"})',
                      'Final Answer: Division by zero is undefined.'])
    agent = _make_agent(mock, registry)
    result = agent.run('1/0?')
    assert result.success  # Survived the tool error
    assert 'error' in result.steps[0].observation.lower()
    assert result.total_steps == 2


def test_unknown_tool_in_loop_is_recovered(registry):
    mock = _mock_seq(['Action: teleport({"to": "Mars"})',
                      'Final Answer: I cannot do that.'])
    agent = _make_agent(mock, registry)
    result = agent.run('Teleport me')
    assert 'not found' in result.steps[0].observation.lower()
    assert result.total_steps == 2


# ── History ordering and the success flag ─────────────────────────────────────
HISTORY = [{'role': 'user', 'content': 'My name is Ada.'},
           {'role': 'assistant', 'content': 'Nice to meet you, Ada.'}]


def test_react_history_precedes_new_task(registry):
    mock = _mock_seq(['Final Answer: Ada.'])
    agent = _make_agent(mock, registry)
    agent.run('What is my name?', history=HISTORY)
    messages = mock.chat.completions.create.call_args.kwargs['messages']
    assert messages[0]['role'] == 'system'
    assert messages[1:3] == HISTORY
    assert messages[3] == {'role': 'user', 'content': 'What is my name?'}


def test_native_history_precedes_new_task(registry):
    mock = _mock_seq(['Ada.'])
    agent = Agent(registry, mock, max_iterations=3, use_native_tools=True)
    agent.run('What is my name?', history=HISTORY)
    messages = mock.chat.completions.create.call_args.kwargs['messages']
    assert messages[:2] == HISTORY
    assert messages[2] == {'role': 'user', 'content': 'What is my name?'}


def test_success_false_when_max_iterations_exhausted(registry):
    mock = _mock_seq(['Action: calculator({"expression": "1"})'] * 3)
    agent = _make_agent(mock, registry, max_iterations=3)
    result = agent.run('Never-ending task')
    assert result.success is False
    assert result.answer  # still returns a (fallback) message


def test_success_true_on_final_answer(registry):
    mock = _mock_seq(['Final Answer: Done.'])
    result = _make_agent(mock, registry).run('task')
    assert result.success is True


# ── parse_react_output accepts the tool_name({...}) form the prompt mandates ──
def test_parse_react_output_with_parentheses():
    from agents.react import parse_react_output
    out = parse_react_output('Thought: Calculate.\nAction: calculator({"expression": "sqrt(144)"})')
    assert out['type'] == 'action'
    assert out['tool'] == 'calculator'
    assert out['args'] == {'expression': 'sqrt(144)'}
    assert out['thought'] == 'Calculate.'


def test_parse_react_output_without_parentheses_and_bracketed():
    from agents.react import parse_react_output
    assert parse_react_output('Action: calculator {"expression": "1"}')['args'] == {'expression': '1'}
    assert parse_react_output('Action: [calculator({"expression": "1"})]')['tool'] == 'calculator'


def test_parse_react_output_final_answer():
    from agents.react import parse_react_output
    out = parse_react_output('Thought: Done.\nFinal Answer: 12.')
    assert out == {'type': 'final_answer', 'content': '12.', 'thought': 'Done.'}


# ── run_shell blocklist matches whole commands, not substrings ────────────────
def test_run_shell_allows_commands_that_merely_contain_blocked_substrings(registry):
    run_shell = registry.get('run_shell').function
    assert 'blocked' not in run_shell('echo forms/').lower()     # "rm" inside "forms"
    assert 'blocked' not in run_shell('echo git add').lower()    # "dd" inside "add"


@pytest.mark.parametrize('cmd', ['rm -rf /tmp/x', 'sudo rm -rf /', 'ls; rm x',
                                 'ls | dd of=/dev/sda', 'mkfs.ext4 /dev/sda', 'shutdown now'])
def test_run_shell_blocks_dangerous_commands(registry, cmd):
    run_shell = registry.get('run_shell').function
    assert 'blocked' in run_shell(cmd).lower()


# ── ConversationMemory honors max_turns ───────────────────────────────────────
def test_conversation_memory_keeps_only_max_turns():
    from agents.memory import ConversationMemory
    mem = ConversationMemory(max_turns=2)
    for i in range(5):
        mem.add_user(f'u{i}')
        mem.add_assistant(f'a{i}')
    msgs = mem.get_messages()
    assert len(msgs) == 4  # 2 turns = 4 messages
    assert [m['content'] for m in msgs] == ['u3', 'a3', 'u4', 'a4']


# ── Executor runs async tools even when an event loop is already running ─────
def test_executor_runs_async_tool_inside_running_loop():
    import asyncio
    reg = ToolRegistry()

    @reg.register
    async def async_echo(x: str) -> str:
        """Echo asynchronously."""
        return f'echo:{x}'

    async def route():   # Mimics a sync executor call from inside an async FastAPI route
        return ToolExecutor(reg).execute('async_echo', {'x': 'hi'})

    assert asyncio.run(route()) == 'echo:hi'


def test_executor_runs_async_tool_without_loop():
    reg = ToolRegistry()

    @reg.register
    async def async_echo(x: str) -> str:
        """Echo asynchronously."""
        return f'echo:{x}'

    assert ToolExecutor(reg).execute('async_echo', {'x': 'hi'}) == 'echo:hi'
