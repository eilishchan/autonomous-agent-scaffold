"""Unit tests for agent_scaffold.

Tests the core components: tool registry, memory, state machine, and agent loop
using a mock provider so no real API keys are needed.
"""

import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Union
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_scaffold.agent import Agent, AgentError, MaxIterationsError
from agent_scaffold.memory import ConversationMemory, PersistentMemory, SlidingWindowMemory
from agent_scaffold.providers import BaseProvider, LLMResponse
from agent_scaffold.state import AgentState, InvalidTransitionError, StateMachine
from agent_scaffold.tool_registry import ToolDescriptor, ToolRegistry, tool


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------

class MockProvider(BaseProvider):
    """Mock LLM provider that returns pre-configured responses."""

    def __init__(self, responses: Optional[List[LLMResponse]] = None) -> None:
        self._responses = list(responses or [])
        self._call_count = 0
        self.call_history: List[List[Dict[str, Any]]] = []

    def add_response(self, response: LLMResponse) -> None:
        self._responses.append(response)

    async def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        stream: bool = False,
        **kwargs: Any,
    ) -> LLMResponse:
        self.call_history.append(messages)
        if self._call_count >= len(self._responses):
            return LLMResponse(content="[No more mock responses]")
        resp = self._responses[self._call_count]
        self._call_count += 1
        return resp

    async def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Tool Registry tests
# ---------------------------------------------------------------------------

class TestToolRegistry:
    """Tests for the ToolRegistry class."""

    def test_register_function(self):
        registry = ToolRegistry()

        def my_func(x: int) -> int:
            """Double x."""
            return x * 2

        desc = registry.register(my_func)
        assert desc.name == "my_func"
        assert "Double x" in desc.description
        assert len(registry) == 1

    def test_register_with_custom_name(self):
        registry = ToolRegistry()

        def func_a(x: int) -> int:
            return x

        registry.register(func_a, name="custom_name")
        assert "custom_name" in registry
        assert "func_a" not in registry

    def test_tool_decorator(self):
        @tool(description="Add numbers")
        def add(a: float, b: float) -> float:
            return a + b

        assert hasattr(add, "_tool_descriptor")
        assert add._tool_descriptor.name == "add"
        assert add._tool_descriptor.description == "Add numbers"

    def test_tool_decorator_registers(self):
        registry = ToolRegistry()

        @tool(description="Multiply")
        def multiply(a: float, b: float) -> float:
            return a * b

        registry.register(multiply)
        assert "multiply" in registry

    def test_schema_generation(self):
        @tool(description="Test func")
        def test_func(name: str, count: int, flag: bool = True) -> str:
            return f"{name}: {count}"

        schema = test_func._tool_descriptor.parameters
        assert schema["type"] == "object"
        assert "name" in schema["properties"]
        assert "count" in schema["properties"]
        assert schema["properties"]["name"]["type"] == "string"
        assert schema["properties"]["count"]["type"] == "integer"
        assert "name" in schema["required"]
        assert "count" in schema["required"]
        assert "flag" not in schema["required"]

    def test_tool_schema_output(self):
        registry = ToolRegistry()

        @tool(description="Test")
        def my_tool(x: int) -> int:
            return x

        registry.register(my_tool)
        schemas = registry.schemas
        assert len(schemas) == 1
        assert schemas[0]["type"] == "function"
        assert schemas[0]["function"]["name"] == "my_tool"

    def test_unregister(self):
        registry = ToolRegistry()

        def temp(x: int) -> int:
            return x

        registry.register(temp)
        assert len(registry) == 1
        registry.unregister("temp")
        assert len(registry) == 0

    def test_list_names(self):
        registry = ToolRegistry()

        @tool(description="A")
        def tool_a() -> None:
            pass

        @tool(description="B")
        def tool_b() -> None:
            pass

        registry.register(tool_a)
        registry.register(tool_b)
        names = registry.list_names()
        assert set(names) == {"tool_a", "tool_b"}

    @pytest.mark.asyncio
    async def test_tool_invocation(self):
        @tool(description="Add")
        def add(a: float, b: float) -> float:
            return a + b

        registry = ToolRegistry()
        registry.register(add)
        desc = registry.get("add")
        assert desc is not None
        result = await desc.invoke(a=3, b=4)
        assert result == 7

    @pytest.mark.asyncio
    async def test_async_tool_invocation(self):
        @tool(description="Async add")
        async def async_add(a: float, b: float) -> float:
            return a + b

        registry = ToolRegistry()
        registry.register(async_add)
        desc = registry.get("async_add")
        assert desc is not None
        result = await desc.invoke(a=5, b=6)
        assert result == 11


# ---------------------------------------------------------------------------
# Memory tests
# ---------------------------------------------------------------------------

class TestConversationMemory:
    """Tests for ConversationMemory."""

    def test_add_and_get(self):
        mem = ConversationMemory()
        mem.add({"role": "user", "content": "Hello"})
        mem.add({"role": "assistant", "content": "Hi!"})
        messages = mem.get_messages()
        assert len(messages) == 2
        assert messages[0]["content"] == "Hello"

    def test_system_prompt(self):
        mem = ConversationMemory(system_prompt="You are helpful.")
        assert mem.count() == 1
        messages = mem.get_messages()
        assert messages[0]["role"] == "system"

    def test_clear_preserves_system(self):
        mem = ConversationMemory(system_prompt="System")
        mem.add({"role": "user", "content": "Hi"})
        mem.clear()
        assert mem.count() == 1
        assert mem.get_messages()[0]["role"] == "system"


class TestSlidingWindowMemory:
    """Tests for SlidingWindowMemory."""

    def test_sliding_window(self):
        mem = SlidingWindowMemory(max_messages=5)
        for i in range(20):
            mem.add({"role": "user", "content": f"msg {i}"})
        assert mem.count() == 5
        messages = mem.get_messages()
        assert messages[-1]["content"] == "msg 19"
        assert messages[0]["content"] == "msg 15"

    def test_system_prompt_preserved(self):
        mem = SlidingWindowMemory(max_messages=3, system_prompt="System")
        for i in range(10):
            mem.add({"role": "user", "content": f"msg {i}"})
        messages = mem.get_messages()
        assert messages[0]["role"] == "system"
        # Total = 1 system + 3 window messages
        assert len(messages) == 4

    def test_clear(self):
        mem = SlidingWindowMemory(max_messages=5, system_prompt="Sys")
        mem.add({"role": "user", "content": "Hi"})
        mem.clear()
        assert mem.count() == 0
        # get_messages should still return system prompt
        messages = mem.get_messages()
        assert len(messages) == 1
        assert messages[0]["role"] == "system"


class TestPersistentMemory:
    """Tests for PersistentMemory (SQLite-backed)."""

    def test_persistence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")

            mem = PersistentMemory(db_path=db_path)
            mem.add({"role": "user", "content": "Hello"})
            mem.add({"role": "assistant", "content": "Hi!"})
            assert mem.count() == 2

            # Create a new instance pointing to the same DB
            mem2 = PersistentMemory(db_path=db_path)
            assert mem2.count() == 2
            messages = mem2.get_messages()
            assert messages[0]["content"] == "Hello"

    def test_clear(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            mem = PersistentMemory(db_path=db_path)
            mem.add({"role": "user", "content": "Test"})
            mem.clear()
            assert mem.count() == 0

    def test_summarize(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            mem = PersistentMemory(db_path=db_path, max_messages=5)

            for i in range(20):
                mem.add({"role": "user", "content": f"Message number {i}. More text here."})

            summary = mem.summarize_older(threshold=5)
            assert summary is not None
            # After summarization, should have fewer messages
            assert mem.count() < 20


# ---------------------------------------------------------------------------
# State Machine tests
# ---------------------------------------------------------------------------

class TestStateMachine:
    """Tests for the StateMachine."""

    @pytest.mark.asyncio
    async def test_initial_state(self):
        sm = StateMachine()
        assert sm.state == AgentState.IDLE

    @pytest.mark.asyncio
    async def test_valid_transition(self):
        sm = StateMachine()
        await sm.transition(AgentState.THINKING)
        assert sm.state == AgentState.THINKING

    @pytest.mark.asyncio
    async def test_invalid_transition(self):
        sm = StateMachine()
        # IDLE -> TOOL_CALLING is not valid
        with pytest.raises(InvalidTransitionError):
            await sm.transition(AgentState.TOOL_CALLING)

    @pytest.mark.asyncio
    async def test_full_cycle(self):
        sm = StateMachine()
        await sm.transition(AgentState.THINKING)
        await sm.transition(AgentState.TOOL_CALLING)
        await sm.transition(AgentState.THINKING)
        await sm.transition(AgentState.RESPONDING)
        await sm.transition(AgentState.IDLE)
        assert sm.state == AgentState.IDLE
        assert len(sm.history) == 6  # initial + 5 transitions

    @pytest.mark.asyncio
    async def test_callbacks(self):
        sm = StateMachine()
        entered = []
        sm.on_enter(AgentState.THINKING, lambda old, new: entered.append("thinking"))
        sm.on_change(lambda old, new: entered.append(f"{old.value}->{new.value}"))

        await sm.transition(AgentState.THINKING)
        assert "thinking" in entered
        assert "idle->thinking" in entered

    def test_is_busy(self):
        sm = StateMachine()
        assert not sm.is_busy

    def test_can_transition(self):
        sm = StateMachine()
        assert sm.can_transition(AgentState.THINKING)
        assert not sm.can_transition(AgentState.RESPONDING)

    def test_reset(self):
        sm = StateMachine()
        sm.transition_sync(AgentState.THINKING)
        sm.transition_sync(AgentState.ERROR)
        sm.transition_sync(AgentState.IDLE)
        sm.reset()
        assert sm.state == AgentState.IDLE
        assert len(sm.history) == 1

    def test_sync_transition(self):
        sm = StateMachine()
        sm.transition_sync(AgentState.THINKING)
        assert sm.state == AgentState.THINKING


# ---------------------------------------------------------------------------
# Agent tests
# ---------------------------------------------------------------------------

class TestAgent:
    """Tests for the Agent class."""

    @pytest.mark.asyncio
    async def test_simple_response(self):
        """Agent returns text when LLM produces a simple response."""
        provider = MockProvider([
            LLMResponse(content="Hello! How can I help?", finish_reason="stop"),
        ])

        agent = Agent(provider=provider, system_prompt="Test")
        result = await agent.run("Hi there")
        assert result == "Hello! How can I help?"
        assert agent.state.state == AgentState.IDLE

    @pytest.mark.asyncio
    async def test_tool_call_loop(self):
        """Agent executes tool calls and uses results for final response."""
        @tool(description="Add numbers")
        def add(a: float, b: float) -> float:
            return a + b

        provider = MockProvider([
            # First response: tool call
            LLMResponse(
                content="",
                tool_calls=[{
                    "id": "call_1",
                    "function": {"name": "add", "arguments": {"a": 2, "b": 3}},
                }],
                finish_reason="tool_calls",
            ),
            # Second response: final answer using tool result
            LLMResponse(content="2 + 3 = 5", finish_reason="stop"),
        ])

        agent = Agent(
            provider=provider,
            tools=[add],
            system_prompt="Test",
        )

        result = await agent.run("What is 2 + 3?")
        assert "5" in result
        assert agent.state.state == AgentState.IDLE

    @pytest.mark.asyncio
    async def test_max_iterations(self):
        """Agent raises MaxIterationsError when limit is exceeded."""
        # Provider always returns tool calls (infinite loop)
        responses = []
        for _ in range(25):
            responses.append(LLMResponse(
                content="",
                tool_calls=[{
                    "id": "call_loop",
                    "function": {"name": "noop", "arguments": {}},
                }],
                finish_reason="tool_calls",
            ))

        provider = MockProvider(responses)

        @tool(description="No-op")
        def noop() -> str:
            return "ok"

        agent = Agent(
            provider=provider,
            tools=[noop],
            max_iterations=3,
        )

        with pytest.raises(MaxIterationsError):
            await agent.run("Loop forever")

    @pytest.mark.asyncio
    async def test_tool_not_found(self):
        """Agent handles missing tools gracefully."""
        provider = MockProvider([
            LLMResponse(
                content="",
                tool_calls=[{
                    "id": "call_missing",
                    "function": {"name": "nonexistent", "arguments": {}},
                }],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="Sorry, I couldn't use that tool.", finish_reason="stop"),
        ])

        agent = Agent(provider=provider, max_iterations=5)
        result = await agent.run("Do something")
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_interrupt(self):
        """Agent can be interrupted."""
        provider = MockProvider([
            LLMResponse(
                content="",
                tool_calls=[{
                    "id": "call_1",
                    "function": {"name": "slow_tool", "arguments": {}},
                }],
                finish_reason="tool_calls",
            ),
        ])

        @tool(description="Slow tool")
        def slow_tool() -> str:
            return "done"

        agent = Agent(provider=provider, tools=[slow_tool])
        agent.interrupt()
        result = await agent.run("Start")
        assert "interrupted" in result.lower()

    @pytest.mark.asyncio
    async def test_callbacks(self):
        """Agent fires on_tool_call and on_response callbacks."""
        tool_called_with = []
        response_received = []

        provider = MockProvider([
            LLMResponse(
                content="",
                tool_calls=[{
                    "id": "c1",
                    "function": {"name": "my_tool", "arguments": {"x": 1}},
                }],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="Done!", finish_reason="stop"),
        ])

        @tool(description="My tool")
        def my_tool(x: int) -> int:
            return x * 2

        agent = Agent(
            provider=provider,
            tools=[my_tool],
            on_tool_call=lambda name, args: tool_called_with.append((name, args)),
            on_response=lambda text: response_received.append(text),
        )

        await agent.run("Test")
        assert len(tool_called_with) == 1
        assert tool_called_with[0][0] == "my_tool"
        assert len(response_received) == 1
        assert response_received[0] == "Done!"

    @pytest.mark.asyncio
    async def test_memory_integration(self):
        """Agent correctly uses memory backend."""
        provider = MockProvider([
            LLMResponse(content="Remembered!", finish_reason="stop"),
        ])

        memory = ConversationMemory(system_prompt="Test system")
        agent = Agent(provider=provider, memory=memory)

        await agent.run("Remember this")
        messages = memory.get_messages()
        # Should have: system + user + assistant
        assert len(messages) == 3
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert messages[2]["role"] == "assistant"

    @pytest.mark.asyncio
    async def test_reset(self):
        """Agent reset clears state and memory."""
        provider = MockProvider([
            LLMResponse(content="Hi", finish_reason="stop"),
        ])

        agent = Agent(provider=provider, system_prompt="Test")
        await agent.run("Hello")
        agent.reset()
        assert agent.state.state == AgentState.IDLE
        assert agent.memory.count() == 0

    @pytest.mark.asyncio
    async def test_add_tool_runtime(self):
        """Tools can be added at runtime."""
        provider = MockProvider([
            LLMResponse(content="ok", finish_reason="stop"),
        ])

        agent = Agent(provider=provider)

        @tool(description="New tool")
        def new_tool() -> str:
            return "new"

        agent.add_tool(new_tool)
        assert "new_tool" in agent.tool_registry

    def test_repr(self):
        provider = MockProvider()
        agent = Agent(provider=provider, system_prompt="Test")
        r = repr(agent)
        assert "Agent" in r
        assert "idle" in r


# ---------------------------------------------------------------------------
# Provider tests (unit-level, no API calls)
# ---------------------------------------------------------------------------

class TestLLMResponse:
    """Tests for LLMResponse dataclass."""

    def test_has_tool_calls(self):
        resp = LLMResponse(tool_calls=[{"id": "1", "function": {}}])
        assert resp.has_tool_calls

    def test_no_tool_calls(self):
        resp = LLMResponse(content="Hello")
        assert not resp.has_tool_calls

    def test_defaults(self):
        resp = LLMResponse()
        assert resp.content == ""
        assert resp.finish_reason == "stop"
        assert resp.usage == {}


class TestRetryProvider:
    """Tests for the retry wrapper."""

    @pytest.mark.asyncio
    async def test_retry_on_failure(self):
        call_count = 0

        class FlakyProvider(BaseProvider):
            async def chat(self, messages, tools=None, stream=False, **kwargs):
                nonlocal call_count
                call_count += 1
                if call_count < 3:
                    raise ConnectionError("Network error")
                return LLMResponse(content="Success!")

            async def close(self):
                pass

        provider = FlakyProvider().with_retry(max_retries=3, backoff_factor=0.01)
        result = await provider.chat([{"role": "user", "content": "test"}])
        assert result.content == "Success!"
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_retry_exhausted(self):
        class AlwaysFailProvider(BaseProvider):
            async def chat(self, messages, tools=None, stream=False, **kwargs):
                raise RuntimeError("Permanent failure")

            async def close(self):
                pass

        provider = AlwaysFailProvider().with_retry(max_retries=2, backoff_factor=0.01)
        with pytest.raises(RuntimeError, match="Permanent failure"):
            await provider.chat([{"role": "user", "content": "test"}])


class TestFallbackProvider:
    """Tests for the fallback chain."""

    @pytest.mark.asyncio
    async def test_fallback_on_primary_failure(self):
        class FailProvider(BaseProvider):
            async def chat(self, messages, tools=None, stream=False, **kwargs):
                raise RuntimeError("Primary down")

            async def close(self):
                pass

        class SuccessProvider(BaseProvider):
            async def chat(self, messages, tools=None, stream=False, **kwargs):
                return LLMResponse(content="Fallback response")

            async def close(self):
                pass

        provider = FailProvider().with_fallback(SuccessProvider())
        result = await provider.chat([{"role": "user", "content": "test"}])
        assert result.content == "Fallback response"

    @pytest.mark.asyncio
    async def test_primary_success_no_fallback(self):
        class SuccessProvider(BaseProvider):
            def __init__(self, name):
                self.name = name

            async def chat(self, messages, tools=None, stream=False, **kwargs):
                return LLMResponse(content=f"Response from {self.name}")

            async def close(self):
                pass

        primary = SuccessProvider("primary")
        fallback = SuccessProvider("fallback")
        provider = primary.with_fallback(fallback)
        result = await provider.chat([{"role": "user", "content": "test"}])
        assert result.content == "Response from primary"


# ---------------------------------------------------------------------------
# Schema generation edge cases
# ---------------------------------------------------------------------------

class TestSchemaGeneration:
    """Tests for type hint to JSON Schema conversion."""

    def test_list_type(self):
        @tool(description="Sum list")
        def sum_list(numbers: List[float]) -> float:
            return sum(numbers)

        schema = sum_list._tool_descriptor.parameters
        assert schema["properties"]["numbers"]["type"] == "array"
        assert schema["properties"]["numbers"]["items"]["type"] == "number"

    def test_optional_parameter(self):
        @tool(description="Greet")
        def greet(name: str, greeting: str = "Hello") -> str:
            return f"{greeting}, {name}!"

        schema = greet._tool_descriptor.parameters
        assert "name" in schema["required"]
        assert "greeting" not in schema["required"]

    def test_dict_type(self):
        @tool(description="Process dict")
        def process(data: dict) -> dict:
            return data

        schema = process._tool_descriptor.parameters
        assert schema["properties"]["data"]["type"] == "object"
