"""Core Agent class with conversation loop and tool-calling."""

from __future__ import annotations
import json
import time
from typing import Any, Iterator, Optional

from .state import AgentState, StateTransition
from .tool_registry import ToolRegistry
from .memory import MemoryStore
from .providers import OpenAIProvider, BaseProvider


class Agent:
    """Autonomous AI agent with tool-calling and memory management.

    Args:
        provider: LLM provider adapter (OpenAI-compatible by default)
        tools: List of tool functions or ToolRegistry instance
        memory: Conversation memory store
        system_prompt: System message for the agent
        max_iterations: Maximum tool-calling iterations per turn
    """

    def __init__(
        self,
        provider: BaseProvider | None = None,
        tools: list | ToolRegistry | None = None,
        memory: MemoryStore | None = None,
        system_prompt: str = "You are a helpful assistant.",
        max_iterations: int = 25,
        model: str = "gpt-4",
        api_key: str | None = None,
    ):
        self.provider = provider or OpenAIProvider(api_key=api_key or "", model=model)
        self.registry = ToolRegistry.from_list(tools) if isinstance(tools, list) else (tools or ToolRegistry())
        self.memory = memory or MemoryStore()
        self.system_prompt = system_prompt
        self.max_iterations = max_iterations
        self.state = AgentState.IDLE
        self._iteration_count = 0

    def run(self, message: str) -> str:
        """Run the agent synchronously. Returns final text response."""
        self.state.transition(AgentState.THINKING)
        self.memory.add("user", message)
        messages = self._build_messages()

        for _ in range(self.max_iterations):
            self._iteration_count += 1
            response = self.provider.chat(
                messages=messages,
                tools=self.registry.schemas(),
            )

            if response.tool_calls:
                self.state.transition(AgentState.TOOL_CALLING)
                messages.append(response.message)
                for call in response.tool_calls:
                    result = self.registry.execute(call.name, call.arguments)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result) if not isinstance(result, str) else result,
                    })
                self.state.transition(AgentState.THINKING)
            else:
                self.state.transition(AgentState.RESPONDING)
                self.memory.add("assistant", response.content)
                self.state.transition(AgentState.IDLE)
                return response.content

        self.state.transition(AgentState.IDLE)
        return "Maximum iterations reached."

    def run_stream(self, message: str) -> Iterator[str]:
        """Stream the agent response token by token."""
        self.memory.add("user", message)
        messages = self._build_messages()

        for _ in range(self.max_iterations):
            response = self.provider.chat_stream(messages=messages, tools=self.registry.schemas())

            if response.tool_calls:
                messages.append(response.message)
                for call in response.tool_calls:
                    result = self.registry.execute(call.name, call.arguments)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result) if not isinstance(result, str) else result,
                    })
            else:
                for token in response.stream:
                    yield token
                self.memory.add("assistant", response.full_content)
                return

    def reset(self):
        """Clear conversation state."""
        self.memory.clear()
        self._iteration_count = 0
        self.state = AgentState.IDLE

    def _build_messages(self) -> list[dict]:
        history = self.memory.get_messages()
        return [{"role": "system", "content": self.system_prompt}] + history
