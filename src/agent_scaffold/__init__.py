"""autonomous-agent-scaffold: Lightweight framework for building autonomous AI agents."""

__version__ = "0.1.0"

from .agent import Agent
from .tool_registry import tool, ToolRegistry
from .memory import MemoryStore
from .providers import OpenAIProvider, AnthropicProvider
from .state import AgentState

__all__ = ["Agent", "tool", "ToolRegistry", "MemoryStore", "OpenAIProvider", "AnthropicProvider", "AgentState"]
