"""Agent lifecycle state machine."""

from enum import Enum


class AgentState(Enum):
    IDLE = "idle"
    THINKING = "thinking"
    TOOL_CALLING = "tool_calling"
    RESPONDING = "responding"
    ERROR = "error"


class StateTransition:
    """Valid state transitions for the agent."""
    VALID = {
        AgentState.IDLE: {AgentState.THINKING, AgentState.ERROR},
        AgentState.THINKING: {AgentState.TOOL_CALLING, AgentState.RESPONDING, AgentState.ERROR, AgentState.IDLE},
        AgentState.TOOL_CALLING: {AgentState.THINKING, AgentState.ERROR},
        AgentState.RESPONDING: {AgentState.IDLE, AgentState.ERROR},
        AgentState.ERROR: {AgentState.IDLE, AgentState.THINKING},
    }

    @classmethod
    def is_valid(cls, from_state: AgentState, to_state: AgentState) -> bool:
        return to_state in cls.VALID.get(from_state, set())
