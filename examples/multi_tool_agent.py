#!/usr/bin/env python3
"""Multi-tool agent example with memory and multiple tool categories.

Demonstrates:
- Multiple tool categories (math, text, datetime)
- Persistent memory across runs
- Provider configuration
- Streaming responses
- Tool call callbacks

Usage:
    export OPENAI_API_KEY="sk-..."
    python examples/multi_tool_agent.py
"""

import asyncio
import os
from datetime import datetime

from agent_scaffold import Agent, OpenAIProvider, PersistentMemory, tool


# -- Math tools --

@tool(description="Add two numbers", tags=["math"])
def add(a: float, b: float) -> float:
    return a + b

@tool(description="Multiply two numbers", tags=["math"])
def multiply(a: float, b: float) -> float:
    return a * b

@tool(description="Calculate the power: base raised to exponent", tags=["math"])
def power(base: float, exponent: float) -> float:
    return base ** exponent


# -- Text tools --

@tool(description="Convert text to uppercase", tags=["text"])
def uppercase(text: str) -> str:
    return text.upper()

@tool(description="Count the number of words in text", tags=["text"])
def word_count(text: str) -> int:
    return len(text.split())

@tool(description="Reverse a string", tags=["text"])
def reverse_text(text: str) -> str:
    return text[::-1]


# -- DateTime tools --

@tool(description="Get the current date and time", tags=["datetime"])
def current_datetime() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@tool(description="Get the day of the week for a given date (YYYY-MM-DD)", tags=["datetime"])
def day_of_week(date: str) -> str:
    dt = datetime.strptime(date, "%Y-%m-%d")
    return dt.strftime("%A")


def on_tool_called(name: str, args: dict) -> None:
    """Callback fired before each tool execution."""
    print(f"  [tool] Calling {name}({args})")


async def main() -> None:
    """Run the multi-tool agent example."""

    # Use persistent memory so conversations survive restarts
    memory = PersistentMemory(
        db_path="multi_tool_agent.db",
        max_messages=50,
        system_prompt=(
            "You are a versatile assistant with access to math, text, and datetime tools. "
            "Use tools when appropriate. Be concise in your responses."
        ),
    )

    agent = Agent(
        provider=OpenAIProvider(model="gpt-4o"),
        tools=[add, multiply, power, uppercase, word_count, reverse_text, current_datetime, day_of_week],
        memory=memory,
        system_prompt=(
            "You are a versatile assistant with access to math, text, and datetime tools. "
            "Use tools when appropriate. Be concise in your responses."
        ),
        max_iterations=10,
        on_tool_call=on_tool_called,
    )

    print("Multi-Tool Agent Example")
    print("=" * 50)
    print(f"Tools: {agent.tool_registry.list_names()}")
    print(f"Agent state: {agent.state.state.value}")
    print()

    # Interactive loop (or automated queries)
    queries = [
        "What day of the week is 2026-12-25?",
        "Calculate 2 to the power of 10",
        "Convert 'hello world' to uppercase and count the words",
        "What time is it right now?",
    ]

    for query in queries:
        print(f"\nUser: {query}")
        try:
            result = await agent.run(query)
            print(f"Agent: {result}")
            print(f"State history: {[s.value for s in agent.state.history]}")
        except Exception as e:
            print(f"Error: {e}")

        print("-" * 50)

    # Show memory state
    print(f"\nMemory contains {memory.count()} messages")

    agent.reset()
    print("Agent reset. State:", agent.state.state.value)


if __name__ == "__main__":
    if not os.environ.get("OPENAI_API_KEY"):
        print("Please set OPENAI_API_KEY environment variable.")
        print("Example: export OPENAI_API_KEY='sk-...'")
        exit(1)

    asyncio.run(main())
