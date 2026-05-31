"""Basic agent example with calculator tools."""

from agent_scaffold import Agent, tool

@tool(description="Add two numbers")
def add(a: float, b: float) -> float:
    return a + b

@tool(description="Multiply two numbers")
def multiply(a: float, b: float) -> float:
    return a * b

@tool(description="Calculate the square root of a number")
def sqrt(n: float) -> float:
    import math
    return math.sqrt(n)

if __name__ == "__main__":
    agent = Agent(
        model="gpt-4",
        tools=[add, multiply, sqrt],
        system_prompt="You are a math assistant. Use tools for calculations.",
    )

    result = agent.run("What is the square root of (42 + 58) * 3?")
    print(f"Answer: {result}")
