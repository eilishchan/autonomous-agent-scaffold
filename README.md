# autonomous-agent-scaffold

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

**A lightweight, extensible framework for building autonomous AI agents with tool-calling and memory.**

Create powerful agents in 10 lines of code — with built-in tool registration, conversation memory, multi-provider support, and lifecycle management.

## Features

- 🔧 **Tool Registration** — Decorator-based tool system with auto-generated JSON schemas
- 🧠 **Memory Management** — Sliding window, summarization, and SQLite persistence
- 🔌 **Multi-Provider** — OpenAI-compatible and Anthropic-compatible adapters
- 🔄 **State Machine** — Full agent lifecycle: idle → thinking → tool_calling → responding
- ⚡ **Streaming** — Real-time response streaming with tool call interleaving
- 🛡️ **Retry & Fallback** — Exponential backoff with provider failover

## Installation

```bash
pip install autonomous-agent-scaffold
```

## Quick Start

```python
from agent_scaffold import Agent, tool

@tool(description="Add two numbers")
def add(a: float, b: float) -> float:
    return a + b

@tool(description="Get current weather for a city")
def get_weather(city: str) -> str:
    return f"Sunny, 25°C in {city}"

agent = Agent(
    model="gpt-4",
    tools=[add, get_weather],
    system_prompt="You are a helpful assistant."
)

response = agent.run("What is 42 + 58 and what is the weather in Tokyo?")
print(response)
```

## Architecture

```
┌──────────────┐     ┌───────────────┐     ┌──────────────┐
│  User Input  │────▶│  Agent Loop   │────▶│   Provider   │
└──────────────┘     │               │     │   Adapter    │
                     │  ┌─────────┐  │     └──────────────┘
                     │  │  State  │  │
                     │  │ Machine │  │     ┌──────────────┐
                     │  └─────────┘  │────▶│  Tool        │
                     │               │     │  Registry    │
                     │  ┌─────────┐  │     └──────────────┘
                     │  │ Memory  │  │
                     │  │ Store   │  │     ┌──────────────┐
                     │  └─────────┘  │────▶│  Response    │
                     └───────────────┘     │  Validator   │
                                           └──────────────┘
```

## Tool Registration

```python
from agent_scaffold import tool

@tool(
    description="Search a database",
    params={
        "query": "SQL query string",
        "limit": "Max results (default 10)"
    }
)
def search_db(query: str, limit: int = 10) -> list:
    # Your implementation
    return results
```

Tools are automatically converted to OpenAI function schemas with type hints and docstrings.

## Memory

```python
from agent_scaffold import Agent, MemoryStore

memory = MemoryStore(
    strategy="sliding_window",
    max_messages=50,
    persist_path="./agent_memory.db"
)

agent = Agent(model="gpt-4", memory=memory)
agent.run("Remember my name is Alice")
agent.run("What is my name?")  # → "Your name is Alice"
```

## Provider Configuration

```python
from agent_scaffold import Agent, OpenAIProvider, AnthropicProvider

# OpenAI-compatible (works with any OpenAI-compatible endpoint)
provider = OpenAIProvider(
    api_key="sk-...",
    base_url="https://api.openai.com/v1",
    model="gpt-4"
)

# With fallback
provider = OpenAIProvider(
    api_key="sk-...",
    fallback=AnthropicProvider(api_key="sk-ant-...")
)

agent = Agent(provider=provider)
```

## API Reference

### `Agent`
- `Agent(provider, tools, memory, system_prompt, max_iterations)` — Create an agent
- `agent.run(message) -> str` — Run agent synchronously
- `agent.run_async(message) -> AsyncIterator` — Stream responses
- `agent.reset()` — Clear conversation state

### `@tool`
- `@tool(description, params)` — Register a function as a tool

### `MemoryStore`
- `MemoryStore(strategy, max_messages, persist_path)` — Create memory store
- Strategies: `sliding_window`, `fifo`, `summarize`

### Providers
- `OpenAIProvider(api_key, base_url, model, fallback)` 
- `AnthropicProvider(api_key, base_url, model, fallback)`

## Contributing

PRs welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

MIT — see [LICENSE](LICENSE)
