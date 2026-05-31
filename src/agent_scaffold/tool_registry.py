"""Tool registration system with decorators and auto-schema generation."""

from __future__ import annotations
import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ToolDef:
    name: str
    description: str
    func: Callable
    parameters: dict = field(default_factory=dict)

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def execute(self, **kwargs) -> Any:
        return self.func(**kwargs)


def tool(description: str, params: dict | None = None):
    """Decorator to register a function as an agent tool.

    Args:
        description: Human-readable description of what the tool does
        params: Optional parameter descriptions (auto-generated from type hints if omitted)

    Example:
        @tool(description="Search the web")
        def search(query: str, max_results: int = 5) -> list:
            ...
    """
    def decorator(func: Callable) -> Callable:
        schema = params or _generate_schema(func)
        func._tool_def = ToolDef(
            name=func.__name__,
            description=description,
            func=func,
            parameters=schema,
        )
        return func
    return decorator


def _generate_schema(func: Callable) -> dict:
    """Generate JSON Schema from function signature and type hints."""
    sig = inspect.signature(func)
    type_map = {
        str: "string", int: "integer", float: "number",
        bool: "boolean", list: "array", dict: "object",
    }
    properties = {}
    required = []

    for name, param in sig.parameters.items():
        prop = {}
        if param.annotation != inspect.Parameter.empty:
            prop["type"] = type_map.get(param.annotation, "string")
        else:
            prop["type"] = "string"
        if param.default == inspect.Parameter.empty:
            required.append(name)
        properties[name] = prop

    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


class ToolRegistry:
    """Registry for managing agent tools."""

    def __init__(self):
        self._tools: dict[str, ToolDef] = {}

    @classmethod
    def from_list(cls, tools: list) -> ToolRegistry:
        registry = cls()
        for func in tools:
            if hasattr(func, "_tool_def"):
                registry.register(func._tool_def)
            else:
                registry.register(ToolDef(
                    name=func.__name__,
                    description=func.__doc__ or f"Execute {func.__name__}",
                    func=func,
                    parameters=_generate_schema(func),
                ))
        return registry

    def register(self, tool_def: ToolDef):
        self._tools[tool_def.name] = tool_def

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self._tools.values()]

    def execute(self, name: str, arguments: dict) -> Any:
        if name not in self._tools:
            return f"Error: Tool '{name}' not found"
        try:
            return self._tools[name].execute(**arguments)
        except Exception as e:
            return f"Error executing {name}: {e}"

    def __len__(self):
        return len(self._tools)

    def __contains__(self, name: str):
        return name in self._tools
