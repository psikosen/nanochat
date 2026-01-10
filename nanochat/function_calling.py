"""
Function Calling and Tool Use for Ternary GPT

Implements a comprehensive function calling system inspired by:
- Claude's Model Context Protocol (MCP) and structured outputs
- OpenAI's function calling API
- Grammar-constrained decoding for reliable JSON generation

Features:
1. Tool/function schema definition with JSON schemas
2. Structured output generation with validation
3. Multi-turn tool use conversations
4. Automatic function execution and result integration
5. Training data generation for function calling

References:
- Claude Structured Outputs: https://platform.claude.com/docs/en/build-with-claude/structured-outputs
- OpenAI Function Calling: https://platform.openai.com/docs/guides/function-calling
- Structured Output Guide: https://agenta.ai/blog/the-guide-to-structured-outputs-and-function-calling-with-llms
"""

import json
import re
from typing import Any, Callable, Dict, List, Optional, Union, Tuple
from dataclasses import dataclass, field, asdict
from enum import Enum
import inspect


class ToolCallStatus(Enum):
    """Status of a tool call"""
    PENDING = "pending"
    EXECUTING = "executing"
    SUCCESS = "success"
    ERROR = "error"


@dataclass
class Parameter:
    """Function parameter definition"""
    name: str
    type: str  # "string", "number", "boolean", "object", "array"
    description: str
    required: bool = True
    enum: Optional[List[Any]] = None
    default: Optional[Any] = None
    properties: Optional[Dict[str, 'Parameter']] = None  # For nested objects
    items: Optional['Parameter'] = None  # For array items

    def to_json_schema(self) -> Dict[str, Any]:
        """Convert to JSON schema format"""
        schema = {
            "type": self.type,
            "description": self.description,
        }

        if self.enum is not None:
            schema["enum"] = self.enum

        if self.default is not None:
            schema["default"] = self.default

        if self.properties is not None:
            schema["properties"] = {
                name: param.to_json_schema()
                for name, param in self.properties.items()
            }
            schema["required"] = [
                name for name, param in self.properties.items()
                if param.required
            ]

        if self.items is not None:
            schema["items"] = self.items.to_json_schema()

        return schema


@dataclass
class Tool:
    """Tool/function definition"""
    name: str
    description: str
    parameters: List[Parameter]
    function: Optional[Callable] = None
    examples: Optional[List[Dict[str, Any]]] = None  # Claude-style examples

    def to_schema(self) -> Dict[str, Any]:
        """Convert to tool schema format (OpenAI/Claude compatible)"""
        properties = {}
        required = []

        for param in self.parameters:
            properties[param.name] = param.to_json_schema()
            if param.required:
                required.append(param.name)

        schema = {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                }
            }
        }

        # Add examples for Claude-style prompting
        if self.examples:
            schema["function"]["examples"] = self.examples

        return schema

    def to_prompt_format(self) -> str:
        """Convert to text format for prompt injection"""
        lines = [
            f"### Tool: {self.name}",
            f"Description: {self.description}",
            "Parameters:",
        ]

        for param in self.parameters:
            req = "required" if param.required else "optional"
            lines.append(f"  - {param.name} ({param.type}, {req}): {param.description}")
            if param.enum:
                lines.append(f"    Valid values: {', '.join(map(str, param.enum))}")

        if self.examples:
            lines.append("\nExamples:")
            for i, example in enumerate(self.examples, 1):
                lines.append(f"  Example {i}:")
                lines.append(f"    Input: {json.dumps(example.get('input', {}))}")
                lines.append(f"    Output: {json.dumps(example.get('output', {}))}")

        return "\n".join(lines)

    def execute(self, arguments: Dict[str, Any]) -> Any:
        """Execute the tool function"""
        if self.function is None:
            raise ValueError(f"Tool {self.name} has no executable function")

        # Validate required parameters
        for param in self.parameters:
            if param.required and param.name not in arguments:
                raise ValueError(f"Missing required parameter: {param.name}")

        return self.function(**arguments)


@dataclass
class ToolCall:
    """Represents a tool/function call"""
    id: str
    name: str
    arguments: Dict[str, Any]
    status: ToolCallStatus = ToolCallStatus.PENDING
    result: Optional[Any] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments),
            },
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
        }

    @staticmethod
    def from_text(text: str, tool_call_id: Optional[str] = None) -> Optional['ToolCall']:
        """
        Parse a tool call from text output.

        Expected formats:
        1. XML-style: <function_call><name>tool_name</name><args>{"arg1": "val1"}</args></function_call>
        2. JSON: {"name": "tool_name", "arguments": {"arg1": "val1"}}
        3. Markdown code block: ```function_call\n{...}\n```
        """
        # Try XML format first
        xml_pattern = r'<function_call>\s*<name>(.*?)</name>\s*<args>(.*?)</args>\s*</function_call>'
        xml_match = re.search(xml_pattern, text, re.DOTALL)

        if xml_match:
            name = xml_match.group(1).strip()
            try:
                arguments = json.loads(xml_match.group(2).strip())
            except json.JSONDecodeError:
                arguments = {}

            return ToolCall(
                id=tool_call_id or f"call_{hash(text) & 0xFFFFFFFF:08x}",
                name=name,
                arguments=arguments,
            )

        # Try JSON format
        json_pattern = r'\{[^{}]*"name"[^{}]*"arguments"[^{}]*\}'
        json_match = re.search(json_pattern, text, re.DOTALL)

        if json_match:
            try:
                data = json.loads(json_match.group(0))
                if "name" in data and "arguments" in data:
                    return ToolCall(
                        id=tool_call_id or f"call_{hash(text) & 0xFFFFFFFF:08x}",
                        name=data["name"],
                        arguments=data["arguments"],
                    )
            except json.JSONDecodeError:
                pass

        # Try markdown code block
        md_pattern = r'```(?:function_call|json)?\s*\n(.*?)\n```'
        md_match = re.search(md_pattern, text, re.DOTALL)

        if md_match:
            try:
                data = json.loads(md_match.group(1).strip())
                if "name" in data and "arguments" in data:
                    return ToolCall(
                        id=tool_call_id or f"call_{hash(text) & 0xFFFFFFFF:08x}",
                        name=data["name"],
                        arguments=data["arguments"],
                    )
            except json.JSONDecodeError:
                pass

        return None


class ToolRegistry:
    """Registry for managing tools/functions"""

    def __init__(self):
        self.tools: Dict[str, Tool] = {}

    def register(self, tool: Tool):
        """Register a tool"""
        self.tools[tool.name] = tool

    def register_function(
        self,
        name: str,
        description: str,
        parameters: Optional[List[Parameter]] = None,
        examples: Optional[List[Dict[str, Any]]] = None,
    ):
        """
        Decorator to register a function as a tool.

        Usage:
            @registry.register_function(
                name="get_weather",
                description="Get weather for a location",
                parameters=[
                    Parameter("location", "string", "City name", required=True),
                    Parameter("unit", "string", "Temperature unit", enum=["celsius", "fahrenheit"]),
                ]
            )
            def get_weather(location: str, unit: str = "celsius"):
                return f"Weather in {location}: 20°{unit[0].upper()}"
        """
        def decorator(func: Callable):
            # Auto-detect parameters from function signature if not provided
            if parameters is None:
                sig = inspect.signature(func)
                auto_params = []

                for param_name, param_info in sig.parameters.items():
                    param_type = "string"  # Default type
                    if param_info.annotation != inspect.Parameter.empty:
                        if param_info.annotation == int:
                            param_type = "number"
                        elif param_info.annotation == bool:
                            param_type = "boolean"
                        elif param_info.annotation == list:
                            param_type = "array"
                        elif param_info.annotation == dict:
                            param_type = "object"

                    required = param_info.default == inspect.Parameter.empty
                    default = None if required else param_info.default

                    auto_params.append(Parameter(
                        name=param_name,
                        type=param_type,
                        description=f"Parameter {param_name}",
                        required=required,
                        default=default,
                    ))

                final_params = auto_params
            else:
                final_params = parameters

            tool = Tool(
                name=name,
                description=description,
                parameters=final_params,
                function=func,
                examples=examples,
            )

            self.register(tool)
            return func

        return decorator

    def get(self, name: str) -> Optional[Tool]:
        """Get a tool by name"""
        return self.tools.get(name)

    def list_tools(self) -> List[Tool]:
        """List all registered tools"""
        return list(self.tools.values())

    def to_schemas(self) -> List[Dict[str, Any]]:
        """Convert all tools to schema format"""
        return [tool.to_schema() for tool in self.tools.values()]

    def to_prompt(self) -> str:
        """Convert all tools to prompt format"""
        lines = ["# Available Tools\n"]
        for tool in self.tools.values():
            lines.append(tool.to_prompt_format())
            lines.append("")

        lines.append("\n# How to Use Tools")
        lines.append("To call a tool, output in this format:")
        lines.append("<function_call>")
        lines.append("<name>tool_name</name>")
        lines.append('<args>{"arg1": "value1", "arg2": "value2"}</args>')
        lines.append("</function_call>")

        return "\n".join(lines)

    def execute(self, tool_call: ToolCall) -> ToolCall:
        """Execute a tool call"""
        tool = self.get(tool_call.name)

        if tool is None:
            tool_call.status = ToolCallStatus.ERROR
            tool_call.error = f"Tool '{tool_call.name}' not found"
            return tool_call

        try:
            tool_call.status = ToolCallStatus.EXECUTING
            result = tool.execute(tool_call.arguments)
            tool_call.result = result
            tool_call.status = ToolCallStatus.SUCCESS
        except Exception as e:
            tool_call.status = ToolCallStatus.ERROR
            tool_call.error = str(e)

        return tool_call


class FunctionCallingAgent:
    """
    Agent that can use tools/functions during generation.

    Handles multi-turn conversations with tool use, parsing outputs,
    executing functions, and integrating results.
    """

    def __init__(
        self,
        model,
        tokenizer,
        registry: ToolRegistry,
        max_tool_calls: int = 10,
        max_iterations: int = 5,
    ):
        """
        Args:
            model: The language model (TernaryGPT or regular GPT)
            tokenizer: Tokenizer for the model
            registry: Tool registry
            max_tool_calls: Maximum number of tool calls in one iteration
            max_iterations: Maximum number of tool use iterations
        """
        self.model = model
        self.tokenizer = tokenizer
        self.registry = registry
        self.max_tool_calls = max_tool_calls
        self.max_iterations = max_iterations

    def format_system_prompt(self) -> str:
        """Generate system prompt with tool definitions"""
        return self.registry.to_prompt()

    def format_tool_result(self, tool_call: ToolCall) -> str:
        """Format tool execution result for model input"""
        if tool_call.status == ToolCallStatus.SUCCESS:
            return f"<tool_result id='{tool_call.id}'>\n{json.dumps(tool_call.result, indent=2)}\n</tool_result>"
        else:
            return f"<tool_result id='{tool_call.id}'>\nError: {tool_call.error}\n</tool_result>"

    def generate_with_tools(
        self,
        prompt: str,
        max_tokens: int = 500,
        temperature: float = 0.7,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        """
        Generate response with tool use support.

        Returns:
            Dictionary with:
            - response: Final text response
            - tool_calls: List of tool calls made
            - iterations: Number of iterations
            - tokens_used: Total tokens generated
        """
        # Build initial conversation
        system_prompt = self.format_system_prompt()
        conversation = f"{system_prompt}\n\nUser: {prompt}\n\nAssistant:"

        tool_calls_made = []
        iterations = 0
        total_tokens = 0

        for iteration in range(self.max_iterations):
            iterations += 1

            if verbose:
                print(f"\n{'='*80}")
                print(f"Iteration {iteration + 1}")
                print(f"{'='*80}")

            # Tokenize and generate
            tokens = self.tokenizer.encode(conversation)
            total_tokens += len(tokens)

            # Generate response
            generated_tokens = []
            for token in self.model.generate(
                tokens,
                max_tokens=max_tokens,
                temperature=temperature,
            ):
                generated_tokens.append(token)
                total_tokens += 1

            # Decode response
            response = self.tokenizer.decode(generated_tokens)

            if verbose:
                print(f"Model output:\n{response}\n")

            # Parse tool calls from response
            tool_call = ToolCall.from_text(response)

            if tool_call is None:
                # No tool call, we're done
                if verbose:
                    print("No tool call detected. Finishing.")
                return {
                    "response": response,
                    "tool_calls": tool_calls_made,
                    "iterations": iterations,
                    "tokens_used": total_tokens,
                }

            # Execute tool call
            if verbose:
                print(f"Tool call detected: {tool_call.name}")
                print(f"Arguments: {json.dumps(tool_call.arguments, indent=2)}")

            tool_call = self.registry.execute(tool_call)
            tool_calls_made.append(tool_call)

            if verbose:
                print(f"Status: {tool_call.status.value}")
                if tool_call.status == ToolCallStatus.SUCCESS:
                    print(f"Result: {tool_call.result}")
                else:
                    print(f"Error: {tool_call.error}")

            # Add tool result to conversation
            conversation += response
            conversation += f"\n\n{self.format_tool_result(tool_call)}\n\nAssistant:"

            # Check if we've hit max tool calls
            if len(tool_calls_made) >= self.max_tool_calls:
                if verbose:
                    print(f"\nReached max tool calls ({self.max_tool_calls})")
                break

        # Final generation without tools
        tokens = self.tokenizer.encode(conversation)
        generated_tokens = []
        for token in self.model.generate(
            tokens,
            max_tokens=max_tokens,
            temperature=temperature,
        ):
            generated_tokens.append(token)

        final_response = self.tokenizer.decode(generated_tokens)

        return {
            "response": final_response,
            "tool_calls": tool_calls_made,
            "iterations": iterations,
            "tokens_used": total_tokens,
        }


# Built-in example tools

def create_example_tools() -> ToolRegistry:
    """Create a registry with example tools"""
    registry = ToolRegistry()

    # Calculator tool
    @registry.register_function(
        name="calculator",
        description="Perform basic arithmetic operations",
        parameters=[
            Parameter("operation", "string", "The operation to perform",
                     enum=["add", "subtract", "multiply", "divide"]),
            Parameter("a", "number", "First operand", required=True),
            Parameter("b", "number", "Second operand", required=True),
        ],
        examples=[
            {"input": {"operation": "add", "a": 5, "b": 3}, "output": 8},
            {"input": {"operation": "multiply", "a": 4, "b": 7}, "output": 28},
        ]
    )
    def calculator(operation: str, a: float, b: float) -> float:
        ops = {
            "add": lambda x, y: x + y,
            "subtract": lambda x, y: x - y,
            "multiply": lambda x, y: x * y,
            "divide": lambda x, y: x / y if y != 0 else float('inf'),
        }
        return ops[operation](a, b)

    # Weather tool (mock)
    @registry.register_function(
        name="get_weather",
        description="Get current weather for a location",
        parameters=[
            Parameter("location", "string", "City name or coordinates", required=True),
            Parameter("unit", "string", "Temperature unit",
                     enum=["celsius", "fahrenheit"], default="celsius"),
        ]
    )
    def get_weather(location: str, unit: str = "celsius") -> Dict[str, Any]:
        # Mock weather data
        return {
            "location": location,
            "temperature": 20 if unit == "celsius" else 68,
            "unit": unit,
            "condition": "sunny",
            "humidity": 65,
        }

    # Search tool (mock)
    @registry.register_function(
        name="search",
        description="Search for information on the web",
        parameters=[
            Parameter("query", "string", "Search query", required=True),
            Parameter("num_results", "number", "Number of results to return", default=5),
        ]
    )
    def search(query: str, num_results: int = 5) -> List[Dict[str, str]]:
        # Mock search results
        return [
            {
                "title": f"Result {i+1} for '{query}'",
                "url": f"https://example.com/result{i+1}",
                "snippet": f"This is a mock search result for {query}",
            }
            for i in range(min(num_results, 5))
        ]

    return registry
