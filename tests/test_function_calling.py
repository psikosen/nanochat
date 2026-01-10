"""
Tests for Function Calling System

Tests all components of the function calling infrastructure:
- Tool definition and registry
- Function call parsing
- Tool execution
- Structured output generation
- Dataset generation
"""

import json
import pytest

from nanochat.function_calling import (
    Tool,
    Parameter,
    ToolRegistry,
    ToolCall,
    ToolCallStatus,
    create_example_tools,
)
from nanochat.structured_generation import (
    JSONSchema,
    StructuredOutputValidator,
    create_function_call_schema,
)
from nanochat.function_calling_dataset import (
    FunctionCallingDatasetGenerator,
    FunctionCallingExample,
)


def test_parameter_schema():
    """Test parameter to JSON schema conversion"""
    param = Parameter(
        name="location",
        type="string",
        description="City name",
        required=True,
        enum=["New York", "London", "Tokyo"],
    )

    schema = param.to_json_schema()

    assert schema["type"] == "string"
    assert schema["description"] == "City name"
    assert schema["enum"] == ["New York", "London", "Tokyo"]


def test_tool_schema():
    """Test tool schema generation"""
    tool = Tool(
        name="get_weather",
        description="Get weather information",
        parameters=[
            Parameter("location", "string", "City name", required=True),
            Parameter("unit", "string", "Temperature unit", enum=["C", "F"]),
        ]
    )

    schema = tool.to_schema()

    assert schema["type"] == "function"
    assert schema["function"]["name"] == "get_weather"
    assert "location" in schema["function"]["parameters"]["properties"]
    assert "unit" in schema["function"]["parameters"]["properties"]
    assert "location" in schema["function"]["parameters"]["required"]


def test_tool_registry():
    """Test tool registry"""
    registry = ToolRegistry()

    # Register a tool
    @registry.register_function(
        name="add",
        description="Add two numbers",
        parameters=[
            Parameter("a", "number", "First number", required=True),
            Parameter("b", "number", "Second number", required=True),
        ]
    )
    def add(a: float, b: float) -> float:
        return a + b

    # Check registration
    assert "add" in registry.tools
    tool = registry.get("add")
    assert tool is not None
    assert tool.name == "add"

    # Execute tool
    result = tool.execute({"a": 5, "b": 3})
    assert result == 8


def test_tool_call_parsing():
    """Test parsing tool calls from text"""

    # Test XML format
    xml_text = """
    Let me help you with that.

    <function_call>
    <name>calculator</name>
    <args>{"operation": "add", "a": 5, "b": 3}</args>
    </function_call>
    """

    tool_call = ToolCall.from_text(xml_text)
    assert tool_call is not None
    assert tool_call.name == "calculator"
    assert tool_call.arguments["operation"] == "add"
    assert tool_call.arguments["a"] == 5
    assert tool_call.arguments["b"] == 3

    # Test JSON format
    json_text = '''
    Here's the function call:
    {"name": "get_weather", "arguments": {"location": "Tokyo"}}
    '''

    tool_call = ToolCall.from_text(json_text)
    assert tool_call is not None
    assert tool_call.name == "get_weather"
    assert tool_call.arguments["location"] == "Tokyo"


def test_tool_execution():
    """Test tool execution"""
    registry = create_example_tools()

    # Test calculator
    tool_call = ToolCall(
        id="test_1",
        name="calculator",
        arguments={"operation": "multiply", "a": 6, "b": 7},
    )

    result = registry.execute(tool_call)

    assert result.status == ToolCallStatus.SUCCESS
    assert result.result == 42
    assert result.error is None

    # Test error handling - missing parameter
    tool_call = ToolCall(
        id="test_2",
        name="calculator",
        arguments={"operation": "add", "a": 5},  # Missing 'b'
    )

    result = registry.execute(tool_call)

    assert result.status == ToolCallStatus.ERROR
    assert result.error is not None

    # Test error handling - nonexistent tool
    tool_call = ToolCall(
        id="test_3",
        name="nonexistent",
        arguments={},
    )

    result = registry.execute(tool_call)

    assert result.status == ToolCallStatus.ERROR
    assert "not found" in result.error


def test_json_schema():
    """Test JSON schema creation and validation"""
    schema = JSONSchema(
        type="object",
        properties={
            "name": JSONSchema(type="string"),
            "age": JSONSchema(type="number"),
        },
        required=["name"],
    )

    validator = StructuredOutputValidator(schema)

    # Valid data
    valid_json = '{"name": "Alice", "age": 30}'
    assert validator.validate(valid_json)

    # Missing required field
    invalid_json = '{"age": 30}'
    assert not validator.validate(invalid_json)

    # Wrong type
    invalid_json = '{"name": 123}'
    assert not validator.validate(invalid_json)


def test_function_call_schema():
    """Test function call schema generation"""
    schema = create_function_call_schema(
        "calculator",
        {
            "type": "object",
            "properties": {
                "operation": {"type": "string"},
                "a": {"type": "number"},
                "b": {"type": "number"},
            },
            "required": ["operation", "a", "b"],
        }
    )

    assert schema.type == "object"
    assert "name" in schema.properties
    assert "arguments" in schema.properties
    assert schema.properties["name"].enum == ["calculator"]


def test_dataset_generation():
    """Test training dataset generation"""
    registry = create_example_tools()
    generator = FunctionCallingDatasetGenerator(registry, seed=42)

    # Generate calculator examples
    examples = generator.generate_calculator_examples(num_examples=10)

    assert len(examples) == 10
    for example in examples:
        assert isinstance(example, FunctionCallingExample)
        assert example.query
        assert example.system_prompt
        assert example.assistant_response
        assert "<function_call>" in example.assistant_response


def test_example_formatting():
    """Test training example formatting"""
    example = FunctionCallingExample(
        query="What is 5 + 3?",
        system_prompt="You are a helpful assistant.",
        assistant_response="<function_call><name>calc</name><args>{}</args></function_call>",
        tool_results=[{"result": 8}],
        final_response="The result is 8.",
    )

    # Test conversational format
    conv = example.to_training_format("conversational")
    assert "System:" in conv
    assert "User:" in conv
    assert "Assistant:" in conv

    # Test instruction format
    inst = example.to_training_format("instruction")
    assert "### Instruction:" in inst
    assert "### Response:" in inst

    # Test chat format
    chat = example.to_training_format("chat")
    messages = json.loads(chat)
    assert isinstance(messages, list)
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert messages[2]["role"] == "assistant"


def test_prompt_generation():
    """Test system prompt generation with tools"""
    registry = create_example_tools()
    prompt = registry.to_prompt()

    assert "# Available Tools" in prompt
    assert "calculator" in prompt
    assert "get_weather" in prompt
    assert "# How to Use Tools" in prompt
    assert "<function_call>" in prompt


def test_tool_with_examples():
    """Test tools with usage examples"""
    tool = Tool(
        name="test_tool",
        description="A test tool",
        parameters=[
            Parameter("input", "string", "Test input", required=True),
        ],
        examples=[
            {"input": {"input": "hello"}, "output": "HELLO"},
        ]
    )

    schema = tool.to_schema()
    assert "examples" in schema["function"]
    assert len(schema["function"]["examples"]) == 1

    prompt = tool.to_prompt_format()
    assert "Examples:" in prompt


def test_nested_parameters():
    """Test nested object parameters"""
    param = Parameter(
        name="config",
        type="object",
        description="Configuration object",
        required=True,
        properties={
            "host": Parameter("host", "string", "Host address", required=True),
            "port": Parameter("port", "number", "Port number", default=8080),
        }
    )

    schema = param.to_json_schema()

    assert schema["type"] == "object"
    assert "properties" in schema
    assert "host" in schema["properties"]
    assert "port" in schema["properties"]
    assert "host" in schema["required"]


def test_array_parameters():
    """Test array parameters"""
    param = Parameter(
        name="items",
        type="array",
        description="List of items",
        required=True,
        items=Parameter("item", "string", "An item"),
    )

    schema = param.to_json_schema()

    assert schema["type"] == "array"
    assert "items" in schema
    assert schema["items"]["type"] == "string"


if __name__ == "__main__":
    print("Running function calling tests...\n")

    test_parameter_schema()
    print("✓ Parameter schema tests passed")

    test_tool_schema()
    print("✓ Tool schema tests passed")

    test_tool_registry()
    print("✓ Tool registry tests passed")

    test_tool_call_parsing()
    print("✓ Tool call parsing tests passed")

    test_tool_execution()
    print("✓ Tool execution tests passed")

    test_json_schema()
    print("✓ JSON schema tests passed")

    test_function_call_schema()
    print("✓ Function call schema tests passed")

    test_dataset_generation()
    print("✓ Dataset generation tests passed")

    test_example_formatting()
    print("✓ Example formatting tests passed")

    test_prompt_generation()
    print("✓ Prompt generation tests passed")

    test_tool_with_examples()
    print("✓ Tool with examples tests passed")

    test_nested_parameters()
    print("✓ Nested parameters tests passed")

    test_array_parameters()
    print("✓ Array parameters tests passed")

    print("\n" + "="*80)
    print("All function calling tests passed!")
    print("="*80)
