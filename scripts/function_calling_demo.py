"""
Function Calling Demo

Demonstrates the function calling capabilities of TernaryGPT.

Usage:
    python -m scripts.function_calling_demo
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from nanochat.function_calling import (
    ToolRegistry,
    Tool,
    Parameter,
    FunctionCallingAgent,
    create_example_tools,
)


class MockTokenizer:
    """Mock tokenizer for demonstration"""

    def __init__(self):
        self.vocab = {}
        self.counter = 0

    def encode(self, text: str) -> list:
        """Simple word-based tokenization"""
        tokens = []
        for word in text.split():
            if word not in self.vocab:
                self.vocab[word] = self.counter
                self.counter += 1
            tokens.append(self.vocab[word])
        return tokens

    def decode(self, tokens: list) -> str:
        """Decode tokens to text"""
        # For demo, just return mock responses
        # In reality, this would decode the actual tokens
        return self._generate_mock_response(len(tokens))

    def _generate_mock_response(self, num_tokens: int) -> str:
        """Generate mock response for demo"""
        # This would be replaced by actual model generation
        return """I'll help you with that calculation.

<function_call>
<name>calculator</name>
<args>{"operation": "add", "a": 15, "b": 27}</args>
</function_call>"""


class MockModel:
    """Mock model for demonstration"""

    def __init__(self):
        self.call_count = 0
        self.responses = [
            # First call: model decides to use calculator
            """I'll help you calculate that.

<function_call>
<name>calculator</name>
<args>{"operation": "add", "a": 15, "b": 27}</args>
</function_call>""",
            # Second call: model provides final answer with result
            "Based on the calculation, 15 + 27 = 42.",
        ]

    def generate(self, tokens, max_tokens=500, temperature=0.7, top_k=None, seed=42):
        """Mock generation"""
        response = self.responses[min(self.call_count, len(self.responses) - 1)]
        self.call_count += 1

        # Return response character by character as tokens
        for char in response:
            yield ord(char)


def demo_basic_function_calling():
    """Demonstrate basic function calling"""
    print("="*80)
    print("DEMO 1: Basic Function Calling")
    print("="*80)

    # Create registry with example tools
    registry = create_example_tools()

    print("\nAvailable tools:")
    for tool in registry.list_tools():
        print(f"  - {tool.name}: {tool.description}")

    # Create mock model and tokenizer
    model = MockModel()
    tokenizer = MockTokenizer()

    # Create agent
    agent = FunctionCallingAgent(
        model=model,
        tokenizer=tokenizer,
        registry=registry,
        max_iterations=5,
    )

    # Test query
    query = "What is 15 + 27?"

    print(f"\nUser query: {query}")
    print("\nAgent processing with tool use:")
    print("-" * 80)

    result = agent.generate_with_tools(
        prompt=query,
        max_tokens=200,
        temperature=0.7,
        verbose=True,
    )

    print("\n" + "="*80)
    print("RESULT")
    print("="*80)
    print(f"Final response: {result['response']}")
    print(f"Tool calls made: {len(result['tool_calls'])}")
    print(f"Iterations: {result['iterations']}")
    print(f"Tokens used: {result['tokens_used']}")

    for i, tool_call in enumerate(result['tool_calls'], 1):
        print(f"\nTool call {i}:")
        print(f"  Name: {tool_call.name}")
        print(f"  Arguments: {tool_call.arguments}")
        print(f"  Result: {tool_call.result}")
        print(f"  Status: {tool_call.status.value}")


def demo_tool_registry():
    """Demonstrate tool registry features"""
    print("\n\n" + "="*80)
    print("DEMO 2: Tool Registry and Schema Generation")
    print("="*80)

    registry = ToolRegistry()

    # Register a custom tool
    @registry.register_function(
        name="code_executor",
        description="Execute Python code and return the result",
        parameters=[
            Parameter("code", "string", "Python code to execute", required=True),
            Parameter("timeout", "number", "Execution timeout in seconds", default=5),
        ],
        examples=[
            {
                "input": {"code": "print(2 + 2)", "timeout": 5},
                "output": "4"
            }
        ]
    )
    def code_executor(code: str, timeout: int = 5):
        """Execute Python code (mock implementation)"""
        return f"Executed: {code} (timeout: {timeout}s)"

    print("\nRegistered tool:")
    tool = registry.get("code_executor")
    print(tool.to_prompt_format())

    print("\n\nTool schema (OpenAI/Claude format):")
    print(json.dumps(tool.to_schema(), indent=2))


def demo_multiple_tools():
    """Demonstrate using multiple tools in sequence"""
    print("\n\n" + "="*80)
    print("DEMO 3: Multiple Tool Calls")
    print("="*80)

    registry = create_example_tools()

    print("\nScenario: User asks about weather and wants calculation")
    print("Expected: Agent will call both get_weather and calculator tools")

    # In a real scenario, the model would decide which tools to use
    # based on the query. This is just for demonstration.

    print("\nTools available:")
    for tool in registry.list_tools():
        print(f"  - {tool.name}")


def demo_error_handling():
    """Demonstrate error handling in function calling"""
    print("\n\n" + "="*80)
    print("DEMO 4: Error Handling")
    print("="*80)

    registry = create_example_tools()

    from nanochat.function_calling import ToolCall, ToolCallStatus

    # Test calling non-existent tool
    print("\nTest 1: Calling non-existent tool")
    tool_call = ToolCall(
        id="test_1",
        name="nonexistent_tool",
        arguments={},
    )

    result = registry.execute(tool_call)
    print(f"Status: {result.status.value}")
    print(f"Error: {result.error}")

    # Test calling with missing required parameters
    print("\nTest 2: Missing required parameters")
    tool_call = ToolCall(
        id="test_2",
        name="calculator",
        arguments={"operation": "add", "a": 5},  # Missing 'b'
    )

    result = registry.execute(tool_call)
    print(f"Status: {result.status.value}")
    print(f"Error: {result.error}")

    # Test successful call
    print("\nTest 3: Successful call")
    tool_call = ToolCall(
        id="test_3",
        name="calculator",
        arguments={"operation": "multiply", "a": 6, "b": 7},
    )

    result = registry.execute(tool_call)
    print(f"Status: {result.status.value}")
    print(f"Result: {result.result}")


def demo_prompt_generation():
    """Demonstrate system prompt generation"""
    print("\n\n" + "="*80)
    print("DEMO 5: System Prompt Generation")
    print("="*80)

    registry = create_example_tools()

    print("\nGenerated system prompt with tool definitions:")
    print("-" * 80)
    print(registry.to_prompt())


if __name__ == "__main__":
    import json

    print("\n")
    print("╔" + "═"*78 + "╗")
    print("║" + " "*20 + "FUNCTION CALLING DEMONSTRATION" + " "*28 + "║")
    print("╚" + "═"*78 + "╝")

    try:
        demo_basic_function_calling()
        demo_tool_registry()
        demo_multiple_tools()
        demo_error_handling()
        demo_prompt_generation()

        print("\n\n" + "="*80)
        print("All demos completed successfully!")
        print("="*80)

        print("\n\nNext steps:")
        print("  1. Train a model with function calling data")
        print("  2. Fine-tune on specific tool use cases")
        print("  3. Integrate with real TernaryGPT model")
        print("  4. Add more sophisticated tools")
        print("  5. Implement parallel tool calling")
        print("  6. Add tool result caching")

    except Exception as e:
        print(f"\nError during demo: {e}")
        import traceback
        traceback.print_exc()
