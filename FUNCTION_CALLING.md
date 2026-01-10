# Function Calling and Tool Use

Complete implementation of function calling capabilities for TernaryGPT and nanochat models. This system enables models to use external tools and functions during generation, inspired by the latest approaches from Claude, OpenAI, and other leading AI systems.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [Usage Guide](#usage-guide)
- [Training](#training)
- [API Reference](#api-reference)
- [Best Practices](#best-practices)
- [Research Background](#research-background)

## Overview

Function calling (also known as tool use) allows language models to interact with external systems by calling defined functions with structured parameters. This enables:

- **Calculator operations** for mathematical reasoning
- **Web searches** for retrieving current information
- **API calls** for accessing external services
- **Code execution** for computational tasks
- **Database queries** for data retrieval
- **Multi-step reasoning** by chaining multiple tool calls

### Key Capabilities

1. **Tool Definition**: Define tools with JSON schemas
2. **Automatic Parsing**: Parse function calls from model outputs
3. **Safe Execution**: Execute functions with validation
4. **Structured Outputs**: Ensure valid JSON responses
5. **Multi-turn Conversations**: Handle iterative tool use
6. **Training Data Generation**: Create synthetic datasets

## Features

### 🛠️ Tool Management

- **Tool Registry**: Centralized registry for all available tools
- **JSON Schema Support**: Define parameters with full JSON schema
- **Automatic Validation**: Validate parameters before execution
- **Error Handling**: Graceful error handling with informative messages
- **Examples**: Include usage examples for better prompting

### 📝 Structured Output Generation

- **Grammar-Constrained Decoding**: Ensure valid JSON output
- **Schema Validation**: Validate outputs against schemas
- **Multiple Formats**: Support XML, JSON, and markdown formats
- **Retry Logic**: Automatic retry on invalid outputs

### 🔄 Multi-turn Tool Use

- **Iterative Calling**: Support multiple tool calls per query
- **Context Management**: Maintain conversation context
- **Result Integration**: Automatically integrate tool results
- **Max Iterations**: Prevent infinite loops

### 📊 Training Support

- **Dataset Generation**: Generate synthetic training data
- **Multiple Formats**: Support conversational, instruction, chat formats
- **Quality Templates**: Pre-built templates for common tasks
- **JSONL Export**: Export in standard formats

## Quick Start

### Basic Function Calling

```python
from nanochat.function_calling import ToolRegistry, Parameter

# Create registry
registry = ToolRegistry()

# Register a tool
@registry.register_function(
    name="calculator",
    description="Perform arithmetic operations",
    parameters=[
        Parameter("operation", "string", "Operation to perform",
                 enum=["add", "subtract", "multiply", "divide"]),
        Parameter("a", "number", "First operand", required=True),
        Parameter("b", "number", "Second operand", required=True),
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

# Use with model
from nanochat.function_calling import FunctionCallingAgent

agent = FunctionCallingAgent(model, tokenizer, registry)

result = agent.generate_with_tools(
    prompt="What is 15 times 27?",
    max_tokens=200,
    verbose=True,
)

print(result["response"])
print(f"Tool calls made: {len(result['tool_calls'])}")
```

### Run the Demo

```bash
python -m scripts.function_calling_demo
```

This will demonstrate:
- Basic tool calling
- Tool registry features
- Multiple tool usage
- Error handling
- System prompt generation

## Architecture

### Component Overview

```
┌─────────────────────────────────────────────────────┐
│                  User Query                         │
└───────────────┬─────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────┐
│         FunctionCallingAgent                        │
│  ┌────────────────────────────────────────────┐    │
│  │ 1. Format prompt with tool definitions     │    │
│  │ 2. Generate response with model            │    │
│  │ 3. Parse tool calls from output            │    │
│  │ 4. Execute tools via registry              │    │
│  │ 5. Integrate results and continue          │    │
│  └────────────────────────────────────────────┘    │
└───────────────┬─────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────┐
│              ToolRegistry                           │
│  ┌────────────────────────────────────────────┐    │
│  │ - Store tool definitions                   │    │
│  │ - Validate parameters                      │    │
│  │ - Execute tool functions                   │    │
│  │ - Generate schemas and prompts             │    │
│  └────────────────────────────────────────────┘    │
└───────────────┬─────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────┐
│          StructuredOutputGenerator                  │
│  ┌────────────────────────────────────────────┐    │
│  │ - Constrain generation to valid JSON       │    │
│  │ - Validate against schemas                 │    │
│  │ - Retry on invalid outputs                 │    │
│  └────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────┘
```

### Data Flow

1. **Prompt Construction**
   - System prompt with tool definitions
   - User query
   - Previous tool results (if any)

2. **Generation**
   - Model generates response
   - May include function call in XML/JSON format

3. **Parsing**
   - Extract function call from text
   - Parse function name and arguments
   - Create ToolCall object

4. **Execution**
   - Validate parameters against schema
   - Execute tool function
   - Capture result or error

5. **Integration**
   - Format tool result
   - Add to conversation context
   - Continue generation if needed

### Output Formats

The system supports multiple formats for function calls:

#### XML Format (Recommended)
```xml
<function_call>
<name>calculator</name>
<args>{"operation": "add", "a": 5, "b": 3}</args>
</function_call>
```

#### JSON Format
```json
{"name": "calculator", "arguments": {"operation": "add", "a": 5, "b": 3}}
```

#### Markdown Code Block
```markdown
```function_call
{
  "name": "calculator",
  "arguments": {"operation": "add", "a": 5, "b": 3}
}
```
```

## Usage Guide

### Defining Tools

#### Using Decorator

```python
registry = ToolRegistry()

@registry.register_function(
    name="get_weather",
    description="Get current weather for a location",
    parameters=[
        Parameter("location", "string", "City name or coordinates", required=True),
        Parameter("unit", "string", "Temperature unit",
                 enum=["celsius", "fahrenheit"], default="celsius"),
    ],
    examples=[
        {
            "input": {"location": "Tokyo", "unit": "celsius"},
            "output": {"temp": 22, "condition": "sunny"}
        }
    ]
)
def get_weather(location: str, unit: str = "celsius"):
    # Your implementation
    return {"temperature": 22, "condition": "sunny", "unit": unit}
```

#### Manual Registration

```python
tool = Tool(
    name="search",
    description="Search the web",
    parameters=[
        Parameter("query", "string", "Search query", required=True),
        Parameter("num_results", "number", "Number of results", default=5),
    ],
    function=lambda query, num_results=5: search_web(query, num_results),
)

registry.register(tool)
```

### Complex Parameter Types

#### Nested Objects

```python
Parameter(
    name="config",
    type="object",
    description="Configuration object",
    required=True,
    properties={
        "host": Parameter("host", "string", "Server host", required=True),
        "port": Parameter("port", "number", "Server port", default=443),
        "ssl": Parameter("ssl", "boolean", "Use SSL", default=True),
    }
)
```

#### Arrays

```python
Parameter(
    name="items",
    type="array",
    description="List of items to process",
    required=True,
    items=Parameter("item", "string", "An item"),
)
```

#### Enums

```python
Parameter(
    name="model",
    type="string",
    description="Model to use",
    enum=["gpt-4", "gpt-3.5", "claude-3"],
    required=True,
)
```

### Using the Agent

```python
from nanochat.function_calling import FunctionCallingAgent, create_example_tools
from nanochat.ternary_gpt import TernaryGPT
from nanochat.tokenizer import Tokenizer

# Load model and tokenizer
model = TernaryGPT.from_pretrained("path/to/checkpoint")
tokenizer = Tokenizer.from_pretrained("path/to/tokenizer")

# Create registry
registry = create_example_tools()

# Create agent
agent = FunctionCallingAgent(
    model=model,
    tokenizer=tokenizer,
    registry=registry,
    max_tool_calls=10,
    max_iterations=5,
)

# Generate with tools
result = agent.generate_with_tools(
    prompt="What's the weather in Tokyo and calculate 15 * 27?",
    max_tokens=500,
    temperature=0.7,
    verbose=True,
)

# Access results
print(f"Response: {result['response']}")
print(f"Tool calls: {len(result['tool_calls'])}")
print(f"Iterations: {result['iterations']}")

for tool_call in result['tool_calls']:
    print(f"\nTool: {tool_call.name}")
    print(f"Args: {tool_call.arguments}")
    print(f"Result: {tool_call.result}")
```

### Structured Output Generation

```python
from nanochat.structured_generation import (
    StructuredOutputGenerator,
    JSONSchema,
)

# Define schema
schema = JSONSchema(
    type="object",
    properties={
        "sentiment": JSONSchema(type="string", enum=["positive", "negative", "neutral"]),
        "confidence": JSONSchema(type="number"),
        "keywords": JSONSchema(
            type="array",
            items=JSONSchema(type="string"),
        ),
    },
    required=["sentiment", "confidence"],
)

# Generate structured output
generator = StructuredOutputGenerator(model, tokenizer)

result = generator.generate(
    prompt="Analyze the sentiment of: 'This product is amazing!'",
    schema=schema,
    max_tokens=200,
)

print(result)  # Guaranteed valid JSON matching schema
# {"sentiment": "positive", "confidence": 0.95, "keywords": ["amazing", "product"]}
```

## Training

### Generate Training Data

```python
from nanochat.function_calling_dataset import create_function_calling_dataset

# Generate dataset
create_function_calling_dataset(
    output_dir="data/function_calling",
    num_examples=1000,
)

# This creates:
# - data/function_calling/train_conversational.txt
# - data/function_calling/train_instruction.txt
# - data/function_calling/train.jsonl
```

### Custom Dataset Generation

```python
from nanochat.function_calling_dataset import FunctionCallingDatasetGenerator
from nanochat.function_calling import create_example_tools

# Create generator
registry = create_example_tools()
generator = FunctionCallingDatasetGenerator(registry, seed=42)

# Generate specific examples
calculator_examples = generator.generate_calculator_examples(num_examples=100)
weather_examples = generator.generate_weather_examples(num_examples=50)
multi_tool_examples = generator.generate_multi_tool_examples(num_examples=30)

# Combine and save
all_examples = calculator_examples + weather_examples + multi_tool_examples
generator.save_jsonl(all_examples, "my_dataset.jsonl")
```

### Fine-tuning

Use the generated dataset to fine-tune your model:

```bash
# Use standard nanochat training with function calling dataset
python -m scripts.chat_sft \
  --train_data_path data/function_calling/train.jsonl \
  --model_checkpoint checkpoints/ternary_base \
  --output_dir checkpoints/ternary_function_calling \
  --num_epochs 3
```

### Training Data Formats

#### Conversational Format
```
System: [Tool definitions]

User: What is 15 + 27?