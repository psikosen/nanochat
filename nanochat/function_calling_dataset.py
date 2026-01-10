"""
Function Calling Training Dataset Generator

Generates synthetic training data for teaching models to use tools/functions.

Approach:
1. Generate diverse queries that require tool use
2. Create tool call examples with proper formatting
3. Generate follow-up responses using tool results
4. Support multiple tools and multi-step reasoning

This enables fine-tuning models for function calling capabilities.
"""

import json
import random
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

from nanochat.function_calling import Tool, ToolRegistry, ToolCall, ToolCallStatus


@dataclass
class FunctionCallingExample:
    """Training example for function calling"""
    query: str
    system_prompt: str
    assistant_response: str  # Includes function call
    tool_results: Optional[List[Dict[str, Any]]] = None
    final_response: Optional[str] = None

    def to_training_format(self, format_type: str = "conversational") -> str:
        """
        Convert to training format.

        Args:
            format_type: "conversational", "instruction", or "chat"

        Returns:
            Formatted training example
        """
        if format_type == "conversational":
            parts = [
                f"System: {self.system_prompt}",
                f"User: {self.query}",
                f"Assistant: {self.assistant_response}",
            ]

            if self.tool_results:
                for i, result in enumerate(self.tool_results):
                    parts.append(f"Tool Result {i+1}: {json.dumps(result)}")

            if self.final_response:
                parts.append(f"Assistant: {self.final_response}")

            return "\n\n".join(parts)

        elif format_type == "instruction":
            instruction = f"{self.system_prompt}\n\nQuery: {self.query}"
            response = self.assistant_response

            if self.final_response:
                response += f"\n\n{self.final_response}"

            return f"### Instruction:\n{instruction}\n\n### Response:\n{response}"

        elif format_type == "chat":
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": self.query},
                {"role": "assistant", "content": self.assistant_response},
            ]

            if self.tool_results and self.final_response:
                # Add tool results as system message
                tool_content = "\n".join([
                    f"Tool {i+1}: {json.dumps(r)}"
                    for i, r in enumerate(self.tool_results)
                ])
                messages.append({"role": "system", "content": tool_content})
                messages.append({"role": "assistant", "content": self.final_response})

            return json.dumps(messages)

        else:
            raise ValueError(f"Unknown format type: {format_type}")


class FunctionCallingDatasetGenerator:
    """Generate synthetic training data for function calling"""

    def __init__(self, registry: ToolRegistry, seed: int = 42):
        self.registry = registry
        self.random = random.Random(seed)

    def generate_calculator_examples(self, num_examples: int = 100) -> List[FunctionCallingExample]:
        """Generate calculator tool examples"""
        examples = []
        operations = ["add", "subtract", "multiply", "divide"]
        templates = [
            "What is {a} {op_text} {b}?",
            "Calculate {a} {op_text} {b}",
            "Can you {op_text} {a} and {b}?",
            "I need to {op_text} {a} {op_word} {b}",
            "Please compute {a} {op_text} {b}",
        ]

        op_text_map = {
            "add": ("+", "to"),
            "subtract": ("-", "from"),
            "multiply": ("*", "by"),
            "divide": ("/", "by"),
        }

        for _ in range(num_examples):
            operation = self.random.choice(operations)
            a = self.random.randint(1, 100)
            b = self.random.randint(1, 100)

            op_text, op_word = op_text_map[operation]
            template = self.random.choice(templates)

            query = template.format(a=a, b=b, op_text=op_text, op_word=op_word)

            # Calculate expected result
            ops_func = {
                "add": lambda x, y: x + y,
                "subtract": lambda x, y: x - y,
                "multiply": lambda x, y: x * y,
                "divide": lambda x, y: x / y if y != 0 else float('inf'),
            }
            result = ops_func[operation](a, b)

            # Generate function call response
            assistant_response = f"""I'll calculate that for you.

<function_call>
<name>calculator</name>
<args>{{"operation": "{operation}", "a": {a}, "b": {b}}}</args>
</function_call>"""

            # Generate final response
            final_response = f"The result is {result}."

            example = FunctionCallingExample(
                query=query,
                system_prompt=self.registry.to_prompt(),
                assistant_response=assistant_response,
                tool_results=[{"result": result}],
                final_response=final_response,
            )

            examples.append(example)

        return examples

    def generate_weather_examples(self, num_examples: int = 50) -> List[FunctionCallingExample]:
        """Generate weather tool examples"""
        examples = []
        cities = [
            "New York", "London", "Tokyo", "Paris", "Sydney",
            "Berlin", "Toronto", "Singapore", "Mumbai", "Dubai",
        ]
        templates = [
            "What's the weather like in {city}?",
            "Can you tell me the weather in {city}?",
            "How's the weather in {city} today?",
            "I need to know the weather for {city}",
            "Weather forecast for {city}",
        ]

        for _ in range(num_examples):
            city = self.random.choice(cities)
            unit = self.random.choice(["celsius", "fahrenheit"])
            template = self.random.choice(templates)

            query = template.format(city=city)

            # Mock weather data
            temp = self.random.randint(15, 30)
            conditions = ["sunny", "cloudy", "rainy", "partly cloudy"]
            condition = self.random.choice(conditions)

            assistant_response = f"""I'll check the weather for {city}.

<function_call>
<name>get_weather</name>
<args>{{"location": "{city}", "unit": "{unit}"}}</args>
</function_call>"""

            weather_data = {
                "location": city,
                "temperature": temp,
                "unit": unit,
                "condition": condition,
                "humidity": self.random.randint(40, 80),
            }

            final_response = f"In {city}, it's currently {temp}°{'C' if unit == 'celsius' else 'F'} and {condition}."

            example = FunctionCallingExample(
                query=query,
                system_prompt=self.registry.to_prompt(),
                assistant_response=assistant_response,
                tool_results=[weather_data],
                final_response=final_response,
            )

            examples.append(example)

        return examples

    def generate_multi_tool_examples(self, num_examples: int = 30) -> List[FunctionCallingExample]:
        """Generate examples that use multiple tools"""
        examples = []

        templates = [
            ("What's the weather in {city} and what's {a} + {b}?",
             ["get_weather", "calculator"]),
            ("Search for {query} and calculate {a} * {b}",
             ["search", "calculator"]),
        ]

        for _ in range(num_examples):
            template_text, tools_needed = self.random.choice(templates)

            if "get_weather" in tools_needed and "calculator" in tools_needed:
                city = self.random.choice(["New York", "London", "Tokyo"])
                a = self.random.randint(1, 20)
                b = self.random.randint(1, 20)

                query = template_text.format(city=city, a=a, b=b)

                # First tool call
                response1 = f"""I'll help with both questions. First, let me check the weather.

<function_call>
<name>get_weather</name>
<args>{{"location": "{city}"}}</args>
</function_call>"""

                # Second tool call (would happen after first result)
                response2 = f"""Now let me calculate {a} + {b}.

<function_call>
<name>calculator</name>
<args>{{"operation": "add", "a": {a}, "b": {b}}}</args>
</function_call>"""

                final_response = f"The weather in {city} is sunny at 22°C, and {a} + {b} = {a + b}."

                example = FunctionCallingExample(
                    query=query,
                    system_prompt=self.registry.to_prompt(),
                    assistant_response=response1,
                    tool_results=[
                        {"location": city, "temperature": 22, "condition": "sunny"},
                        {"result": a + b},
                    ],
                    final_response=final_response,
                )

                examples.append(example)

        return examples

    def generate_dataset(
        self,
        num_calculator: int = 100,
        num_weather: int = 50,
        num_multi_tool: int = 30,
    ) -> List[FunctionCallingExample]:
        """
        Generate complete dataset.

        Args:
            num_calculator: Number of calculator examples
            num_weather: Number of weather examples
            num_multi_tool: Number of multi-tool examples

        Returns:
            List of training examples
        """
        examples = []

        examples.extend(self.generate_calculator_examples(num_calculator))
        examples.extend(self.generate_weather_examples(num_weather))
        examples.extend(self.generate_multi_tool_examples(num_multi_tool))

        # Shuffle
        self.random.shuffle(examples)

        return examples

    def save_dataset(
        self,
        examples: List[FunctionCallingExample],
        output_path: str,
        format_type: str = "conversational",
    ):
        """
        Save dataset to file.

        Args:
            examples: List of examples
            output_path: Output file path
            format_type: Format type ("conversational", "instruction", "chat")
        """
        with open(output_path, 'w') as f:
            for example in examples:
                formatted = example.to_training_format(format_type)
                f.write(formatted)
                f.write("\n\n" + "="*80 + "\n\n")

        print(f"Saved {len(examples)} examples to {output_path}")

    def save_jsonl(
        self,
        examples: List[FunctionCallingExample],
        output_path: str,
    ):
        """Save dataset in JSONL format (one JSON object per line)"""
        with open(output_path, 'w') as f:
            for example in examples:
                data = {
                    "query": example.query,
                    "system_prompt": example.system_prompt,
                    "assistant_response": example.assistant_response,
                    "tool_results": example.tool_results,
                    "final_response": example.final_response,
                }
                f.write(json.dumps(data) + "\n")

        print(f"Saved {len(examples)} examples to {output_path} (JSONL format)")


def create_function_calling_dataset(
    output_dir: str = "data/function_calling",
    num_examples: int = 500,
):
    """
    Create a complete function calling dataset.

    Args:
        output_dir: Directory to save dataset
        num_examples: Total number of examples
    """
    from pathlib import Path
    from nanochat.function_calling import create_example_tools

    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Create registry with tools
    registry = create_example_tools()

    # Create generator
    generator = FunctionCallingDatasetGenerator(registry)

    # Generate dataset
    print(f"Generating {num_examples} examples...")
    examples = generator.generate_dataset(
        num_calculator=int(num_examples * 0.5),
        num_weather=int(num_examples * 0.3),
        num_multi_tool=int(num_examples * 0.2),
    )

    # Save in multiple formats
    print("\nSaving dataset...")
    generator.save_dataset(
        examples,
        f"{output_dir}/train_conversational.txt",
        format_type="conversational",
    )
    generator.save_dataset(
        examples,
        f"{output_dir}/train_instruction.txt",
        format_type="instruction",
    )
    generator.save_jsonl(
        examples,
        f"{output_dir}/train.jsonl",
    )

    print(f"\nDataset created successfully!")
    print(f"  Location: {output_dir}")
    print(f"  Examples: {len(examples)}")
    print(f"  Tools: {[t.name for t in registry.list_tools()]}")


if __name__ == "__main__":
    create_function_calling_dataset(num_examples=500)
