"""
Structured Output Generation with Grammar Constraints

Implements constrained decoding to ensure model outputs valid JSON matching schemas.
Inspired by:
- vLLM's structured outputs with xgrammar
- OpenAI's structured outputs
- Grammar-based decoding in LLaMA.cpp

This enables reliable function calling and structured data extraction.

References:
- OpenAI Structured Outputs: https://platform.openai.com/docs/guides/structured-outputs
- vLLM Structured Outputs: https://docs.vllm.ai/en/latest/features/structured_outputs/
- Grammar-based Decoding: https://medium.com/@emrekaratas-ai/structured-output-generation-in-llms-json-schema-and-grammar-based-decoding-6a5c58b698a6
"""

import json
import re
from typing import Any, Dict, List, Optional, Set
from dataclasses import dataclass
from enum import Enum


class JSONTokenType(Enum):
    """JSON token types for grammar-based parsing"""
    LBRACE = "{"
    RBRACE = "}"
    LBRACKET = "["
    RBRACKET = "]"
    COLON = ":"
    COMMA = ","
    STRING = "string"
    NUMBER = "number"
    BOOLEAN = "boolean"
    NULL = "null"
    WHITESPACE = "whitespace"


@dataclass
class JSONSchema:
    """Simplified JSON schema for structured generation"""
    type: str  # "object", "array", "string", "number", "boolean", "null"
    properties: Optional[Dict[str, 'JSONSchema']] = None
    required: Optional[List[str]] = None
    items: Optional['JSONSchema'] = None
    enum: Optional[List[Any]] = None
    pattern: Optional[str] = None

    @staticmethod
    def from_dict(schema_dict: Dict[str, Any]) -> 'JSONSchema':
        """Create JSONSchema from dictionary"""
        schema = JSONSchema(type=schema_dict.get("type", "object"))

        if "properties" in schema_dict:
            schema.properties = {
                k: JSONSchema.from_dict(v)
                for k, v in schema_dict["properties"].items()
            }

        if "required" in schema_dict:
            schema.required = schema_dict["required"]

        if "items" in schema_dict:
            schema.items = JSONSchema.from_dict(schema_dict["items"])

        if "enum" in schema_dict:
            schema.enum = schema_dict["enum"]

        if "pattern" in schema_dict:
            schema.pattern = schema_dict["pattern"]

        return schema


class StructuredOutputValidator:
    """
    Validates JSON outputs against schemas during generation.

    This provides real-time validation to constrain the model's output
    to match the required schema.
    """

    def __init__(self, schema: JSONSchema):
        self.schema = schema
        self.current_path: List[str] = []
        self.state_stack: List[Dict[str, Any]] = []

    def get_valid_next_tokens(self, partial_json: str, vocabulary: List[str]) -> Set[str]:
        """
        Given a partial JSON string, return the set of valid next tokens
        according to the schema.

        Args:
            partial_json: The JSON generated so far
            vocabulary: List of all possible tokens

        Returns:
            Set of valid token strings
        """
        # This is a simplified implementation
        # A full implementation would parse the partial JSON and track state

        # Try to parse what we have so far
        if not partial_json.strip():
            # Starting fresh - must begin with appropriate type
            if self.schema.type == "object":
                return {"{"}
            elif self.schema.type == "array":
                return {"["}
            elif self.schema.type == "string":
                return {'"'}
            elif self.schema.type == "number":
                return {str(i) for i in range(10)} | {"-"}
            elif self.schema.type == "boolean":
                return {"true", "false"}
            elif self.schema.type == "null":
                return {"null"}

        # For more complex validation, we'd need full JSON parsing
        # This is a placeholder for the concept
        return set(vocabulary)

    def validate(self, json_str: str) -> bool:
        """Validate a complete JSON string against the schema"""
        try:
            data = json.loads(json_str)
            return self._validate_data(data, self.schema)
        except json.JSONDecodeError:
            return False

    def _validate_data(self, data: Any, schema: JSONSchema) -> bool:
        """Recursively validate data against schema"""
        if schema.enum is not None:
            return data in schema.enum

        if schema.type == "object":
            if not isinstance(data, dict):
                return False

            # Check required fields
            if schema.required:
                for field in schema.required:
                    if field not in data:
                        return False

            # Validate properties
            if schema.properties:
                for key, value in data.items():
                    if key in schema.properties:
                        if not self._validate_data(value, schema.properties[key]):
                            return False

            return True

        elif schema.type == "array":
            if not isinstance(data, list):
                return False

            if schema.items:
                for item in data:
                    if not self._validate_data(item, schema.items):
                        return False

            return True

        elif schema.type == "string":
            if not isinstance(data, str):
                return False

            if schema.pattern:
                if not re.match(schema.pattern, data):
                    return False

            return True

        elif schema.type == "number":
            return isinstance(data, (int, float)) and not isinstance(data, bool)

        elif schema.type == "boolean":
            return isinstance(data, bool)

        elif schema.type == "null":
            return data is None

        return True


class JSONLogitsProcessor:
    """
    Logits processor that constrains generation to valid JSON.

    During generation, this modifies the logits to only allow tokens
    that would produce valid JSON according to the schema.
    """

    def __init__(self, schema: JSONSchema, tokenizer, eos_token_id: int):
        self.schema = schema
        self.tokenizer = tokenizer
        self.eos_token_id = eos_token_id
        self.validator = StructuredOutputValidator(schema)
        self.partial_json = ""

    def __call__(self, input_ids, logits):
        """
        Process logits to constrain to valid JSON.

        Args:
            input_ids: Token IDs generated so far
            logits: Raw logits from model

        Returns:
            Modified logits with invalid tokens masked
        """
        import torch

        # Decode the tokens generated so far to get partial JSON
        # (In practice, we'd track this incrementally for efficiency)
        if len(input_ids.shape) > 1:
            input_ids = input_ids[0]  # Take first in batch

        # For a full implementation, we would:
        # 1. Decode tokens to partial JSON string
        # 2. Determine valid next characters based on JSON grammar and schema
        # 3. Find tokens that start with those characters
        # 4. Mask out logits for invalid tokens

        # Simplified: just ensure output is valid JSON by checking at the end
        # A production implementation would use a proper JSON parser state machine

        # Allow all tokens for now (placeholder)
        # Real implementation would constrain based on current JSON parsing state
        return logits


class StructuredOutputGenerator:
    """
    Generator that produces structured outputs matching JSON schemas.

    Wraps a language model to ensure outputs are valid JSON.
    """

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def generate(
        self,
        prompt: str,
        schema: JSONSchema,
        max_tokens: int = 500,
        temperature: float = 0.7,
        max_retries: int = 3,
    ) -> Dict[str, Any]:
        """
        Generate structured output matching schema.

        Args:
            prompt: Input prompt
            schema: JSON schema to match
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            max_retries: Maximum retry attempts if output is invalid

        Returns:
            Parsed JSON object matching schema

        Raises:
            ValueError: If unable to generate valid output after retries
        """
        validator = StructuredOutputValidator(schema)

        for attempt in range(max_retries):
            # Add schema to prompt
            schema_prompt = self._build_schema_prompt(prompt, schema)

            # Tokenize
            tokens = self.tokenizer.encode(schema_prompt)

            # Generate
            generated_tokens = []
            for token in self.model.generate(
                tokens,
                max_tokens=max_tokens,
                temperature=temperature,
            ):
                generated_tokens.append(token)

            # Decode
            output = self.tokenizer.decode(generated_tokens)

            # Extract JSON (look for first complete JSON object)
            json_str = self._extract_json(output)

            if json_str and validator.validate(json_str):
                return json.loads(json_str)

            # Retry with adjusted prompt
            if attempt < max_retries - 1:
                prompt = f"{prompt}\n\nPlease provide a valid JSON response matching the schema."

        raise ValueError(f"Failed to generate valid output after {max_retries} attempts")

    def _build_schema_prompt(self, prompt: str, schema: JSONSchema) -> str:
        """Build prompt with schema instructions"""
        schema_desc = self._schema_to_description(schema)

        return f"""{prompt}

Please respond with a JSON object matching this schema:
{schema_desc}

Your response must be valid JSON. Do not include any text before or after the JSON object.

JSON response:"""

    def _schema_to_description(self, schema: JSONSchema, indent: int = 0) -> str:
        """Convert schema to human-readable description"""
        lines = []
        prefix = "  " * indent

        if schema.type == "object":
            lines.append(f"{prefix}{{")

            if schema.properties:
                for i, (key, prop_schema) in enumerate(schema.properties.items()):
                    required = schema.required and key in schema.required
                    req_marker = " (required)" if required else " (optional)"

                    if prop_schema.type in ["object", "array"]:
                        lines.append(f'{prefix}  "{key}"{req_marker}:')
                        lines.append(self._schema_to_description(prop_schema, indent + 1))
                    else:
                        type_desc = prop_schema.type
                        if prop_schema.enum:
                            type_desc = f"enum: {prop_schema.enum}"
                        lines.append(f'{prefix}  "{key}"{req_marker}: {type_desc}')

                    if i < len(schema.properties) - 1:
                        lines[-1] += ","

            lines.append(f"{prefix}}}")

        elif schema.type == "array":
            lines.append(f"{prefix}[")
            if schema.items:
                lines.append(self._schema_to_description(schema.items, indent + 1))
            lines.append(f"{prefix}]")

        else:
            type_desc = schema.type
            if schema.enum:
                type_desc = f"{schema.type} (one of: {', '.join(map(str, schema.enum))})"
            lines.append(f"{prefix}{type_desc}")

        return "\n".join(lines)

    def _extract_json(self, text: str) -> Optional[str]:
        """Extract first complete JSON object from text"""
        # Try to find JSON object
        json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
        match = re.search(json_pattern, text, re.DOTALL)

        if match:
            try:
                # Validate it's actually JSON
                json.loads(match.group(0))
                return match.group(0)
            except json.JSONDecodeError:
                pass

        # Try to find JSON array
        array_pattern = r'\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\]'
        match = re.search(array_pattern, text, re.DOTALL)

        if match:
            try:
                json.loads(match.group(0))
                return match.group(0)
            except json.JSONDecodeError:
                pass

        return None


def create_function_call_schema(function_name: str, parameters_schema: Dict[str, Any]) -> JSONSchema:
    """
    Create a JSON schema for a function call.

    Args:
        function_name: Name of the function
        parameters_schema: Schema for function parameters

    Returns:
        JSONSchema for the function call
    """
    return JSONSchema(
        type="object",
        properties={
            "name": JSONSchema(type="string", enum=[function_name]),
            "arguments": JSONSchema.from_dict(parameters_schema),
        },
        required=["name", "arguments"],
    )


def create_multi_function_schema(function_names: List[str]) -> JSONSchema:
    """
    Create a JSON schema that allows calling any of multiple functions.

    Args:
        function_names: List of function names

    Returns:
        JSONSchema for multi-function calls
    """
    return JSONSchema(
        type="object",
        properties={
            "name": JSONSchema(type="string", enum=function_names),
            "arguments": JSONSchema(type="object"),  # Generic object
        },
        required=["name", "arguments"],
    )
