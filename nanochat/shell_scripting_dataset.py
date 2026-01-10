"""
Shell Scripting Training Dataset Generator

Generates comprehensive training data for bash, sed, and awk commands.
Includes natural language to command translation and code generation.

Based on 2025 research:
- NL2Bash: 40,939 training pairs (https://arxiv.org/html/2502.06858v1)
- ScriptSmith: Automated bash script generation (https://arxiv.org/html/2409.17166v1)

This module creates synthetic training data to teach models:
1. Bash command generation from natural language
2. Sed text transformation commands
3. Awk data processing scripts
4. Shell scripting best practices
"""

import json
import random
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ShellExample:
    """Shell scripting training example"""
    instruction: str
    command: str
    explanation: str
    tool: str  # "bash", "sed", "awk"
    difficulty: str  # "easy", "medium", "hard"
    category: str  # e.g., "file_ops", "text_processing", "data_analysis"


class BashCommandGenerator:
    """Generate bash command training examples"""

    def __init__(self, seed: int = 42):
        self.random = random.Random(seed)

    def generate_file_operations(self, num_examples: int = 100) -> List[ShellExample]:
        """Generate file operation examples"""
        examples = []

        templates = [
            ("List all {ext} files in current directory",
             "ls *.{ext}",
             "Uses wildcard pattern to list files with specific extension"),

            ("Find all {ext} files recursively",
             "find . -name '*.{ext}'",
             "Recursively searches for files matching pattern"),

            ("Count lines in {file}",
             "wc -l {file}",
             "Word count with -l flag for line count"),

            ("Search for '{pattern}' in {file}",
             "grep '{pattern}' {file}",
             "Global regular expression print to search text"),

            ("Copy {file1} to {file2}",
             "cp {file1} {file2}",
             "Copy command preserves original file"),

            ("Move {file1} to {file2}",
             "mv {file1} {file2}",
             "Move/rename command"),

            ("Delete {file}",
             "rm {file}",
             "Remove file (use with caution)"),

            ("Create directory {dir}",
             "mkdir {dir}",
             "Make directory command"),

            ("Show disk usage of {dir}",
             "du -sh {dir}",
             "Disk usage with summary and human-readable format"),

            ("Find files modified in last {n} days",
             "find . -mtime -{n}",
             "Find with modification time filter"),
        ]

        extensions = ["txt", "py", "json", "log", "csv", "md"]
        files = ["file.txt", "data.csv", "script.py", "README.md"]
        dirs = ["mydir", "data", "logs", "backup"]
        patterns = ["ERROR", "TODO", "FIXME", "success", "failed"]

        for _ in range(num_examples):
            template = self.random.choice(templates)
            instruction_template, command_template, explanation = template

            # Fill in placeholders
            replacements = {
                "ext": self.random.choice(extensions),
                "file": self.random.choice(files),
                "file1": self.random.choice(files),
                "file2": self.random.choice(files),
                "dir": self.random.choice(dirs),
                "pattern": self.random.choice(patterns),
                "n": str(self.random.choice([1, 7, 30, 90])),
            }

            instruction = instruction_template.format(**replacements)
            command = command_template.format(**replacements)

            examples.append(ShellExample(
                instruction=instruction,
                command=command,
                explanation=explanation,
                tool="bash",
                difficulty="easy",
                category="file_ops",
            ))

        return examples

    def generate_text_processing(self, num_examples: int = 100) -> List[ShellExample]:
        """Generate text processing examples"""
        examples = []

        templates = [
            ("Show first {n} lines of {file}",
             "head -n {n} {file}",
             "Display beginning of file"),

            ("Show last {n} lines of {file}",
             "tail -n {n} {file}",
             "Display end of file (useful for logs)"),

            ("Sort {file} alphabetically",
             "sort {file}",
             "Sort lines in ascending order"),

            ("Sort {file} numerically",
             "sort -n {file}",
             "Sort treating content as numbers"),

            ("Remove duplicate lines from {file}",
             "sort {file} | uniq",
             "Sort first, then remove consecutive duplicates"),

            ("Count unique lines in {file}",
             "sort {file} | uniq | wc -l",
             "Pipeline: sort, deduplicate, count"),

            ("Extract column {col} from {file}",
             "cut -f{col} {file}",
             "Cut specific field/column"),

            ("Replace '{old}' with '{new}' in {file}",
             "sed 's/{old}/{new}/g' {file}",
             "Stream editor for text substitution"),

            ("Print lines containing '{pattern}' from {file}",
             "grep '{pattern}' {file}",
             "Search and print matching lines"),

            ("Count occurrences of '{pattern}' in {file}",
             "grep -c '{pattern}' {file}",
             "Grep with count flag"),
        ]

        files = ["data.txt", "log.txt", "input.csv"]
        patterns = ["ERROR", "WARNING", "INFO", "success"]

        for _ in range(num_examples):
            template = self.random.choice(templates)
            instruction_template, command_template, explanation = template

            replacements = {
                "n": str(self.random.choice([5, 10, 20, 50, 100])),
                "file": self.random.choice(files),
                "col": str(self.random.choice([1, 2, 3, 4])),
                "old": self.random.choice(["foo", "bar", "test", "old"]),
                "new": self.random.choice(["baz", "qux", "prod", "new"]),
                "pattern": self.random.choice(patterns),
            }

            instruction = instruction_template.format(**replacements)
            command = command_template.format(**replacements)

            examples.append(ShellExample(
                instruction=instruction,
                command=command,
                explanation=explanation,
                tool="bash",
                difficulty="medium",
                category="text_processing",
            ))

        return examples


class SedCommandGenerator:
    """Generate sed command training examples"""

    def __init__(self, seed: int = 42):
        self.random = random.Random(seed)

    def generate_examples(self, num_examples: int = 100) -> List[ShellExample]:
        """Generate sed command examples"""
        examples = []

        templates = [
            ("Replace all occurrences of '{old}' with '{new}'",
             "s/{old}/{new}/g",
             "Global substitution pattern"),

            ("Replace only first occurrence of '{old}' with '{new}'",
             "s/{old}/{new}/",
             "Single substitution (no g flag)"),

            ("Delete lines containing '{pattern}'",
             "/{pattern}/d",
             "Delete matching lines"),

            ("Print only lines containing '{pattern}'",
             "/{pattern}/p",
             "Print matching lines (use with -n)"),

            ("Insert '{text}' before line {n}",
             "{n}i{text}",
             "Insert text before specified line"),

            ("Append '{text}' after line {n}",
             "{n}a{text}",
             "Append text after specified line"),

            ("Delete line {n}",
             "{n}d",
             "Delete specific line number"),

            ("Replace text on line {n}",
             "{n}s/{old}/{new}/",
             "Substitution on specific line"),

            ("Delete empty lines",
             "/^$/d",
             "Delete lines matching empty pattern"),

            ("Remove leading whitespace",
             "s/^[ \t]*//" ,
             "Remove spaces and tabs from line start"),
        ]

        words = ["foo", "bar", "test", "old", "error", "warning", "debug"]
        patterns = ["ERROR", "WARNING", "TODO", "FIXME"]

        for _ in range(num_examples):
            template = self.random.choice(templates)
            instruction, command_template, explanation = template

            replacements = {
                "old": self.random.choice(words),
                "new": self.random.choice(words),
                "pattern": self.random.choice(patterns),
                "text": self.random.choice(["# Comment", "New line", "Header"]),
                "n": str(self.random.choice([1, 5, 10, 20])),
            }

            command = command_template.format(**replacements)
            instruction_filled = instruction.format(**replacements)

            examples.append(ShellExample(
                instruction=instruction_filled,
                command=command,
                explanation=explanation,
                tool="sed",
                difficulty="medium",
                category="text_transformation",
            ))

        return examples


class AwkCommandGenerator:
    """Generate awk command training examples"""

    def __init__(self, seed: int = 42):
        self.random = random.Random(seed)

    def generate_examples(self, num_examples: int = 100) -> List[ShellExample]:
        """Generate awk command examples"""
        examples = []

        templates = [
            ("Print column {col}",
             "'{print ${col}}'",
             "Print specific field (fields start at $1)"),

            ("Print columns {col1} and {col2}",
             "'{print ${col1}, ${col2}}'",
             "Print multiple fields separated by comma"),

            ("Sum column {col}",
             "'{sum+=${col}} END {print sum}'",
             "Accumulate values and print total at end"),

            ("Count lines",
             "'{count++} END {print count}'",
             "Increment counter for each line"),

            ("Print lines longer than {n} characters",
             "'length>${n}'",
             "Filter by line length"),

            ("Print lines where column {col} > {val}",
             "'${col} > {val}'",
             "Conditional filtering on numeric field"),

            ("Print lines matching pattern '{pattern}'",
             "'/{pattern}/'",
             "Pattern matching (similar to grep)"),

            ("Average column {col}",
             "'{sum+=${col}; count++} END {print sum/count}'",
             "Calculate average of numeric column"),

            ("Print unique values in column {col}",
             "'{a[${col}]++} END {for(i in a) print i}'",
             "Use associative array for uniqueness"),

            ("Count occurrences in column {col}",
             "'{count[${col}]++} END {for(i in count) print i, count[i]}'",
             "Frequency count using associative array"),
        ]

        patterns = ["ERROR", "PASS", "FAIL", "OK"]

        for _ in range(num_examples):
            template = self.random.choice(templates)
            instruction, command_template, explanation = template

            replacements = {
                "col": str(self.random.choice([1, 2, 3, 4, 5])),
                "col1": "1",
                "col2": "2",
                "n": str(self.random.choice([10, 50, 100])),
                "val": str(self.random.choice([0, 10, 100, 1000])),
                "pattern": self.random.choice(patterns),
            }

            command = command_template.format(**replacements)
            instruction_filled = instruction.format(**replacements)

            examples.append(ShellExample(
                instruction=instruction_filled,
                command=command,
                explanation=explanation,
                tool="awk",
                difficulty="medium",
                category="data_analysis",
            ))

        return examples


class ShellScriptingDatasetGenerator:
    """Generate comprehensive shell scripting training dataset"""

    def __init__(self, output_dir: str = "data/shell_scripting", seed: int = 42):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.bash_gen = BashCommandGenerator(seed=seed)
        self.sed_gen = SedCommandGenerator(seed=seed)
        self.awk_gen = AwkCommandGenerator(seed=seed)

    def generate_complete_dataset(
        self,
        num_bash: int = 500,
        num_sed: int = 200,
        num_awk: int = 200,
    ) -> str:
        """
        Generate complete shell scripting dataset.

        Args:
            num_bash: Number of bash examples
            num_sed: Number of sed examples
            num_awk: Number of awk examples

        Returns:
            Path to generated dataset
        """
        print(f"Generating shell scripting dataset...")

        # Generate examples
        bash_file_ops = self.bash_gen.generate_file_operations(num_bash // 2)
        bash_text_proc = self.bash_gen.generate_text_processing(num_bash // 2)
        sed_examples = self.sed_gen.generate_examples(num_sed)
        awk_examples = self.awk_gen.generate_examples(num_awk)

        all_examples = bash_file_ops + bash_text_proc + sed_examples + awk_examples

        print(f"Generated {len(all_examples)} total examples:")
        print(f"  - Bash: {len(bash_file_ops + bash_text_proc)}")
        print(f"  - Sed: {len(sed_examples)}")
        print(f"  - Awk: {len(awk_examples)}")

        # Shuffle
        random.shuffle(all_examples)

        # Save in multiple formats
        self._save_jsonl(all_examples, "train.jsonl")
        self._save_conversational(all_examples, "train_conversational.txt")
        self._save_instruction(all_examples, "train_instruction.txt")

        print(f"Dataset saved to: {self.output_dir}")

        return str(self.output_dir / "train.jsonl")

    def _save_jsonl(self, examples: List[ShellExample], filename: str):
        """Save in JSONL format"""
        output_path = self.output_dir / filename

        with open(output_path, 'w') as f:
            for ex in examples:
                entry = {
                    "instruction": ex.instruction,
                    "command": ex.command,
                    "explanation": ex.explanation,
                    "tool": ex.tool,
                    "difficulty": ex.difficulty,
                    "category": ex.category,
                }
                f.write(json.dumps(entry) + "\n")

        print(f"Saved JSONL: {output_path}")

    def _save_conversational(self, examples: List[ShellExample], filename: str):
        """Save in conversational format"""
        output_path = self.output_dir / filename

        with open(output_path, 'w') as f:
            for ex in examples:
                f.write(f"User: {ex.instruction}\n\n")
                f.write(f"Assistant: {ex.command}\n\n")
                f.write(f"Explanation: {ex.explanation}\n")
                f.write(f"Tool: {ex.tool}\n")
                f.write(f"\n{'='*80}\n\n")

        print(f"Saved conversational: {output_path}")

    def _save_instruction(self, examples: List[ShellExample], filename: str):
        """Save in instruction format"""
        output_path = self.output_dir / filename

        with open(output_path, 'w') as f:
            for ex in examples:
                f.write(f"### Instruction:\n")
                f.write(f"Generate a {ex.tool} command for: {ex.instruction}\n\n")
                f.write(f"### Response:\n")
                f.write(f"```{ex.tool}\n{ex.command}\n```\n\n")
                f.write(f"{ex.explanation}\n")
                f.write(f"\n{'='*80}\n\n")

        print(f"Saved instruction: {output_path}")


def create_shell_scripting_dataset(
    output_dir: str = "data/shell_scripting",
    num_examples: int = 900,
) -> str:
    """
    Create shell scripting dataset.

    Args:
        output_dir: Output directory
        num_examples: Total number of examples

    Returns:
        Path to dataset
    """
    generator = ShellScriptingDatasetGenerator(output_dir=output_dir)

    return generator.generate_complete_dataset(
        num_bash=int(num_examples * 0.55),  # 55% bash
        num_sed=int(num_examples * 0.22),   # 22% sed
        num_awk=int(num_examples * 0.22),   # 22% awk
    )


if __name__ == "__main__":
    dataset_path = create_shell_scripting_dataset(num_examples=900)
    print(f"\nDataset created: {dataset_path}")
