## Continuous Monitoring and Evaluation System

Comprehensive system for monitoring model training progress and evaluating quality against industry standards using Gemini AI agent.

**Key Features:**
- 🤖 **Gemini AI Analysis** - Intelligent insights and recommendations
- 📊 **Industry Standards** - Based on BFCL, LLM evaluation best practices
- 🐚 **Shell Scripting** - Train on bash, sed, and awk commands
- ⏰ **Automated Monitoring** - Cron jobs for 24/7 surveillance
- 📈 **Progress Tracking** - Assess readiness for production

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Gemini AI Agent](#gemini-ai-agent)
- [Evaluation Framework](#evaluation-framework)
- [Shell Scripting Training](#shell-scripting-training)
- [Continuous Monitoring](#continuous-monitoring)
- [Quality Standards](#quality-standards)
- [Training Datasets](#training-datasets)
- [Research Background](#research-background)

## Overview

This system provides:

1. **Gemini-Powered Analysis** - AI agent analyzes training metrics and provides insights
2. **Comprehensive Evaluation** - Test function calling, shell scripting, general quality
3. **Automated Monitoring** - Cron jobs run checks every 6 hours + daily reports
4. **Quality Standards** - Industry benchmarks for model progression
5. **Training Datasets** - Bash, sed, awk command generation data

```
┌──────────────────────────────────────────────────────┐
│           Continuous Monitoring System                │
└──────────────────────────────────────────────────────┘
                        │
        ┌───────────────┼───────────────┐
        │               │               │
        ▼               ▼               ▼
┌─────────────┐ ┌─────────────┐ ┌─────────────┐
│   Gemini    │ │ Evaluation  │ │   Cron      │
│   Agent     │ │ Framework   │ │   Jobs      │
└─────────────┘ └─────────────┘ └─────────────┘
        │               │               │
        └───────────────┼───────────────┘
                        ▼
            ┌───────────────────────┐
            │  Quality Assessment   │
            │  & Recommendations    │
            └───────────────────────┘
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -e .
pip install google-generativeai  # For Gemini AI
```

### 2. Set Up Gemini API

Get an API key from [Google AI Studio](https://aistudio.google.com/):

```bash
export GEMINI_API_KEY="your-api-key-here"

# Add to shell profile for persistence
echo 'export GEMINI_API_KEY="your-key"' >> ~/.bashrc
```

### 3. Setup Continuous Monitoring

```bash
# Interactive setup with cron jobs
bash setup_monitoring.sh

# This creates:
# - Monitoring checks every 6 hours
# - Daily comprehensive reports at 2 AM
# - Alert system for anomalies
```

### 4. Test Immediately

```bash
# Run single monitoring check
python -m scripts.continuous_monitor --check-anomalies

# Generate daily report
python -m scripts.continuous_monitor --daily-report
```

### 5. Generate Training Datasets

```bash
# Generate shell scripting dataset (bash, sed, awk)
python -m nanochat.shell_scripting_dataset

# This creates 900+ examples in:
# - data/shell_scripting/train.jsonl
# - data/shell_scripting/train_conversational.txt
# - data/shell_scripting/train_instruction.txt
```

## Gemini AI Agent

### Overview

The Gemini monitoring agent provides intelligent analysis of training progress:

- **Metrics Analysis** - Interpret loss, accuracy, convergence
- **Anomaly Detection** - Identify unusual patterns
- **Comparative Analysis** - Compare experiments
- **Recommendations** - Suggest next steps
- **Progress Reports** - Natural language summaries

### Usage

```python
from nanochat.gemini_monitor import GeminiMonitorAgent

# Create agent
agent = GeminiMonitorAgent(api_key="your-key")

# Analyze training metrics
analysis = agent.analyze_training_metrics(
    metrics={"loss": 2.3, "accuracy": 0.87},
    experiment_config=config,
    historical_metrics=history,
)

print(analysis['analysis'])  # AI-generated insights
```

### Features

#### 1. Metrics Analysis

```python
# Analyze current training state
result = agent.analyze_training_metrics(
    metrics={
        "loss": 2.45,
        "perplexity": 11.8,
        "accuracy": 0.85,
        "function_call_accuracy": 0.88,
    },
    experiment_config={
        "depth": 12,
        "width": 768,
        "nested_levels": 3,
    }
)

# AI provides:
# - Quality assessment
# - Training health check
# - Identified concerns
# - Actionable recommendations
```

#### 2. Anomaly Detection

```python
# Detect performance degradation
anomalies = agent.detect_anomalies(
    current_metrics={"loss": 2.8, "accuracy": 0.75},
    baseline_metrics={"loss": 2.3, "accuracy": 0.85},
    threshold=0.1,  # 10% deviation
)

if anomalies['has_anomalies']:
    print(anomalies['analysis'])  # AI explains what's wrong
```

#### 3. Experiment Comparison

```python
# Compare multiple experiments
comparison = agent.compare_experiments(
    experiments=[exp1, exp2, exp3],
    comparison_metrics=["loss", "accuracy", "training_time"]
)

# Returns best experiment + insights
```

#### 4. Progress Reports

```python
# Generate comprehensive report
report = agent.generate_progress_report(
    experiment_id="exp_123",
    metrics_history=all_metrics,
    config=experiment_config,
)

# Markdown-formatted report with:
# - Training progress assessment
# - Quality evaluation
# - Function calling readiness
# - Recommendations
```

### Without Gemini API

If `GEMINI_API_KEY` is not set, the system provides mock analysis:

- Still functional for basic monitoring
- Uses heuristic-based assessment
- No AI-powered insights
- Good for testing/development

## Evaluation Framework

### Industry Standards (2025-2026)

Based on latest research, we define quality thresholds:

```python
from nanochat.evaluation_framework import EvaluationStandards

standards = EvaluationStandards(
    # Function calling (BFCL benchmarks)
    function_call_accuracy=0.85,    # 85% correct calls
    function_param_accuracy=0.90,    # 90% correct parameters
    multi_turn_success=0.75,         # 75% multi-turn success

    # Shell scripting
    bash_correctness=0.80,           # 80% correct bash
    sed_correctness=0.75,            # 75% correct sed
    awk_correctness=0.75,            # 75% correct awk
    syntax_validity=0.95,            # 95% valid syntax

    # General quality
    min_perplexity=15.0,             # Max acceptable perplexity
    instruction_following=0.85,      # 85% instruction following

    # Agentic (BFCL-v4 style)
    task_completion=0.70,            # 70% tasks completed
    plan_quality=0.75,               # 75% good plans
    step_efficiency=0.80,            # 80% efficient execution
)
```

### Function Calling Evaluation

Based on [Berkeley Function Calling Leaderboard (BFCL)](https://gorilla.cs.berkeley.edu/leaderboard.html) methodology:

```python
from nanochat.evaluation_framework import FunctionCallingEvaluator

evaluator = FunctionCallingEvaluator(tools_schema=tools)

# Evaluate single call (AST-based comparison)
result = evaluator.evaluate_function_call(
    predicted_call="<function_call>...</function_call>",
    ground_truth={"name": "calculator", "arguments": {"op": "add"}}
)

print(f"Score: {result.score}")  # 1.0 if perfect match
print(f"Passed: {result.passed}")  # True if meets threshold
```

#### Multi-Turn Evaluation (BFCL-v3 Style)

```python
# Evaluate conversation with multiple tool uses
result = evaluator.evaluate_multi_turn(
    conversation=[
        {"role": "user", "content": "What's 15 * 27?"},
        {"role": "assistant", "content": "<function_call>..."},
        {"role": "tool", "content": "405"},
        {"role": "assistant", "content": "The answer is 405"}
    ],
    expected_calls=[{"name": "calculator", "arguments": {...}}]
)
```

### Shell Scripting Evaluation

Evaluate bash, sed, and awk command generation:

```python
from nanochat.evaluation_framework import ShellScriptingEvaluator

evaluator = ShellScriptingEvaluator()

# Evaluate bash command
result = evaluator.evaluate_bash_command(
    predicted="find . -name '*.py' | wc -l",
    test_cases=[
        {"input": "...", "expected_output": "42"},
    ],
    sandbox=True  # Run in safe environment
)

# Evaluate sed command
result = evaluator.evaluate_sed_command(
    predicted="sed 's/foo/bar/g'",
    input_text="foo foo foo",
    expected_output="bar bar bar",
)

# Evaluate awk command
result = evaluator.evaluate_awk_command(
    predicted="awk '{print $1}'",
    input_text="hello world\nfoo bar",
    expected_output="hello\nfoo",
)
```

### Comprehensive Evaluation

```python
from nanochat.evaluation_framework import create_evaluator

evaluator = create_evaluator()

# Evaluate complete model
results = evaluator.evaluate_model(
    model=model,
    tokenizer=tokenizer,
    test_suite={
        "function_calling": fc_tests,
        "shell_scripting": shell_tests,
    }
)

# Results include:
# - Function calling scores
# - Shell scripting scores
# - Readiness assessment
# - Recommendations

if results['readiness_assessment']['status'] == "READY":
    print("✅ Model ready for production!")
```

## Shell Scripting Training

### Dataset Generation

Generate comprehensive training data for bash, sed, awk:

```python
from nanochat.shell_scripting_dataset import create_shell_scripting_dataset

# Generate 900 examples (500 bash, 200 sed, 200 awk)
dataset_path = create_shell_scripting_dataset(
    output_dir="data/shell_scripting",
    num_examples=900
)
```

### Dataset Structure

Generated datasets include:

**Bash Commands:**
- File operations (ls, find, cp, mv, rm, etc.)
- Text processing (head, tail, sort, uniq, etc.)
- Pipelines and redirection
- 55% of total examples

**Sed Commands:**
- Text substitution patterns
- Line deletion and insertion
- Pattern matching
- 22% of total examples

**Awk Commands:**
- Column extraction
- Data aggregation (sum, average, count)
- Pattern filtering
- Associative arrays
- 22% of total examples

### Training Example

```json
{
  "instruction": "Sort data.csv numerically",
  "command": "sort -n data.csv",
  "explanation": "Sort treating content as numbers",
  "tool": "bash",
  "difficulty": "medium",
  "category": "text_processing"
}
```

### Integration with Training

```bash
# 1. Generate dataset
python -m nanochat.shell_scripting_dataset

# 2. Combine with function calling data
cat data/shell_scripting/train.jsonl \
    data/function_calling/train.jsonl \
    > data/combined/train.jsonl

# 3. Train model
python -m scripts.chat_sft \
  --train_data_path data/combined/train.jsonl \
  --model_checkpoint checkpoints/ternary_base \
  --num_epochs 3
```

## Continuous Monitoring

### Cron Job Setup

The `setup_monitoring.sh` script creates:

**Every 6 Hours** (Active Development):
```bash
0 */6 * * * cd /path/to/nanochat && python -m scripts.continuous_monitor --check-anomalies
```

**Daily at 2 AM** (Reports):
```bash
0 2 * * * cd /path/to/nanochat && python -m scripts.continuous_monitor --daily-report
```

### Monitoring Checks

Each check performs:

1. **Load Latest Metrics** - From experiment tracker
2. **AI Analysis** - Gemini analyzes training progress
3. **Anomaly Detection** - Compare against baseline
4. **Alert Generation** - Create alerts for issues
5. **Report Saving** - Save to `monitoring_reports/`

### Daily Reports

Daily reports include:

- **Summary** - All experiments in last 24 hours
- **Progress Analysis** - For each experiment
- **Quality Assessment** - Against standards
- **Recommendations** - Next steps from Gemini AI

Reports saved to: `monitoring_reports/daily_YYYYMMDD.md`

### Viewing Logs

```bash
# Real-time monitoring
tail -f monitoring_logs/cron.log

# View latest report
ls -t monitoring_reports/*.json | head -1 | xargs cat | jq .

# Check alerts
cat monitoring_alerts.json | jq .
```

## Quality Standards

### Production Readiness Criteria

Model is considered **READY** when:

✅ **Function Calling** ≥85% accuracy
✅ **Multi-turn Success** ≥75%
✅ **Parameter Accuracy** ≥90%
✅ **Bash Correctness** ≥80%
✅ **Sed Correctness** ≥75%
✅ **Awk Correctness** ≥75%
✅ **Perplexity** ≤15.0
✅ **Syntax Validity** ≥95%

### Assessment Levels

**READY** - All standards met, deploy to production
**PARTIALLY_READY** - Some standards met, additional training recommended
**NOT_READY** - Standards not met, significant training needed

### Custom Standards

```python
# Define custom quality bar
from nanochat.evaluation_framework import EvaluationStandards

my_standards = EvaluationStandards(
    function_call_accuracy=0.90,  # Higher bar
    bash_correctness=0.85,
    # ... other metrics
)

evaluator = create_evaluator(standards=my_standards)
```

## Training Datasets

### Recommended Datasets (2025-2026)

#### Function Calling

1. **ToolACE** - 27K diverse API calls
   - Source: https://huggingface.co/datasets/ToolACE
   - Features: 26,507 APIs, complex multi-step tasks
   - Quality: Auto-generated with verification

2. **HardGen** - 27K verified trajectories
   - Average 3.21 tool calls per trace
   - 62% multi-tool interactions
   - Published: January 2025

3. **Berkeley Function Calling** - BFCL benchmark
   - Source: https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard
   - Official evaluation dataset

#### Shell Scripting

1. **NL2Bash** - 40,939 training pairs
   - Source: https://arxiv.org/html/2502.06858v1
   - Natural language → bash translation
   - Manually verified subset

2. **ScriptSmith** - 153 verified tasks
   - Source: https://arxiv.org/html/2409.17166v1
   - Complex bash script generation
   - Automated assessment included

3. **Our Generated Dataset** - 900 examples
   - Bash, sed, awk commands
   - Multiple difficulty levels
   - Integrated explanations

### Dataset Integration

```python
# Download and prepare datasets
from datasets import load_dataset

# Load ToolACE
toolace = load_dataset("ToolACE/ToolACE")

# Load BFCL
bfcl = load_dataset("gorilla-llm/Berkeley-Function-Calling-Leaderboard")

# Generate shell scripting data
from nanochat.shell_scripting_dataset import create_shell_scripting_dataset
shell_data = create_shell_scripting_dataset()

# Combine for training
# ... merge datasets and train
```

## Research Background

### Evaluation Metrics & Benchmarks

**Berkeley Function Calling Leaderboard (BFCL)**
- V1: AST-based evaluation metric
- V2: Enterprise and OSS functions
- V3: Multi-turn interactions
- V4: Holistic agentic evaluation
- Source: [BFCL Website](https://gorilla.cs.berkeley.edu/leaderboard.html)

**Key Metrics (2025-2026):**
- Traditional: BLEU, ROUGE, METEOR, BERTScore
- Accuracy: Precision, recall, F1
- Agentic: Task completion, plan quality, step efficiency
- RAG: Context recall, faithfulness, citation coverage

**LLM-as-Judge:**
- Uses LLM to evaluate outputs
- More nuanced than exact matching
- Correlation with human judgment
- Source: [LLM Evaluation Guide 2025](https://www.confident-ai.com/blog/llm-evaluation-metrics-everything-you-need-for-llm-evaluation)

### Gemini AI Integration

**Interactions API (Late 2025):**
- Stateful multi-turn workflows
- Server-side state management
- Background execution
- Remote MCP tool support
- Source: [Google Developers Blog](https://developers.googleblog.com/building-agents-with-the-adk-and-the-new-interactions-api/)

**Deep Research Agent:**
- Complex research tasks
- Google search integration
- URL context analysis
- Source: [Gemini API Docs](https://ai.google.dev/gemini-api/docs/deep-research)

### Shell Scripting Datasets

**NL2Bash (February 2025):**
- 40,939 training pairs
- 600 verified test pairs
- Natural language → bash translation
- Source: [arXiv:2502.06858](https://arxiv.org/html/2502.06858v1)

**ScriptSmith (September 2024):**
- Automated bash script generation
- 153 tasks from CodeSift
- LLM-based assessment and refinement
- Source: [arXiv:2409.17166](https://arxiv.org/html/2409.17166v1)

### Function Calling Datasets

**ToolACE (2025):**
- 26,507 diverse APIs
- Agentic pipeline for generation
- Dual-layer verification
- Source: [OpenReview](https://openreview.net/forum?id=8EB8k6DdCU)

**HardGen (January 2025):**
- 27K high-quality trajectories
- 1-8 tool calls per trace
- Verifiable reasoning
- Source: [arXiv:2601.01498](https://arxiv.org/html/2601.01498)

## Troubleshooting

### Gemini API Issues

**Problem**: "GEMINI_API_KEY not set"
**Solution**:
```bash
export GEMINI_API_KEY="your-key"
# Or use mock responses for testing
```

**Problem**: Rate limits
**Solution**:
- Use caching for repeated queries
- Reduce monitoring frequency
- Upgrade API plan

### Evaluation Issues

**Problem**: Bash commands failing in sandbox
**Solution**:
- Check command syntax first
- Disable sandbox for testing: `sandbox=False`
- Review security policies

**Problem**: Low evaluation scores
**Solution**:
- Check test case quality
- Verify ground truth correctness
- Adjust thresholds if too strict

### Monitoring Issues

**Problem**: Cron jobs not running
**Solution**:
```bash
# Check cron service
sudo systemctl status cron

# View cron logs
grep CRON /var/log/syslog

# Test script manually
python -m scripts.continuous_monitor
```

**Problem**: No metrics found
**Solution**:
- Ensure experiments are running
- Check tracking directory path
- Verify experiment tracker is logging correctly

## Best Practices

### 1. Start with Standards

Define clear quality standards before training:

```python
# Set production-grade standards
standards = EvaluationStandards(
    function_call_accuracy=0.90,  # High bar
    bash_correctness=0.85,
    # ...
)
```

### 2. Monitor Early and Often

Set up monitoring from day one:

```bash
# Run monitoring every 6 hours during active development
bash setup_monitoring.sh  # Select option 1
```

### 3. Review Daily Reports

Check daily reports for trends:

```bash
cat monitoring_reports/daily_$(date +%Y%m%d).md
```

### 4. Use Gemini AI

Get AI insights for complex decisions:

```python
# Ask Gemini for recommendations
recommendations = agent.recommend_next_steps(
    current_state=latest_metrics,
    goals=your_goals
)
```

### 5. Train on Diverse Data

Combine multiple datasets:

```bash
# Function calling + shell scripting + general instruction following
cat data/function_calling/*.jsonl \
    data/shell_scripting/*.jsonl \
    data/instruction/*.jsonl \
    > data/combined/train.jsonl
```

## Next Steps

1. **Setup Monitoring** - Run `bash setup_monitoring.sh`
2. **Generate Datasets** - Create shell scripting and function calling data
3. **Define Standards** - Set quality thresholds for your use case
4. **Train Model** - Use combined datasets
5. **Monitor Progress** - Review daily reports and Gemini insights
6. **Iterate** - Adjust based on recommendations
7. **Deploy** - When readiness assessment shows "READY"

## Resources

### Documentation
- [BFCL Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html)
- [LLM Evaluation Guide](https://www.confident-ai.com/blog/llm-evaluation-metrics-everything-you-need-for-llm-evaluation)
- [Gemini API Docs](https://ai.google.dev/gemini-api/docs/interactions)

### Research Papers
- [ToolACE (2025)](https://openreview.net/forum?id=8EB8k6DdCU)
- [NL2Bash (2025)](https://arxiv.org/html/2502.06858v1)
- [ScriptSmith (2024)](https://arxiv.org/html/2409.17166v1)
- [HardGen (2025)](https://arxiv.org/html/2601.01498)

### Datasets
- [ToolACE on HuggingFace](https://huggingface.co/datasets/ToolACE/ToolACE)
- [BFCL on HuggingFace](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard)

## License

MIT (same as nanochat)
