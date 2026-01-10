## Automated ML Pipeline

Complete automation system for training, evaluating, and deploying Ternary GPT models. This system implements cutting-edge MLOps and LLMOps practices from 2025-2026 research, including hyperparameter optimization, continuous training, and automated deployment.

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Quick Start](#quick-start)
- [Pipeline Modes](#pipeline-modes)
- [CI/CD Integration](#cicd-integration)
- [Experiment Tracking](#experiment-tracking)
- [Best Practices](#best-practices)
- [Research Background](#research-background)

## Overview

The automated pipeline handles the complete ML lifecycle:

```
┌──────────────────────────────────────────────────────────────┐
│                    Automated ML Pipeline                     │
└──────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
        ▼                     ▼                     ▼
┌───────────────┐    ┌────────────────┐    ┌──────────────┐
│  Data Gen     │    │  HPO Training  │    │  Continuous  │
│  & Augment    │    │  & Evaluation  │    │  Monitoring  │
└───────────────┘    └────────────────┘    └──────────────┘
        │                     │                     │
        │                     │                     │
        ▼                     ▼                     ▼
┌───────────────────────────────────────────────────────────────┐
│               Experiment Tracking & Versioning                │
└───────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌───────────────────────────────────────────────────────────────┐
│              Model Deployment & Serving                       │
└───────────────────────────────────────────────────────────────┘
```

### Core Components

1. **Hyperparameter Optimization** - Automated search for best configurations
2. **Synthetic Data Generation** - Self-improving data pipelines
3. **Continuous Training** - Automated retraining on performance degradation
4. **Experiment Tracking** - MLflow-style tracking and versioning
5. **CI/CD Integration** - GitHub Actions workflows for automation
6. **Model Monitoring** - Continuous performance monitoring

## Key Features

### 🔍 Hyperparameter Optimization

Automated search across hyperparameter space:
- **Methods**: Random search, Bayesian optimization
- **Search Space**: Architecture, quantization, optimization params
- **Parallel Trials**: Run multiple experiments simultaneously
- **Early Stopping**: Stop unpromising trials early
- **Best Model Selection**: Automatic selection of optimal configuration

### 📊 Synthetic Data Generation

Automated dataset creation and augmentation:
- **Function Calling Data**: Auto-generate tool use examples
- **Quality Filtering**: Filter low-quality synthetic data
- **Augmentation**: Paraphrasing, back-translation, variations
- **Continuous Generation**: Daily data generation pipelines

### 🔄 Continuous Training

Self-improving model pipelines:
- **Performance Monitoring**: Track metrics over time
- **Drift Detection**: Detect when performance degrades
- **Automatic Retraining**: Trigger retraining on threshold
- **Model Versioning**: Track all model versions

### 📈 Experiment Tracking

Complete experiment management:
- **Configuration Logging**: Track all hyperparameters
- **Metrics Tracking**: Log training and evaluation metrics
- **Artifact Storage**: Save models, datasets, logs
- **Comparison Tools**: Compare experiments side-by-side

### 🚀 CI/CD Integration

Automated deployment workflows:
- **Automated Testing**: Run tests on every commit
- **Scheduled Training**: Daily/weekly training runs
- **Model Deployment**: Automatic deployment of best models
- **Performance Monitoring**: 24/7 model monitoring

## Quick Start

### 1. Install Dependencies

```bash
pip install -e .
```

### 2. Run Hyperparameter Optimization

```bash
# Run HPO with 10 trials
python -m scripts.run_automation \
  --mode hpo \
  --experiment_name my_hpo \
  --n_trials 10 \
  --gpu_count 1
```

### 3. Generate Synthetic Data

```bash
# Generate 1000 examples with augmentation
python -m scripts.run_automation \
  --mode data_gen \
  --num_examples 1000 \
  --augment \
  --filter_quality
```

### 4. Run Continuous Training

```bash
# Monitor and retrain if needed
python -m scripts.run_automation \
  --mode continuous \
  --base_model_path checkpoints/base \
  --eval_data_path data/eval.jsonl \
  --retrain_threshold 0.05
```

## Pipeline Modes

### Hyperparameter Optimization Mode

Searches for optimal hyperparameters:

```python
from nanochat.pipeline_automation import create_hpo_experiment

# Create HPO experiment
experiment_id, trials = create_hpo_experiment(
    experiment_name="my_experiment",
    n_trials=20,
)

# Trials are automatically tracked
# Best configuration is saved to experiments/{experiment_id}/best_config.json
```

**Configuration Space:**
- **Architecture**: depth (8-16), width (512-1024), n_head (4-8)
- **Ternary**: threshold (0.01-0.1)
- **Nested Learning**: levels (2-4)
- **Stochastic**: depth (0-0.2), noise (0.0001-0.01)
- **Optimization**: lr (0.0001-0.01), weight_decay (0-0.1)

**Output:**
- `experiments/{experiment_id}/` - All trial results
- `experiments/{experiment_id}/best_config.json` - Best configuration
- Individual trial dirs with configs and metrics

### Data Generation Mode

Generates and augments training data:

```python
from nanochat.pipeline_automation import AutomatedDataGenerator

generator = AutomatedDataGenerator(
    output_dir="data/automated",
    quality_threshold=0.7,
)

# Generate function calling data
dataset_path = generator.generate_function_calling_data(
    num_examples=1000,
)

# Augment dataset
augmented_path = generator.augment_dataset(
    dataset_path,
    augmentation_factor=2,
)

# Filter by quality
filtered_path = generator.filter_by_quality(dataset_path)
```

**Features:**
- **Multiple Tool Types**: Calculator, weather, search, multi-tool
- **Quality Scoring**: Filter low-quality examples
- **Augmentation**: 2-5x dataset expansion
- **Format Support**: Conversational, instruction, chat formats

### Continuous Training Mode

Monitors and retrains models automatically:

```python
from nanochat.pipeline_automation import ContinuousTrainingPipeline, ExperimentTracker, AutomatedDataGenerator

tracker = ExperimentTracker()
data_gen = AutomatedDataGenerator()

pipeline = ContinuousTrainingPipeline(
    base_model_path="checkpoints/base",
    data_generator=data_gen,
    tracker=tracker,
    retrain_threshold=0.05,  # 5% performance drop
)

# Monitor performance
metrics = pipeline.monitor_performance(
    model_path="checkpoints/base",
    eval_data_path="data/eval.jsonl",
)

# Auto-retrain if needed
if pipeline.should_retrain(metrics):
    new_model = pipeline.trigger_retraining()
```

**Features:**
- **Performance Monitoring**: Track loss, perplexity, accuracy
- **Threshold-Based Retraining**: Auto-retrain on degradation
- **Incremental Data**: Add new data to training set
- **Version Control**: Track all model versions

## CI/CD Integration

### GitHub Actions Workflows

Two main workflows are provided:

#### 1. Automated Training (`automated_training.yml`)

Triggers:
- **Manual**: Via GitHub UI or API
- **Scheduled**: Daily at 2 AM UTC (data generation)
- **On Push**: When nanochat code changes

Modes:
- **HPO**: Run hyperparameter optimization
- **Data Gen**: Generate synthetic training data
- **Continuous**: Monitor and retrain

```bash
# Trigger manually via GitHub CLI
gh workflow run automated_training.yml \
  -f mode=hpo \
  -f n_trials=10
```

#### 2. Model Monitoring (`model_monitoring.yml`)

Triggers:
- **Scheduled**: Every 6 hours
- **Manual**: Via GitHub UI

Actions:
- Check model performance
- Create performance reports
- Trigger retraining if degraded
- Create GitHub issues for degradation

### Setting Up CI/CD

1. **Configure Self-Hosted Runner** (for GPU jobs):
   ```bash
   # On your GPU machine
   ./config.sh --url https://github.com/YOUR_USERNAME/nanochat
   ./run.sh
   ```

2. **Set Repository Secrets** (if needed):
   - `HUGGINGFACE_TOKEN` - For model deployment
   - `WANDB_API_KEY` - For experiment tracking

3. **Enable Workflows**:
   - Go to Actions tab in GitHub
   - Enable workflows
   - Configure permissions

### Workflow Outputs

Each workflow produces artifacts:
- **generated-data**: Synthetic datasets
- **hpo-results**: HPO experiment results
- **retrained-model**: New model checkpoints
- **performance-metrics**: Performance reports

Access via GitHub Actions UI or API:
```bash
gh run download <run-id>
```

## Experiment Tracking

### Experiment Structure

```
experiments/
├── {experiment_id}/
│   ├── metadata.json          # Experiment metadata
│   ├── best_config.json       # Best configuration (HPO)
│   ├── {run_id_1}/
│   │   ├── config.json        # Run configuration
│   │   ├── metrics.jsonl      # Training metrics (streaming)
│   │   └── checkpoints/       # Model checkpoints
│   ├── {run_id_2}/
│   │   └── ...
│   └── ...
```

### Tracking API

```python
from nanochat.pipeline_automation import ExperimentTracker

tracker = ExperimentTracker(tracking_dir="experiments")

# Create experiment
experiment_id = tracker.create_experiment(
    name="my_experiment",
    description="Testing new architecture"
)

# Log run
from nanochat.pipeline_automation import ExperimentConfig
config = ExperimentConfig(...)
tracker.log_run(config)

# Log metrics
tracker.log_metrics(
    experiment_id,
    run_id,
    {"loss": 2.5, "accuracy": 0.85},
    step=100
)

# Update status
tracker.update_run_status(
    experiment_id,
    run_id,
    status="completed",
    final_metrics={"final_loss": 2.3}
)

# Get best run
best = tracker.get_best_run(
    experiment_id,
    metric="loss",
    mode="min"
)
```

### Viewing Results

```python
# List all experiments
tracker.list_experiments()

# Compare runs
import json
from pathlib import Path

exp_dir = Path("experiments") / experiment_id
for run_dir in exp_dir.iterdir():
    if run_dir.is_dir():
        with open(run_dir / "config.json") as f:
            config = json.load(f)
        print(f"{run_dir.name}: {config.get('metrics', {})}")
```

## Best Practices

### 1. Start with HPO

Before full training, run HPO to find optimal hyperparameters:

```bash
# Quick HPO (10 trials, short training)
python -m scripts.run_automation \
  --mode hpo \
  --n_trials 10 \
  --experiment_name quick_hpo

# Use best config for full training
python -m scripts.ternary_train -- \
  $(cat experiments/{experiment_id}/best_config.json | jq -r '.config_args[]')
```

### 2. Automate Data Generation

Set up daily data generation to continuously improve:

```yaml
# In .github/workflows/automated_training.yml
on:
  schedule:
    - cron: '0 2 * * *'  # Daily at 2 AM
```

### 3. Monitor Continuously

Enable continuous monitoring to catch degradation early:

```bash
# Monitor every 6 hours (in workflow)
on:
  schedule:
    - cron: '0 */6 * * *'
```

### 4. Version Everything

Track all experiments, datasets, and models:

```python
# Tag datasets with timestamps
dataset_path = generator.generate_function_calling_data(...)
# Saved to: data/automated/function_calling_1234567890/

# Tag experiments
experiment_id = tracker.create_experiment(
    name=f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
)
```

### 5. Use Early Stopping

For HPO, implement early stopping to save compute:

```python
# In run_automation.py
if i >= 3:
    success_rate = completed_count / i
    if success_rate < 0.5:
        print("Too many failures, stopping early")
        break
```

## Advanced Usage

### Custom HPO Configuration

```python
from nanochat.pipeline_automation import HyperparameterConfig, HyperparameterOptimizer

# Define custom search space
config = HyperparameterConfig(
    depth=(12, 24, 4),  # Search 12, 16, 20, 24
    width=(768, 1536, 256),
    n_head=(6, 12, 2),
    ternary_threshold=(0.03, 0.07),  # Narrower range
    nested_levels=[3, 4],  # Only 3 or 4 levels
    lr=(0.001, 0.005),  # Narrower LR range
)

# Create optimizer
optimizer = HyperparameterOptimizer(
    config=config,
    method="random",  # or "bayesian"
    n_trials=50,
    seed=42
)

# Generate trials
trials = optimizer.generate_trials("custom_experiment")
```

### Custom Data Generation

```python
from nanochat.function_calling_dataset import FunctionCallingDatasetGenerator
from nanochat.function_calling import ToolRegistry

# Create custom tools
registry = ToolRegistry()

@registry.register_function(
    name="custom_tool",
    description="My custom tool",
    parameters=[...]
)
def custom_tool(...):
    ...

# Generate with custom tools
generator = FunctionCallingDatasetGenerator(registry)
examples = generator.generate_dataset(
    num_calculator=200,
    num_weather=100,
    num_multi_tool=50,
)
```

### Integration with External Tools

#### Weights & Biases

```python
import wandb

# In training loop
wandb.init(project="nanochat", name=experiment_id)

# Log metrics
wandb.log({"loss": loss, "accuracy": acc})

# Log artifacts
wandb.save("checkpoints/model.pt")
```

#### MLflow

```python
import mlflow

# Start run
with mlflow.start_run(run_name=run_id):
    # Log params
    mlflow.log_params(config.to_dict())

    # Log metrics
    mlflow.log_metrics({"loss": loss})

    # Log model
    mlflow.pytorch.log_model(model, "model")
```

## Research Background

This automation system implements state-of-the-art practices from 2025-2026 research:

### MLOps & AutoML

**Key Findings (2025-2026):**
- **AutoML + MLOps Integration**: Recent frameworks integrate AutoML for model selection with MLOps for deployment and monitoring ([IET Research, 2025](https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/cim2.70047))
- **Automated Hyperparameter Optimization**: Bayesian optimization significantly reduces search time ([AutoML.org](https://www.automl.org/hpo-overview/))
- **Continuous Training**: Automation enables faster iteration and adaptation ([MLOps Principles](https://ml-ops.org/content/mlops-principles))

**Market Growth:**
- By 2025-2026, automation is no longer optional - businesses expect faster releases and AI systems that adapt automatically ([Visual Path Blogs](https://visualpathblogs.com/mlops/ml-lifecycle-automation/))

### LLM Training Automation

**RLVR (Reinforcement Learning with Verifiable Rewards):**
- Proven high capability per dollar in 2025
- Most capability progress defined by longer RL runs rather than larger models
- Expected to expand beyond math/coding into chemistry and biology in 2026
- ([State of LLMs 2025](https://magazine.sebastianraschka.com/p/state-of-llms-2025))

**Inference-Time Scaling:**
- Increased focus in 2026 on spending more compute during inference
- Better results through longer generation time
- ([2025 Year in LLMs](https://simonwillison.net/2025/Dec/31/the-year-in-llms/))

**Enterprise Adoption:**
- 65% of enterprises actively using LLMs by mid-2024 (nearly double from late 2022)
- Experimental pilots → large-scale deployments
- ([LLM Training Guide 2026](https://www.nexgencloud.com/blog/thought-leadership/a-guide-to-llm-training-in-enterprises))

**LLMOps Tools:**
- **LangSmith**: Automated evaluations, prompt versioning, production monitoring
- **MLflow**: Governance, versioning, reproducible deployment
- ([LLMOps Tools 2026](https://research.aimultiple.com/llmops-tools/))

**Deployment Time Reduction:**
- Robust LLMOps reduces deployment time through automated testing, validation, and continuous deployment
- Improves reliability via continuous monitoring and automated drift mitigation

### Synthetic Data Generation

**Market Projection:**
- $3.5 billion market by 2026
- Driven by LLMs, RAG, and model distillation
- ([AI Synthetic Dataset 2026](https://business20channel.tv/future-ai-synthetic-dataset-generation-llms-rag-model-distillation-2026-16-december-2025))

**Key Techniques (2025):**
- **Prompt-Based Generation**: LLMs generate diverse training examples
- **Retrieval-Augmented Pipelines**: RAG for grounded data generation
- **Iterative Self-Refinement**: Models improve their own outputs
- ([Synthetic Data Survey](https://arxiv.org/abs/2503.14023))

**Applications:**
- 53% of papers focus on text classification
- Low-resource language support
- Data augmentation for robustness
- Reduces annotation costs significantly

### Hardware Evolution

**GPU Advancements:**
- NVIDIA Hopper and Blackwell generations
- Trillion-parameter model support
- Reduced training times
- Gigawatt-scale clusters operational in 2026

**Predictions for 2026:**
- LLMs evolve into true coding partners
- 70% of financial institutions run local verticalized LLMs
- 50% of healthcare organizations adopt similar strategies

## Troubleshooting

### HPO Issues

**Problem**: Trials failing frequently
**Solution**:
- Reduce search space
- Increase timeout
- Check GPU memory
- Use smaller models initially

**Problem**: No improvement across trials
**Solution**:
- Widen search space
- Try different optimization method
- Check if baseline is already optimal

### Data Generation Issues

**Problem**: Low quality synthetic data
**Solution**:
- Increase quality threshold
- Add more examples to templates
- Implement human-in-the-loop review

**Problem**: Not enough diversity
**Solution**:
- Increase augmentation factor
- Add more variation templates
- Use different seed values

### CI/CD Issues

**Problem**: GPU workflows not running
**Solution**:
- Verify self-hosted runner is active
- Check runner labels match workflow
- Ensure GPU drivers are installed

**Problem**: Artifacts too large
**Solution**:
- Reduce retention days
- Compress checkpoints
- Only save best models

## Resources

### Documentation
- [MLOps Principles](https://ml-ops.org/content/mlops-principles)
- [AutoML Overview](https://www.automl.org/hpo-overview/)
- [GitHub Actions Docs](https://docs.github.com/en/actions)

### Research Papers
- [Synthetic Data Generation 2025](https://arxiv.org/abs/2503.14023)
- [AutoML & MLOps Integration](https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/cim2.70047)
- [State of LLMs 2025](https://magazine.sebastianraschka.com/p/state-of-llms-2025)

### Tools & Platforms
- [LangSmith](https://smith.langchain.com/) - LLM evaluation and monitoring
- [MLflow](https://mlflow.org/) - Experiment tracking
- [Weights & Biases](https://wandb.ai/) - ML experiment tracking
- [Optuna](https://optuna.org/) - Hyperparameter optimization

## Contributing

We welcome contributions to improve the automation pipeline:

1. **Add new HPO methods**: Implement Bayesian optimization, genetic algorithms
2. **Improve data generation**: Add more augmentation techniques
3. **Enhance monitoring**: Add more metrics, visualizations
4. **Optimize CI/CD**: Reduce pipeline runtime, add caching

## License

MIT (same as nanochat)

---

**Next Steps:**
1. Run your first HPO experiment
2. Set up GitHub Actions for your repo
3. Enable continuous monitoring
4. Iterate and improve!
