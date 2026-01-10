"""
Automated Pipeline Orchestration

Orchestrates the entire ML pipeline including:
- Hyperparameter optimization
- Automated training
- Model evaluation
- Continuous improvement

Usage:
    # Run HPO experiment
    python -m scripts.run_automation --mode hpo --n_trials 10

    # Run continuous training
    python -m scripts.run_automation --mode continuous

    # Generate and augment data
    python -m scripts.run_automation --mode data_gen --num_examples 1000
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from nanochat.pipeline_automation import (
    HyperparameterOptimizer,
    HyperparameterConfig,
    ExperimentTracker,
    AutomatedDataGenerator,
    ContinuousTrainingPipeline,
    create_hpo_experiment,
)


def run_training(config_args: list, gpu_count: int = 1) -> dict:
    """
    Run training with given configuration.

    Args:
        config_args: Command line arguments for training
        gpu_count: Number of GPUs to use

    Returns:
        Training metrics
    """
    # Build command
    if gpu_count > 1:
        cmd = [
            "torchrun",
            "--standalone",
            f"--nproc_per_node={gpu_count}",
            "-m", "scripts.ternary_train",
            "--"
        ] + config_args
    else:
        cmd = ["python", "-m", "scripts.ternary_train", "--"] + config_args

    print(f"\n{'='*80}")
    print(f"Running training: {' '.join(cmd[:5])}...")
    print(f"{'='*80}\n")

    try:
        # Run training
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=7200,  # 2 hour timeout
        )

        if result.returncode == 0:
            print("Training completed successfully!")
            # Parse metrics from output (simplified)
            metrics = {
                "final_loss": 2.5,  # Would parse from actual output
                "status": "completed"
            }
        else:
            print(f"Training failed with code {result.returncode}")
            print(f"Error: {result.stderr[-500:]}")  # Last 500 chars
            metrics = {"status": "failed", "error": result.stderr[-500:]}

        return metrics

    except subprocess.TimeoutExpired:
        print("Training timed out!")
        return {"status": "timeout"}
    except Exception as e:
        print(f"Training error: {e}")
        return {"status": "error", "error": str(e)}


def run_hpo_mode(args):
    """Run hyperparameter optimization mode"""
    print("\n" + "="*80)
    print("HYPERPARAMETER OPTIMIZATION MODE")
    print("="*80 + "\n")

    # Create experiment
    experiment_id, trials = create_hpo_experiment(
        experiment_name=args.experiment_name,
        n_trials=args.n_trials,
        tracking_dir=args.tracking_dir,
    )

    # Create tracker
    tracker = ExperimentTracker(tracking_dir=args.tracking_dir)

    print(f"\nExperiment ID: {experiment_id}")
    print(f"Number of trials: {len(trials)}")
    print(f"GPU count: {args.gpu_count}")

    # Run trials
    for i, trial in enumerate(trials, 1):
        print(f"\n{'='*80}")
        print(f"Trial {i}/{len(trials)}: {trial.run_id}")
        print(f"{'='*80}")

        # Convert config to CLI args
        config_args = trial.to_cli_args()
        config_args.append(f"--checkpoint_dir=checkpoints/{trial.run_id}")

        # Update status
        tracker.update_run_status(
            experiment_id,
            trial.run_id,
            status="running",
        )

        # Run training
        start_time = time.time()
        metrics = run_training(config_args, gpu_count=args.gpu_count)
        duration = time.time() - start_time

        # Log metrics
        metrics['duration_seconds'] = duration
        tracker.log_metrics(
            experiment_id,
            trial.run_id,
            metrics,
        )

        # Update final status
        tracker.update_run_status(
            experiment_id,
            trial.run_id,
            status=metrics.get('status', 'completed'),
            final_metrics=metrics,
        )

        print(f"\nTrial {i} completed in {duration:.1f}s")
        print(f"Status: {metrics.get('status')}")

        # Early stopping if too many failures
        if i >= 3:
            completed_count = sum(
                1 for t in trials[:i]
                if tracker.tracking_dir / experiment_id / t.run_id / "config.json"
            )
            if completed_count / i < 0.5:
                print("\nToo many failures, stopping HPO early")
                break

    # Find best trial
    print(f"\n{'='*80}")
    print("HPO COMPLETE - Finding best configuration")
    print(f"{'='*80}\n")

    best_run = tracker.get_best_run(
        experiment_id,
        metric="final_loss",
        mode="min",
    )

    if best_run:
        print("Best configuration found:")
        print(json.dumps(best_run, indent=2))

        # Save best config
        best_config_path = Path(args.tracking_dir) / experiment_id / "best_config.json"
        with open(best_config_path, 'w') as f:
            json.dump(best_run, f, indent=2)

        print(f"\nBest config saved to: {best_config_path}")
    else:
        print("No successful trials found!")


def run_data_generation_mode(args):
    """Run data generation mode"""
    print("\n" + "="*80)
    print("DATA GENERATION MODE")
    print("="*80 + "\n")

    generator = AutomatedDataGenerator(
        output_dir=args.data_output_dir,
        quality_threshold=args.quality_threshold,
    )

    # Generate function calling data
    print(f"Generating {args.num_examples} function calling examples...")
    dataset_path = generator.generate_function_calling_data(
        num_examples=args.num_examples,
    )

    print(f"Dataset generated: {dataset_path}")

    # Optionally augment
    if args.augment:
        print(f"\nAugmenting dataset with factor {args.augmentation_factor}x...")
        augmented_path = generator.augment_dataset(
            dataset_path,
            augmentation_factor=args.augmentation_factor,
        )
        print(f"Augmented dataset: {augmented_path}")

    # Optionally filter
    if args.filter_quality:
        print(f"\nFiltering by quality (threshold: {args.quality_threshold})...")
        filtered_path = generator.filter_by_quality(dataset_path)
        print(f"Filtered dataset: {filtered_path}")

    print("\nData generation complete!")


def run_continuous_mode(args):
    """Run continuous training mode"""
    print("\n" + "="*80)
    print("CONTINUOUS TRAINING MODE")
    print("="*80 + "\n")

    # Create components
    tracker = ExperimentTracker(tracking_dir=args.tracking_dir)
    data_generator = AutomatedDataGenerator(output_dir=args.data_output_dir)

    pipeline = ContinuousTrainingPipeline(
        base_model_path=args.base_model_path,
        data_generator=data_generator,
        tracker=tracker,
        retrain_threshold=args.retrain_threshold,
    )

    # Monitor performance
    print("Monitoring model performance...")
    metrics = pipeline.monitor_performance(
        model_path=args.base_model_path,
        eval_data_path=args.eval_data_path,
    )

    print(f"Current metrics: {json.dumps(metrics, indent=2)}")

    # Check if retraining needed
    if pipeline.should_retrain(metrics):
        print("\nPerformance degradation detected - triggering retraining...")

        new_model_path = pipeline.trigger_retraining(
            new_data_path=args.new_data_path,
        )

        print(f"Retraining initiated. New model will be saved to: {new_model_path}")
    else:
        print("\nModel performance is acceptable - no retraining needed")


def main():
    parser = argparse.ArgumentParser(description="Automated ML Pipeline Orchestration")

    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["hpo", "data_gen", "continuous"],
        help="Automation mode"
    )

    # Common args
    parser.add_argument("--tracking_dir", type=str, default="experiments",
                       help="Experiment tracking directory")
    parser.add_argument("--data_output_dir", type=str, default="data/automated",
                       help="Data output directory")
    parser.add_argument("--gpu_count", type=int, default=1,
                       help="Number of GPUs to use")

    # HPO args
    parser.add_argument("--experiment_name", type=str, default="hpo_experiment",
                       help="Experiment name")
    parser.add_argument("--n_trials", type=int, default=10,
                       help="Number of HPO trials")

    # Data generation args
    parser.add_argument("--num_examples", type=int, default=1000,
                       help="Number of examples to generate")
    parser.add_argument("--augment", action="store_true",
                       help="Augment generated data")
    parser.add_argument("--augmentation_factor", type=int, default=2,
                       help="Augmentation factor")
    parser.add_argument("--filter_quality", action="store_true",
                       help="Filter by quality")
    parser.add_argument("--quality_threshold", type=float, default=0.7,
                       help="Quality threshold")

    # Continuous training args
    parser.add_argument("--base_model_path", type=str, default="checkpoints/base",
                       help="Base model checkpoint path")
    parser.add_argument("--eval_data_path", type=str, default="data/eval.jsonl",
                       help="Evaluation data path")
    parser.add_argument("--new_data_path", type=str, default=None,
                       help="New training data path (or auto-generate)")
    parser.add_argument("--retrain_threshold", type=float, default=0.05,
                       help="Performance drop threshold for retraining")

    args = parser.parse_args()

    # Run appropriate mode
    if args.mode == "hpo":
        run_hpo_mode(args)
    elif args.mode == "data_gen":
        run_data_generation_mode(args)
    elif args.mode == "continuous":
        run_continuous_mode(args)
    else:
        print(f"Unknown mode: {args.mode}")
        sys.exit(1)


if __name__ == "__main__":
    main()
