"""
Tests for Automated ML Pipeline

Tests all automation components:
- Hyperparameter optimization
- Experiment tracking
- Data generation
- Continuous training
"""

import json
import tempfile
from pathlib import Path

from nanochat.pipeline_automation import (
    HyperparameterConfig,
    HyperparameterOptimizer,
    ExperimentConfig,
    ExperimentTracker,
    AutomatedDataGenerator,
    ContinuousTrainingPipeline,
    create_hpo_experiment,
)


def test_hyperparameter_config():
    """Test hyperparameter configuration"""
    config = HyperparameterConfig()

    assert config.depth == (8, 16, 1)
    assert config.width == (512, 1024, 128)
    assert isinstance(config.nested_levels, list)
    assert len(config.device_batch_size) > 0


def test_hyperparameter_optimizer():
    """Test hyperparameter optimizer"""
    config = HyperparameterConfig()
    optimizer = HyperparameterOptimizer(
        config=config,
        method="random",
        n_trials=5,
        seed=42,
    )

    # Sample hyperparameters
    params = optimizer.sample_hyperparameters()

    assert 'depth' in params
    assert 'width' in params
    assert 'lr' in params
    assert params['depth'] >= config.depth[0]
    assert params['depth'] <= config.depth[1]

    # Generate trials
    trials = optimizer.generate_trials("test_experiment")

    assert len(trials) == 5
    for trial in trials:
        assert isinstance(trial, ExperimentConfig)
        assert trial.experiment_id == "test_experiment"


def test_experiment_config():
    """Test experiment configuration"""
    config = ExperimentConfig(
        experiment_id="test_exp",
        run_id="test_run",
        depth=12,
        width=768,
        n_head=6,
        n_kv_head=6,
        ternary_enabled=True,
        ternary_threshold=0.05,
        ternary_scaling=True,
        nested_levels=3,
        context_compression_ratio=0.5,
        stochastic_depth=0.1,
        weight_noise_std=0.001,
        activation_noise_std=0.005,
        gradient_noise_std=0.001,
        lr=0.003,
        weight_decay=0.01,
        device_batch_size=32,
        total_batch_size=512,
        num_iterations=1000,
    )

    # Test to_dict
    config_dict = config.to_dict()
    assert config_dict['depth'] == 12
    assert config_dict['lr'] == 0.003

    # Test to_cli_args
    cli_args = config.to_cli_args()
    assert '--depth=12' in cli_args
    assert '--lr=0.003' in cli_args
    assert '--nested_levels=3' in cli_args


def test_experiment_tracker():
    """Test experiment tracking"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = ExperimentTracker(tracking_dir=tmpdir)

        # Create experiment
        exp_id = tracker.create_experiment(
            name="test_experiment",
            description="Test description"
        )

        assert exp_id is not None
        assert (Path(tmpdir) / exp_id).exists()

        # Create config
        config = ExperimentConfig(
            experiment_id=exp_id,
            run_id="run_1",
            depth=12,
            width=768,
            n_head=6,
            n_kv_head=6,
            ternary_enabled=True,
            ternary_threshold=0.05,
            ternary_scaling=True,
            nested_levels=3,
            context_compression_ratio=0.5,
            stochastic_depth=0.1,
            weight_noise_std=0.001,
            activation_noise_std=0.005,
            gradient_noise_std=0.001,
            lr=0.003,
            weight_decay=0.01,
            device_batch_size=32,
            total_batch_size=512,
            num_iterations=1000,
        )

        # Log run
        tracker.log_run(config)
        assert (Path(tmpdir) / exp_id / "run_1" / "config.json").exists()

        # Log metrics
        tracker.log_metrics(
            exp_id,
            "run_1",
            {"loss": 2.5, "accuracy": 0.85},
            step=100
        )
        assert (Path(tmpdir) / exp_id / "run_1" / "metrics.jsonl").exists()

        # Update status
        tracker.update_run_status(
            exp_id,
            "run_1",
            status="completed",
            final_metrics={"final_loss": 2.3}
        )

        # Check status
        with open(Path(tmpdir) / exp_id / "run_1" / "config.json") as f:
            saved_config = json.load(f)

        assert saved_config['status'] == "completed"
        assert saved_config['metrics']['final_loss'] == 2.3


def test_best_run_selection():
    """Test finding best run"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = ExperimentTracker(tracking_dir=tmpdir)

        exp_id = tracker.create_experiment("test_exp")

        # Create multiple runs
        for i in range(3):
            config = ExperimentConfig(
                experiment_id=exp_id,
                run_id=f"run_{i}",
                depth=12,
                width=768,
                n_head=6,
                n_kv_head=6,
                ternary_enabled=True,
                ternary_threshold=0.05,
                ternary_scaling=True,
                nested_levels=3,
                context_compression_ratio=0.5,
                stochastic_depth=0.1,
                weight_noise_std=0.001,
                activation_noise_std=0.005,
                gradient_noise_std=0.001,
                lr=0.003,
                weight_decay=0.01,
                device_batch_size=32,
                total_batch_size=512,
                num_iterations=1000,
            )

            tracker.log_run(config)
            tracker.update_run_status(
                exp_id,
                f"run_{i}",
                status="completed",
                final_metrics={"loss": 2.5 - i * 0.1}  # Decreasing loss
            )

        # Get best run (minimum loss)
        best = tracker.get_best_run(exp_id, metric="loss", mode="min")

        assert best is not None
        assert best['metrics']['loss'] == 2.3  # run_2 has lowest loss


def test_automated_data_generator():
    """Test automated data generation"""
    with tempfile.TemporaryDirectory() as tmpdir:
        generator = AutomatedDataGenerator(
            output_dir=tmpdir,
            quality_threshold=0.7,
        )

        # Generate function calling data
        dataset_path = generator.generate_function_calling_data(
            num_examples=10,
        )

        assert Path(dataset_path).exists()
        print(f"Generated dataset: {dataset_path}")


def test_continuous_training_pipeline():
    """Test continuous training pipeline"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = ExperimentTracker(tracking_dir=tmpdir)
        generator = AutomatedDataGenerator(output_dir=tmpdir)

        pipeline = ContinuousTrainingPipeline(
            base_model_path="checkpoints/base",
            data_generator=generator,
            tracker=tracker,
            retrain_threshold=0.05,
        )

        # Test performance monitoring (mock)
        metrics = pipeline.monitor_performance(
            model_path="checkpoints/base",
            eval_data_path="data/eval.jsonl",
        )

        assert 'loss' in metrics
        assert 'perplexity' in metrics

        # Set baseline
        pipeline.baseline_metrics = {"loss": 2.0, "perplexity": 10.0}

        # Test should_retrain with good performance
        good_metrics = {"loss": 2.0, "perplexity": 10.0}
        assert not pipeline.should_retrain(good_metrics)

        # Test should_retrain with degraded performance
        bad_metrics = {"loss": 2.2, "perplexity": 11.0}  # 10% worse
        assert pipeline.should_retrain(bad_metrics)


def test_create_hpo_experiment():
    """Test HPO experiment creation"""
    with tempfile.TemporaryDirectory() as tmpdir:
        exp_id, trials = create_hpo_experiment(
            experiment_name="test_hpo",
            n_trials=5,
            tracking_dir=tmpdir,
        )

        assert exp_id is not None
        assert len(trials) == 5

        # Check experiment directory exists
        exp_dir = Path(tmpdir) / exp_id
        assert exp_dir.exists()
        assert (exp_dir / "metadata.json").exists()

        # Check trials are logged
        for trial in trials:
            trial_dir = exp_dir / trial.run_id
            assert trial_dir.exists()
            assert (trial_dir / "config.json").exists()


if __name__ == "__main__":
    print("Running automation tests...\n")

    test_hyperparameter_config()
    print("✓ Hyperparameter config tests passed")

    test_hyperparameter_optimizer()
    print("✓ Hyperparameter optimizer tests passed")

    test_experiment_config()
    print("✓ Experiment config tests passed")

    test_experiment_tracker()
    print("✓ Experiment tracker tests passed")

    test_best_run_selection()
    print("✓ Best run selection tests passed")

    test_automated_data_generator()
    print("✓ Automated data generator tests passed")

    test_continuous_training_pipeline()
    print("✓ Continuous training pipeline tests passed")

    test_create_hpo_experiment()
    print("✓ HPO experiment creation tests passed")

    print("\n" + "="*80)
    print("All automation tests passed!")
    print("="*80)
