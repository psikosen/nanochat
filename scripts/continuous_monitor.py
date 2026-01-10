"""
Continuous Monitoring Script

Designed to run as a cron job for continuous model monitoring
and analysis using Gemini AI agent.

Usage:
    # Run once
    python -m scripts.continuous_monitor

    # Setup cron job (every 6 hours)
    0 */6 * * * cd /path/to/nanochat && python -m scripts.continuous_monitor

    # Setup cron job (daily at 2 AM)
    0 2 * * * cd /path/to/nanochat && python -m scripts.continuous_monitor --daily-report
"""

import argparse
import json
import sys
import time
from pathlib import Path
from datetime import datetime

from nanochat.gemini_monitor import GeminiMonitorAgent
from nanochat.evaluation_framework import create_evaluator, EvaluationStandards
from nanochat.pipeline_automation import ExperimentTracker


def load_latest_metrics(tracking_dir: str = "experiments") -> dict:
    """Load latest training metrics"""
    tracker = ExperimentTracker(tracking_dir=tracking_dir)

    # Find most recent experiment
    experiments = tracker.list_experiments()

    if not experiments:
        return {}

    latest_exp = max(experiments, key=lambda x: x.get('created_at', 0))
    exp_id = latest_exp['experiment_id']

    # Load metrics from latest run
    exp_dir = Path(tracking_dir) / exp_id
    latest_run = None
    latest_time = 0

    for run_dir in exp_dir.iterdir():
        if run_dir.is_dir() and (run_dir / "config.json").exists():
            config_file = run_dir / "config.json"
            with open(config_file) as f:
                config = json.load(f)

            created_at = config.get('created_at', 0)
            if created_at > latest_time:
                latest_time = created_at
                latest_run = config

    return latest_run or {}


def run_monitoring_check(args):
    """Run monitoring check"""
    print(f"\n{'='*80}")
    print(f"CONTINUOUS MONITORING - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}\n")

    # Create monitoring agent
    agent = GeminiMonitorAgent()

    # Load latest metrics
    print("Loading latest metrics...")
    latest_metrics = load_latest_metrics(args.tracking_dir)

    if not latest_metrics:
        print("No metrics found. Exiting.")
        return

    print(f"Latest experiment: {latest_metrics.get('experiment_id', 'unknown')}")
    print(f"Status: {latest_metrics.get('status', 'unknown')}")

    # Analyze metrics
    print("\nAnalyzing training metrics...")
    analysis = agent.analyze_training_metrics(
        metrics=latest_metrics.get('metrics', {}),
        experiment_config=latest_metrics,
        historical_metrics=None,  # Would load from metrics.jsonl
    )

    print("\n" + "="*80)
    print("ANALYSIS RESULTS")
    print("="*80)
    print(analysis['analysis'])
    print()

    # Detect anomalies
    if args.check_anomalies:
        print("\nChecking for anomalies...")

        # Load baseline (would be from previous successful run)
        baseline = {
            "loss": 2.5,
            "perplexity": 12.0,
            "accuracy": 0.85,
        }

        current = latest_metrics.get('metrics', {})

        anomaly_result = agent.detect_anomalies(
            current_metrics=current,
            baseline_metrics=baseline,
            threshold=args.anomaly_threshold,
        )

        if anomaly_result['has_anomalies']:
            print("\n⚠️  ANOMALIES DETECTED!")
            print(anomaly_result['analysis'])

            # Save alert
            alert_file = Path("monitoring_alerts.json")
            alerts = []

            if alert_file.exists():
                with open(alert_file) as f:
                    alerts = json.load(f)

            alerts.append({
                "timestamp": time.time(),
                "type": "anomaly",
                "details": anomaly_result,
            })

            with open(alert_file, 'w') as f:
                json.dump(alerts, f, indent=2)

            print(f"\nAlert saved to: {alert_file}")
        else:
            print("\n✓ No anomalies detected. Training is healthy.")

    # Save monitoring report
    report_dir = Path("monitoring_reports")
    report_dir.mkdir(exist_ok=True)

    report_file = report_dir / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

    with open(report_file, 'w') as f:
        json.dump({
            "timestamp": time.time(),
            "datetime": datetime.now().isoformat(),
            "metrics": latest_metrics.get('metrics', {}),
            "analysis": analysis,
        }, f, indent=2)

    print(f"\nReport saved to: {report_file}")


def run_daily_report(args):
    """Generate comprehensive daily report"""
    print(f"\n{'='*80}")
    print(f"DAILY MONITORING REPORT - {datetime.now().strftime('%Y-%m-%d')}")
    print(f"{'='*80}\n")

    # Create monitoring agent
    agent = GeminiMonitorAgent()
    tracker = ExperimentTracker(tracking_dir=args.tracking_dir)

    # Load all experiments from last 24 hours
    experiments = tracker.list_experiments()

    recent_experiments = [
        exp for exp in experiments
        if time.time() - exp.get('created_at', 0) < 86400  # 24 hours
    ]

    print(f"Experiments in last 24 hours: {len(recent_experiments)}")

    if recent_experiments:
        # Generate progress report for each
        for exp in recent_experiments:
            exp_id = exp['experiment_id']

            print(f"\n--- Experiment: {exp_id} ---")

            # Load metrics history
            exp_dir = Path(args.tracking_dir) / exp_id
            metrics_history = []

            for run_dir in exp_dir.iterdir():
                if run_dir.is_dir():
                    metrics_file = run_dir / "metrics.jsonl"
                    if metrics_file.exists():
                        with open(metrics_file) as f:
                            for line in f:
                                metrics_history.append(json.loads(line))

            # Generate report
            if metrics_history:
                report = agent.generate_progress_report(
                    experiment_id=exp_id,
                    metrics_history=metrics_history,
                    config=exp,
                )

                print(report)

    # Evaluate against standards
    print(f"\n{'='*80}")
    print("QUALITY ASSESSMENT")
    print(f"{'='*80}\n")

    evaluator = create_evaluator()
    standards = EvaluationStandards()

    print("Quality Standards:")
    print(f"  - Function calling accuracy: ≥{standards.function_call_accuracy:.0%}")
    print(f"  - Bash correctness: ≥{standards.bash_correctness:.0%}")
    print(f"  - Sed correctness: ≥{standards.sed_correctness:.0%}")
    print(f"  - Awk correctness: ≥{standards.awk_correctness:.0%}")
    print(f"  - Max perplexity: ≤{standards.min_perplexity}")
    print()

    # Get recommendations
    if recent_experiments:
        latest = recent_experiments[-1]

        recommendations = agent.recommend_next_steps(
            current_state=latest,
            goals=[
                "Achieve function calling accuracy ≥85%",
                "Master bash, sed, and awk commands",
                "Maintain low perplexity (<15)",
                "Ready for production deployment",
            ]
        )

        print("\nRECOMMENDATIONS:")
        print(recommendations['recommendations'])

    # Save daily report
    daily_report_file = Path("monitoring_reports") / f"daily_{datetime.now().strftime('%Y%m%d')}.md"
    daily_report_file.parent.mkdir(exist_ok=True)

    # Generate markdown report
    with open(daily_report_file, 'w') as f:
        f.write(f"# Daily Monitoring Report - {datetime.now().strftime('%Y-%m-%d')}\n\n")
        f.write(f"**Generated**: {datetime.now().isoformat()}\n\n")
        f.write(f"## Summary\n\n")
        f.write(f"- Experiments tracked: {len(recent_experiments)}\n")
        f.write(f"- Quality standards defined: Yes\n")
        f.write(f"- Monitoring status: Active\n\n")

        if recent_experiments:
            f.write(f"## Latest Experiment\n\n")
            latest = recent_experiments[-1]
            f.write(f"- ID: {latest.get('experiment_id')}\n")
            f.write(f"- Status: {latest.get('status', 'unknown')}\n\n")

        f.write(f"## Quality Standards\n\n")
        f.write(f"| Metric | Standard |\n")
        f.write(f"|--------|----------|\n")
        f.write(f"| Function calling | ≥{standards.function_call_accuracy:.0%} |\n")
        f.write(f"| Bash correctness | ≥{standards.bash_correctness:.0%} |\n")
        f.write(f"| Sed correctness | ≥{standards.sed_correctness:.0%} |\n")
        f.write(f"| Awk correctness | ≥{standards.awk_correctness:.0%} |\n")

    print(f"\nDaily report saved to: {daily_report_file}")


def main():
    parser = argparse.ArgumentParser(description="Continuous Monitoring with Gemini AI")

    parser.add_argument("--tracking_dir", type=str, default="experiments",
                       help="Experiment tracking directory")
    parser.add_argument("--check_anomalies", action="store_true",
                       help="Check for anomalies")
    parser.add_argument("--anomaly_threshold", type=float, default=0.1,
                       help="Anomaly detection threshold (10% default)")
    parser.add_argument("--daily-report", action="store_true",
                       help="Generate daily report")

    args = parser.parse_args()

    try:
        if args.daily_report:
            run_daily_report(args)
        else:
            run_monitoring_check(args)

        print(f"\n{'='*80}")
        print("Monitoring complete!")
        print(f"{'='*80}\n")

    except Exception as e:
        print(f"\nError during monitoring: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
