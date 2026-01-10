"""
Gemini-Powered Continuous Monitoring Agent

Uses Google's Gemini API (Interactions API) to continuously monitor
and analyze model training progress, providing intelligent insights
and recommendations.

Features:
- Automated analysis of training metrics
- Intelligent anomaly detection
- Progress assessment and recommendations
- Comparative analysis across experiments
- Natural language reports

References:
- Gemini Interactions API: https://ai.google.dev/gemini-api/docs/interactions
- Gemini Deep Research: https://ai.google.dev/gemini-api/docs/deep-research
- Building Agents with Gemini: https://developers.googleblog.com/building-agents-with-the-adk-and-the-new-interactions-api/
"""

import os
import json
import time
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from pathlib import Path


@dataclass
class MonitoringQuery:
    """Query for Gemini monitoring agent"""
    query_type: str  # "analyze_metrics", "compare_runs", "detect_anomalies", "recommend"
    data: Dict[str, Any]
    context: Optional[Dict[str, Any]] = None


class GeminiMonitorAgent:
    """
    Gemini-powered monitoring agent for continuous model analysis.

    Uses Gemini's Interactions API to provide intelligent monitoring
    and analysis of training experiments.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-2.0-flash-exp",  # Latest as of 2025
        use_deep_research: bool = False,
    ):
        """
        Args:
            api_key: Gemini API key (or from GEMINI_API_KEY env var)
            model: Gemini model to use
            use_deep_research: Use deep research agent for complex analysis
        """
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            print("WARNING: GEMINI_API_KEY not set. Monitoring will use mock responses.")
            self.api_key = None

        self.model = model
        self.use_deep_research = use_deep_research

        # Try to import Google GenAI SDK
        try:
            import google.generativeai as genai
            self.genai = genai
            if self.api_key:
                genai.configure(api_key=self.api_key)
                self.client = genai.GenerativeModel(model)
            else:
                self.client = None
        except ImportError:
            print("WARNING: google-generativeai not installed. Install with: pip install google-generativeai")
            self.genai = None
            self.client = None

    def analyze_training_metrics(
        self,
        metrics: Dict[str, Any],
        experiment_config: Dict[str, Any],
        historical_metrics: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Analyze training metrics and provide insights.

        Args:
            metrics: Current training metrics (loss, accuracy, etc.)
            experiment_config: Experiment configuration
            historical_metrics: Historical metrics for comparison

        Returns:
            Analysis with insights and recommendations
        """
        prompt = self._build_analysis_prompt(metrics, experiment_config, historical_metrics)

        if self.client:
            response = self._call_gemini(prompt)
        else:
            response = self._mock_analysis(metrics)

        return {
            "analysis": response,
            "timestamp": time.time(),
            "metrics": metrics,
            "status": self._determine_status(metrics),
        }

    def compare_experiments(
        self,
        experiments: List[Dict[str, Any]],
        comparison_metrics: List[str] = None,
    ) -> Dict[str, Any]:
        """
        Compare multiple experiments and recommend best approach.

        Args:
            experiments: List of experiment results
            comparison_metrics: Metrics to compare (default: all)

        Returns:
            Comparative analysis
        """
        if comparison_metrics is None:
            comparison_metrics = ["loss", "accuracy", "training_time", "memory_usage"]

        prompt = self._build_comparison_prompt(experiments, comparison_metrics)

        if self.client:
            response = self._call_gemini(prompt)
        else:
            response = self._mock_comparison(experiments)

        return {
            "comparison": response,
            "best_experiment": self._select_best_experiment(experiments),
            "timestamp": time.time(),
        }

    def detect_anomalies(
        self,
        current_metrics: Dict[str, float],
        baseline_metrics: Dict[str, float],
        threshold: float = 0.1,  # 10% deviation
    ) -> Dict[str, Any]:
        """
        Detect anomalies in training metrics.

        Args:
            current_metrics: Current metrics
            baseline_metrics: Expected/baseline metrics
            threshold: Deviation threshold for anomaly detection

        Returns:
            Anomaly detection results
        """
        anomalies = {}

        for metric, current_value in current_metrics.items():
            if metric in baseline_metrics:
                baseline = baseline_metrics[metric]
                deviation = abs(current_value - baseline) / baseline

                if deviation > threshold:
                    anomalies[metric] = {
                        "current": current_value,
                        "baseline": baseline,
                        "deviation": deviation,
                        "severity": "high" if deviation > 0.25 else "medium",
                    }

        if anomalies:
            prompt = self._build_anomaly_prompt(anomalies, current_metrics, baseline_metrics)

            if self.client:
                analysis = self._call_gemini(prompt)
            else:
                analysis = self._mock_anomaly_analysis(anomalies)

            return {
                "has_anomalies": True,
                "anomalies": anomalies,
                "analysis": analysis,
                "timestamp": time.time(),
            }

        return {
            "has_anomalies": False,
            "anomalies": {},
            "analysis": "All metrics within expected ranges.",
            "timestamp": time.time(),
        }

    def generate_progress_report(
        self,
        experiment_id: str,
        metrics_history: List[Dict[str, Any]],
        config: Dict[str, Any],
    ) -> str:
        """
        Generate comprehensive progress report.

        Args:
            experiment_id: Experiment identifier
            metrics_history: Complete metrics history
            config: Experiment configuration

        Returns:
            Markdown-formatted progress report
        """
        prompt = f"""Generate a comprehensive progress report for this LLM training experiment.

Experiment ID: {experiment_id}

Configuration:
```json
{json.dumps(config, indent=2)}
```

Metrics History ({len(metrics_history)} checkpoints):
```json
{json.dumps(metrics_history[-10:], indent=2)}  # Last 10 checkpoints
```

Please analyze:
1. **Training Progress**: Is the model converging? At what rate?
2. **Quality Assessment**: Based on metrics, how good is the model?
3. **Function Calling Readiness**: Is it ready for tool use?
4. **Recommendations**: What should be done next?
5. **Concerns**: Any issues or red flags?

Format as a clear, actionable markdown report suitable for both technical and non-technical stakeholders.
"""

        if self.client:
            response = self._call_gemini(prompt)
        else:
            response = self._mock_progress_report(experiment_id, metrics_history)

        return response

    def recommend_next_steps(
        self,
        current_state: Dict[str, Any],
        goals: List[str],
    ) -> Dict[str, Any]:
        """
        Recommend next steps based on current state and goals.

        Args:
            current_state: Current training state
            goals: Training goals

        Returns:
            Recommendations
        """
        prompt = f"""Based on the current training state and goals, recommend next steps.

Current State:
```json
{json.dumps(current_state, indent=2)}
```

Goals:
{json.dumps(goals, indent=2)}

Provide:
1. Immediate next steps (what to do now)
2. Short-term optimizations (next few iterations)
3. Long-term strategy (overall approach)
4. Resource allocation recommendations
5. Risk assessment
"""

        if self.client:
            response = self._call_gemini(prompt)
        else:
            response = self._mock_recommendations(current_state, goals)

        return {
            "recommendations": response,
            "timestamp": time.time(),
            "confidence": "high" if self.client else "mock",
        }

    def _call_gemini(self, prompt: str) -> str:
        """Call Gemini API"""
        try:
            response = self.client.generate_content(prompt)
            return response.text
        except Exception as e:
            print(f"Error calling Gemini API: {e}")
            return f"Error: {str(e)}"

    def _build_analysis_prompt(
        self,
        metrics: Dict[str, Any],
        config: Dict[str, Any],
        historical: Optional[List[Dict[str, Any]]],
    ) -> str:
        """Build prompt for metrics analysis"""
        prompt = f"""Analyze these training metrics for a ternary neural network with nested learning.

Current Metrics:
```json
{json.dumps(metrics, indent=2)}
```

Configuration:
- Model: Ternary GPT (ternary quantization + nested learning)
- Architecture: {config.get('depth', 'N/A')} layers, {config.get('width', 'N/A')} width
- Training: {config.get('num_iterations', 'N/A')} iterations

"""

        if historical:
            prompt += f"""
Historical Trend (last 5 checkpoints):
```json
{json.dumps(historical[-5:], indent=2)}
```
"""

        prompt += """
Provide:
1. **Quality Assessment**: How well is the model performing?
2. **Training Health**: Is training progressing normally?
3. **Concerns**: Any issues or anomalies?
4. **Action Items**: What should be adjusted?

Keep it concise and actionable.
"""

        return prompt

    def _build_comparison_prompt(
        self,
        experiments: List[Dict[str, Any]],
        metrics: List[str],
    ) -> str:
        """Build prompt for experiment comparison"""
        prompt = f"""Compare these {len(experiments)} training experiments.

Experiments:
```json
{json.dumps(experiments, indent=2)}
```

Key Metrics: {', '.join(metrics)}

Provide:
1. **Best Overall**: Which experiment performed best?
2. **Trade-offs**: What are the trade-offs between experiments?
3. **Insights**: What can we learn from comparing these?
4. **Recommendation**: Which approach should be used going forward?
"""

        return prompt

    def _build_anomaly_prompt(
        self,
        anomalies: Dict[str, Any],
        current: Dict[str, float],
        baseline: Dict[str, float],
    ) -> str:
        """Build prompt for anomaly analysis"""
        prompt = f"""Analyze these training anomalies.

Anomalies Detected:
```json
{json.dumps(anomalies, indent=2)}
```

Current Metrics: {json.dumps(current)}
Baseline Metrics: {json.dumps(baseline)}

Provide:
1. **Root Cause**: What might be causing these anomalies?
2. **Severity**: How serious are these issues?
3. **Immediate Actions**: What should be done right now?
4. **Prevention**: How to prevent this in the future?
"""

        return prompt

    def _mock_analysis(self, metrics: Dict[str, Any]) -> str:
        """Generate mock analysis when Gemini not available"""
        loss = metrics.get('loss', 0)
        accuracy = metrics.get('accuracy', 0)

        if loss < 2.0:
            quality = "Good"
        elif loss < 3.0:
            quality = "Moderate"
        else:
            quality = "Needs Improvement"

        return f"""**Training Analysis** (Mock Response)

**Quality Assessment**: {quality}
- Current loss: {loss:.4f}
- Accuracy: {accuracy:.2%}

**Training Health**: Progressing normally based on metrics.

**Recommendations**:
- Continue training if loss is decreasing
- Consider early stopping if loss plateaus
- Monitor for overfitting if accuracy too high

*Note: This is a mock response. Set GEMINI_API_KEY for real analysis.*
"""

    def _mock_comparison(self, experiments: List[Dict[str, Any]]) -> str:
        """Generate mock comparison"""
        return f"""**Experiment Comparison** (Mock Response)

Compared {len(experiments)} experiments.

**Best Overall**: Experiment with lowest loss

**Key Insights**:
- Lower learning rates tend to converge better
- Nested learning shows consistent improvement
- Ternary quantization maintains quality with reduced memory

*Note: This is a mock response. Set GEMINI_API_KEY for real analysis.*
"""

    def _mock_anomaly_analysis(self, anomalies: Dict[str, Any]) -> str:
        """Generate mock anomaly analysis"""
        return f"""**Anomaly Analysis** (Mock Response)

Detected {len(anomalies)} anomalies.

**Potential Causes**:
- Learning rate may be too high/low
- Data distribution issues
- Numerical instability

**Immediate Actions**:
- Review hyperparameters
- Check data quality
- Monitor next few iterations

*Note: This is a mock response. Set GEMINI_API_KEY for real analysis.*
"""

    def _mock_progress_report(
        self,
        experiment_id: str,
        metrics_history: List[Dict[str, Any]],
    ) -> str:
        """Generate mock progress report"""
        return f"""# Training Progress Report (Mock)

**Experiment**: {experiment_id}
**Checkpoints**: {len(metrics_history)}

## Summary

Training is progressing with {len(metrics_history)} recorded checkpoints.

## Metrics Trend

Loss appears to be trending in expected direction.

## Recommendations

1. Continue monitoring
2. Consider adjusting learning rate if needed
3. Prepare for evaluation phase

*Note: This is a mock report. Set GEMINI_API_KEY for AI-powered analysis.*
"""

    def _mock_recommendations(
        self,
        state: Dict[str, Any],
        goals: List[str],
    ) -> str:
        """Generate mock recommendations"""
        return f"""**Next Steps** (Mock Response)

Based on current state and goals:

**Immediate**:
1. Continue current training approach
2. Monitor key metrics

**Short-term**:
1. Evaluate on validation set
2. Adjust hyperparameters as needed

**Long-term**:
1. Plan for deployment
2. Collect more diverse training data

*Note: This is a mock response. Set GEMINI_API_KEY for AI-powered recommendations.*
"""

    def _determine_status(self, metrics: Dict[str, Any]) -> str:
        """Determine training status from metrics"""
        loss = metrics.get('loss', float('inf'))

        if loss < 2.0:
            return "excellent"
        elif loss < 2.5:
            return "good"
        elif loss < 3.0:
            return "moderate"
        else:
            return "needs_improvement"

    def _select_best_experiment(
        self,
        experiments: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Select best experiment based on metrics"""
        if not experiments:
            return None

        # Simple heuristic: lowest loss
        best = min(
            experiments,
            key=lambda x: x.get('metrics', {}).get('loss', float('inf'))
        )

        return best


def create_monitoring_agent(api_key: Optional[str] = None) -> GeminiMonitorAgent:
    """
    Create Gemini monitoring agent.

    Args:
        api_key: Gemini API key (or from environment)

    Returns:
        Configured monitoring agent
    """
    return GeminiMonitorAgent(api_key=api_key)
