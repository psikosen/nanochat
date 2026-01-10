#!/bin/bash

# Setup Continuous Monitoring with Cron Jobs
#
# This script sets up automated monitoring for nanochat training.
# It creates cron jobs that run monitoring checks periodically.

set -e

echo "=================================="
echo "Nanochat Continuous Monitoring Setup"
echo "=================================="
echo ""

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "Project directory: $PROJECT_DIR"
echo ""

# Check if Python environment is activated
if [ -z "$VIRTUAL_ENV" ]; then
    echo "WARNING: No virtual environment detected."
    echo "It's recommended to activate your virtual environment first."
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Create monitoring directories
echo "Creating monitoring directories..."
mkdir -p "$PROJECT_DIR/monitoring_reports"
mkdir -p "$PROJECT_DIR/monitoring_logs"
echo "✓ Directories created"
echo ""

# Create log file for cron output
LOG_FILE="$PROJECT_DIR/monitoring_logs/cron.log"
touch "$LOG_FILE"

# Get Python path
PYTHON_BIN=$(which python)
echo "Python binary: $PYTHON_BIN"
echo ""

# Define cron jobs
echo "Setting up cron jobs..."
echo ""

# Create temporary cron file
TEMP_CRON=$(mktemp)

# Get existing crontab (if any)
crontab -l > "$TEMP_CRON" 2>/dev/null || true

# Remove old nanochat monitoring jobs
sed -i '/nanochat.*continuous_monitor/d' "$TEMP_CRON" 2>/dev/null || true

echo "Available monitoring schedules:"
echo "1. Every 6 hours (recommended for active development)"
echo "2. Every 12 hours (for stable training)"
echo "3. Daily at 2 AM (minimal monitoring)"
echo "4. Custom schedule"
echo ""

read -p "Select schedule (1-4): " SCHEDULE_CHOICE

case $SCHEDULE_CHOICE in
    1)
        CRON_SCHEDULE="0 */6 * * *"
        echo "✓ Selected: Every 6 hours"
        ;;
    2)
        CRON_SCHEDULE="0 */12 * * *"
        echo "✓ Selected: Every 12 hours"
        ;;
    3)
        CRON_SCHEDULE="0 2 * * *"
        echo "✓ Selected: Daily at 2 AM"
        ;;
    4)
        read -p "Enter cron schedule (e.g., '0 */6 * * *'): " CRON_SCHEDULE
        echo "✓ Selected: Custom schedule - $CRON_SCHEDULE"
        ;;
    *)
        echo "Invalid choice. Using default: Every 6 hours"
        CRON_SCHEDULE="0 */6 * * *"
        ;;
esac

# Add monitoring job
echo "# Nanochat Continuous Monitoring (every 6 hours)" >> "$TEMP_CRON"
echo "$CRON_SCHEDULE cd $PROJECT_DIR && $PYTHON_BIN -m scripts.continuous_monitor --check-anomalies >> $LOG_FILE 2>&1" >> "$TEMP_CRON"

# Add daily report job
echo "# Nanochat Daily Report (2 AM)" >> "$TEMP_CRON"
echo "0 2 * * * cd $PROJECT_DIR && $PYTHON_BIN -m scripts.continuous_monitor --daily-report >> $LOG_FILE 2>&1" >> "$TEMP_CRON"

# Install new crontab
crontab "$TEMP_CRON"
rm "$TEMP_CRON"

echo ""
echo "✓ Cron jobs installed successfully!"
echo ""

# Display installed cron jobs
echo "Installed cron jobs:"
echo "-----------------------------------"
crontab -l | grep "nanochat"
echo "-----------------------------------"
echo ""

# Optional: Set up Gemini API key
echo "Gemini API Configuration:"
if [ -z "$GEMINI_API_KEY" ]; then
    echo "⚠️  GEMINI_API_KEY not set"
    echo ""
    echo "For AI-powered analysis, set your Gemini API key:"
    echo "  export GEMINI_API_KEY='your-api-key'"
    echo ""
    echo "Or add to your shell profile (~/.bashrc or ~/.zshrc):"
    echo "  echo 'export GEMINI_API_KEY=\"your-api-key\"' >> ~/.bashrc"
    echo ""
    read -p "Enter Gemini API key now? (y/n) " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        read -p "API Key: " API_KEY
        echo "export GEMINI_API_KEY='$API_KEY'" >> ~/.bashrc
        echo "✓ API key added to ~/.bashrc"
        echo "Run 'source ~/.bashrc' to apply"
    else
        echo "Skipping API key setup. Monitoring will use mock analysis."
    fi
else
    echo "✓ GEMINI_API_KEY is set"
fi

echo ""
echo "=================================="
echo "Setup Complete!"
echo "=================================="
echo ""
echo "Monitoring schedule:"
echo "  - Checks: $CRON_SCHEDULE"
echo "  - Daily report: 2 AM"
echo ""
echo "Logs: $LOG_FILE"
echo "Reports: $PROJECT_DIR/monitoring_reports/"
echo ""
echo "To test immediately:"
echo "  python -m scripts.continuous_monitor --check-anomalies"
echo ""
echo "To view cron logs:"
echo "  tail -f $LOG_FILE"
echo ""
echo "To remove cron jobs:"
echo "  crontab -e  # Then delete the nanochat lines"
echo ""
