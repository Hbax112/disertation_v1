#!/usr/bin/env bash
set -euo pipefail

# Always run from project root regardless of where the script is invoked
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# Activate virtual environment if not already active
if [[ -f ".venv/bin/activate" ]]; then
    source ".venv/bin/activate"
fi

LOG_DIR="results/logs"
mkdir -p "$LOG_DIR"
TIMESTAMP="$(date +"%Y-%m-%d_%H-%M-%S")"
LOG_FILE="${LOG_DIR}/exp1_healthy_benchmark_${TIMESTAMP}.log"

CMD=(python -m src.exp1_healthy_benchmark --only all --seed 42)

{
    echo "============================================================"
    echo "Experiment : Exp 1 — Healthy Benchmarks (BCI IV-2a & PhysioNet)"
    echo "Timestamp  : $(date -Iseconds 2>/dev/null || date)"
    echo "Directory  : $PROJECT_ROOT"
    echo "Python     : $(python --version)"
    echo "Command    : ${CMD[*]}"
    echo "============================================================"
    echo ""
} | tee "$LOG_FILE"

# Run command, stream output live to terminal AND save full copy to log file
"${CMD[@]}" 2>&1 | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "Finished at: $(date -Iseconds 2>/dev/null || date)" | tee -a "$LOG_FILE"
echo "Log saved to: $LOG_FILE"