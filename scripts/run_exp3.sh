#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

if [[ -f ".venv/bin/activate" ]]; then
    source ".venv/bin/activate"
fi

LOG_DIR="results/logs"
mkdir -p "$LOG_DIR"
TIMESTAMP="$(date +"%Y-%m-%d_%H-%M-%S")"
LOG_FILE="${LOG_DIR}/exp3_transfer_learning_${TIMESTAMP}.log"

CMD=(python -u -m src.exp3_transfer_learning --only all --seed 42)

{
    echo "============================================================"
    echo "Experiment : Exp 3 — Transfer Learning (PhysioNet 109 -> Stroke 50)"
    echo "Timestamp  : $(date -Iseconds 2>/dev/null || date)"
    echo "Directory  : $PROJECT_ROOT"
    echo "Python     : $(python --version)"
    echo "Command    : ${CMD[*]}"
    echo "============================================================"
    echo ""
} | tee "$LOG_FILE"

"${CMD[@]}" 2>&1 | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "Finished at: $(date -Iseconds 2>/dev/null || date)" | tee -a "$LOG_FILE"
echo "Log saved to: $LOG_FILE"#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

if [[ -f ".venv/bin/activate" ]]; then
    source ".venv/bin/activate"
fi

LOG_DIR="results/logs"
mkdir -p "$LOG_DIR"
TIMESTAMP="$(date +"%Y-%m-%d_%H-%M-%S")"
LOG_FILE="${LOG_DIR}/exp3_transfer_learning_${TIMESTAMP}.log"

CMD=(python -u -m src.exp3_transfer_learning --only all --seed 42)

{
    echo "============================================================"
    echo "Experiment : Exp 3 — Transfer Learning (PhysioNet 109 -> Stroke 50)"
    echo "Timestamp  : $(date -Iseconds 2>/dev/null || date)"
    echo "Directory  : $PROJECT_ROOT"
    echo "Python     : $(python --version)"
    echo "Command    : ${CMD[*]}"
    echo "============================================================"
    echo ""
} | tee "$LOG_FILE"

"${CMD[@]}" 2>&1 | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "Finished at: $(date -Iseconds 2>/dev/null || date)" | tee -a "$LOG_FILE"
echo "Log saved to: $LOG_FILE"