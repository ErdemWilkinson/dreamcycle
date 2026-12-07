#!/usr/bin/env bash
set -euo pipefail

# Offline Linux runner for DreamCycle.
# Usage:
#   ./sandbox/run_linux_sandbox.sh pull qwen2.5:0.5b   # One-time model download
#   ./sandbox/run_linux_sandbox.sh night math 5        # Air-gapped Night Phase
#   ./sandbox/run_linux_sandbox.sh morning             # Air-gapped Morning Audit
#   ./sandbox/run_linux_sandbox.sh cycle physics 3     # Full Night -> Morning cycle

ACTION="${1:-cycle}"

case "$ACTION" in
  pull)
    MODEL="${2:-qwen2.5:0.5b}"
    echo "[SETUP] Pulling model '$MODEL' into isolated Docker volume..."
    docker run --rm -v dreamcycle_ollama:/root/.ollama ollama/ollama pull "$MODEL"
    echo "[SETUP] Done. Future runs are 100% air-gapped (internal: true)."
    ;;
  night)
    DOMAIN="${2:-math}"
    ROUNDS="${3:-3}"
    docker compose run --rm dreamcycle dream --domain "$DOMAIN" --rounds "$ROUNDS"
    ;;
  morning)
    DATE_ARG="${2:-}"
    if [[ -n "$DATE_ARG" ]]; then
      docker compose run --rm dreamcycle audit --date "$DATE_ARG"
    else
      docker compose run --rm dreamcycle audit
    fi
    ;;
  cycle)
    DOMAIN="${2:-math}"
    ROUNDS="${3:-3}"
    docker compose run --rm dreamcycle cycle --domain "$DOMAIN" --rounds "$ROUNDS"
    ;;
  *)
    echo "Unknown action: $ACTION (expected: pull | night | morning | cycle)"
    exit 1
    ;;
esac
