#!/usr/bin/env bash
# Start or stop all five agent services locally, in the background.
#
#   scripts/run_agents.sh start   # logs and PIDs in .agent-logs/
#   scripts/run_agents.sh stop
#
# Uses the environment you run it in (LLM_PROVIDER, WANDB_API_KEY,
# WANDB_PROJECT, AGENT_VERSION, ...). PYTHON picks the interpreter
# (default: python). Start PostgreSQL first (see README, step 1).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${LOG_DIR:-$ROOT/.agent-logs}"
PYTHON="${PYTHON:-python}"
AGENTS=(order-management-agent product-recommendation-agent troubleshooting-agent personalization-agent supervisor-agent)
PORTS=(8001 8002 8003 8004 8000)  # same order as AGENTS

start() {
  mkdir -p "$LOG_DIR"
  for agent in "${AGENTS[@]}"; do
    # cd first, on its own: in `cd dir && cmd &` the & backgrounds both, and
    # $! is then a wrapper shell, not the agent
    (cd "$ROOT/agents/$agent/src" || exit 1
     nohup "$PYTHON" main.py > "$LOG_DIR/$agent.log" 2>&1 &
     echo $! > "$LOG_DIR/$agent.pid")
  done
  # The supervisor starts faster than the sub-agents; questions sent before
  # they are up fail, and the supervisor still answers with HTTP 200
  echo "Waiting for all agents (ports ${PORTS[*]}) ..."
  for _ in $(seq 1 90); do
    local waiting=()
    for port in "${PORTS[@]}"; do
      curl -s -o /dev/null "localhost:$port/health" || waiting+=("$port")
    done
    if [[ ${#waiting[@]} -eq 0 ]]; then
      echo "All agents started. Logs: $LOG_DIR"
      return 0
    fi
    sleep 2
  done
  echo "Not up within 3 minutes on ports ${waiting[*]}; see the logs in $LOG_DIR" >&2
  return 1
}

stop() {
  for agent in "${AGENTS[@]}"; do
    pid_file="$LOG_DIR/$agent.pid"
    if [[ -f "$pid_file" ]]; then
      pid="$(cat "$pid_file")"
      kill "$pid" 2>/dev/null || true
      # Give it 10 seconds to shut down cleanly, then force it
      for _ in $(seq 1 10); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
      kill -9 "$pid" 2>/dev/null || true
      rm -f "$pid_file"
    fi
  done
  echo "Stopped."
}

case "${1:-start}" in
  start) start ;;
  stop) stop ;;
  *) echo "usage: $0 start|stop" >&2; exit 2 ;;
esac
