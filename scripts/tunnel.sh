#!/usr/bin/env bash
# SSH-туннель к приложению и Grafana на GPU-сервере.
# Использование:  bash scripts/tunnel.sh <user> <IP> [путь_к_ключу]
set -euo pipefail

USER_="${1:-ubuntu}"
HOST="${2:?Укажите IP сервера: bash scripts/tunnel.sh user IP [key]}"
KEY="${3:-}"

if [[ -n "$KEY" ]]; then
  exec ssh -i "$KEY" -L 8080:localhost:8080 -L 3000:localhost:3000 -N "${USER_}@${HOST}"
else
  exec ssh -L 8080:localhost:8080 -L 3000:localhost:3000 -N "${USER_}@${HOST}"
fi
