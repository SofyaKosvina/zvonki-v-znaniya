#!/usr/bin/env bash
# Просмотр логов контейнеров: app | vllm | monitoring | all
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
SUDO=""
if [[ "$(id -u)" -ne 0 ]]; then SUDO="sudo"; fi
case "${1:-all}" in
  app) $SUDO docker compose logs -f --tail=200 app ;;
  vllm) $SUDO docker compose logs -f --tail=200 vllm ;;
  monitoring) $SUDO docker compose --profile monitoring logs -f --tail=200 prometheus grafana ;;
  *) $SUDO docker compose logs -f --tail=200 ;;
esac
