#!/usr/bin/env bash
# Остановить контейнеры (данные и модель в томах сохраняются).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
SUDO=""
if [[ "$(id -u)" -ne 0 ]]; then SUDO="sudo"; fi
$SUDO docker compose --profile monitoring down
echo "Контейнеры остановлены. Тома с моделью и данными сохранены."
