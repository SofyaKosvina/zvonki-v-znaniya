#!/usr/bin/env bash
# Подготовка свежего GPU-сервера Ubuntu (immers.cloud) и запуск сервиса «Звонки в знания».
# Использование:  bash scripts/bootstrap.sh [--monitoring] [--a100 | --rtx4090]
set -euo pipefail

WITH_MONITORING=0
ENV_TEMPLATE=".env.a100.example"
for arg in "$@"; do
  case "$arg" in
    --monitoring) WITH_MONITORING=1 ;;
    --a100) ENV_TEMPLATE=".env.a100.example" ;;
    --rtx4090) ENV_TEMPLATE=".env.rtx4090.example" ;;
  esac
done
echo "Шаблон окружения: ${ENV_TEMPLATE}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

SUDO=""
if [[ "$(id -u)" -ne 0 ]]; then SUDO="sudo"; fi

log() { echo -e "\n\033[1;36m[bootstrap]\033[0m $*"; }

log "1/6 Проверяем GPU"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
else
  echo "ВНИМАНИЕ: nvidia-smi не найден. Убедитесь, что вы на GPU-машине с установленным драйвером NVIDIA."
fi

log "2/6 Проверяем Docker"
if ! command -v docker >/dev/null 2>&1; then
  log "Устанавливаем Docker..."
  $SUDO apt-get update -y
  $SUDO apt-get install -y ca-certificates curl gnupg
  curl -fsSL https://get.docker.com | $SUDO sh
  $SUDO usermod -aG docker "$USER" || true
fi
if ! docker compose version >/dev/null 2>&1; then
  log "Устанавливаем плагин docker compose..."
  $SUDO apt-get update -y
  $SUDO apt-get install -y docker-compose-plugin || true
fi

log "3/6 Проверяем NVIDIA Container Toolkit"
if ! command -v nvidia-ctk >/dev/null 2>&1; then
  log "Устанавливаем nvidia-container-toolkit..."
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | $SUDO gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | $SUDO tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  $SUDO apt-get update -y
  $SUDO apt-get install -y nvidia-container-toolkit
fi
$SUDO nvidia-ctk runtime configure --runtime=docker || true
$SUDO systemctl restart docker || true

log "4/6 Готовим .env"
if [[ ! -f .env ]]; then
  cp "${ENV_TEMPLATE}" .env
  NEW_PW="$(openssl rand -hex 12 2>/dev/null || echo 'change-me-please')"
  sed -i "s/^GRAFANA_ADMIN_PASSWORD=.*/GRAFANA_ADMIN_PASSWORD=${NEW_PW}/" .env
  echo "Создан .env из ${ENV_TEMPLATE} (пароль Grafana сгенерирован)."
else
  echo ".env уже существует — не трогаем."
fi

log "5/6 Собираем и запускаем контейнеры"
if [[ "$WITH_MONITORING" -eq 1 ]]; then
  $SUDO docker compose --profile monitoring up -d --build
else
  $SUDO docker compose up -d --build
fi

log "6/6 Ждём готовности приложения"
for _ in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:8080/healthz >/dev/null 2>&1; then
    echo "Приложение отвечает."
    break
  fi
  sleep 2
done

cat <<'EOF'

Готово! Что дальше:
  • Модель vLLM скачивается и загружается при первом запуске (10–20 минут).
    Следите за загрузкой:  docker compose logs -f vllm
  • Приложение слушает только localhost:8080. На своём компьютере выполните:
      ssh -L 8080:localhost:8080 -L 3000:localhost:3000 <user>@<IP>
    и откройте http://localhost:8080
  • Если запускали с --monitoring: Grafana — http://localhost:3000 (пароль из .env)
  • Остановить контейнеры:  docker compose down
  • Перед удалением/усыплением сервера — см. docs/RUNBOOK.md (Shelve / Delete)
EOF
