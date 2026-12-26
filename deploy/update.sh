#!/usr/bin/env bash
# CS QUANT PRO 线上安全一键更新脚本
# 用法：cd /opt/cs-quant && bash deploy/update.sh
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_DIR"

echo "==> [1/4] 备份核心状态文件到 ./backups/"
mkdir -p backups data logs
BACKUP_FILE="backups/data-$(date +%Y%m%d-%H%M%S).tar.gz"
BACKUP_LIST=$(ls data 2>/dev/null | grep -E '^(model_state\.json|calibration_state\.json|optimizer_history\.jsonl|forecast_ledger\.jsonl|forecast_30m_history\.jsonl|market_boards_history\.jsonl|platform_quotes_history\.jsonl|real_market_14d\.jsonl|ai_autopilot_account\.json|paper_account\.json|real_accounts\.json|ai_trade_journal\.jsonl|direction_predictions\.jsonl|model_experiments\.jsonl)$' || true)
if [ -n "$BACKUP_LIST" ]; then
  tar -czf "$BACKUP_FILE" -C data $BACKUP_LIST 2>/dev/null || true
  echo "    备份完成: $BACKUP_FILE"
else
  echo "    暂无核心状态文件需备份，跳过"
fi

echo "==> [2/4] 拉取 GitHub main 分支最新代码"
git fetch origin main
git pull --ff-only origin main

echo "==> [3/4] 重建并重启服务"
if [ -f docker-compose.yml ] && command -v docker >/dev/null 2>&1; then
  docker compose up -d --build
  docker image prune -f >/dev/null 2>&1 || true
elif command -v systemctl >/dev/null 2>&1 && systemctl list-unit-files | grep -q '^cs-quant\.service'; then
  if [ -d .venv ]; then
    .venv/bin/pip install -r requirements.txt
  fi
  sudo systemctl restart cs-quant
else
  echo "ERROR: 未检测到 Docker 或 cs-quant.service，请先按 DEPLOY.md 完成首次部署。" >&2
  exit 1
fi

echo "==> [4/4] 健康检查 /api/health"
for i in $(seq 1 20); do
  if curl -fsS http://127.0.0.1:8765/api/health >/dev/null 2>&1; then
    echo "    服务已就绪！"
    curl -fsS http://127.0.0.1:8765/api/data/sync-status || true
    echo ""
    exit 0
  fi
  sleep 2
done

echo "ERROR: 健康检查超时，请检查日志 (docker compose logs --tail=50 或 journalctl -u cs-quant -n 50)。" >&2
exit 1
