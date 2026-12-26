#!/usr/bin/env bash
# 一键在 Linux 宿主机安装「CS QUANT PRO 宿主机轻量更新代理」（scheme 2）
# 效果：网页点击「立即更新」后，容器通过独立 Bearer Token 通知宿主机执行 deploy/update.sh 重建容器，
#       全程无需把 /var/run/docker.sock 挂进 Web 容器！
#
# 用法：cd /opt/cs-quant && sudo bash deploy/install_host_updater.sh
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_DIR"

# 优先绑定 docker0 网桥 IP（仅容器可访问，不暴露公网）；无 docker0 则退回 127.0.0.1
BRIDGE_IP="$(ip -4 addr show docker0 2>/dev/null | awk '/inet /{print $2}' | cut -d/ -f1 | head -n1 || true)"
BIND_HOST="${BRIDGE_IP:-127.0.0.1}"
PORT="${HOST_UPDATER_PORT:-8766}"

if [ -f .host_updater.env ]; then
  echo "==> 已存在 .host_updater.env，保留现有密钥"
  TOKEN="$(awk -F= '/^HOST_UPDATER_TOKEN=/{print $2}' .host_updater.env | tr -d '[:space:]')"
else
  TOKEN="$(python3 "$APP_DIR/deploy/host_updater.py" --print-token)"
  cat > .host_updater.env <<EOF
HOST_UPDATER_HOST=${BIND_HOST}
HOST_UPDATER_PORT=${PORT}
HOST_UPDATER_TOKEN=${TOKEN}
HOST_UPDATER_SCRIPT=${APP_DIR}/deploy/update.sh
EOF
  chmod 600 .host_updater.env
  echo "==> 已生成 .host_updater.env（权限 600，绑定 ${BIND_HOST}:${PORT}）"
fi

# 同步写入容器 .env（保留其余配置）
touch .env
grep -v '^HOST_UPDATE_WEBHOOK_' .env > .env.tmp || true
cat >> .env.tmp <<EOF
HOST_UPDATE_WEBHOOK_URL=http://${BIND_HOST}:${PORT}/update
HOST_UPDATE_WEBHOOK_TOKEN=${TOKEN}
EOF
mv .env.tmp .env
chmod 600 .env

# 安装 systemd 服务
sed "s|/opt/cs-quant|${APP_DIR}|g" deploy/cs-quant-updater.service > /etc/systemd/system/cs-quant-updater.service
systemctl daemon-reload
systemctl enable --now cs-quant-updater.service
echo "==> systemd 服务已启动："
systemctl status --no-pager -l cs-quant-updater.service | head -n 12 || true

echo ""
echo "==> 最后一步：执行一次 docker compose up -d 让容器加载新的 .env 环境变量即可永久生效！"
echo "    之后在网页右上角点「检查更新 → 立即更新」，就会由宿主机代理自动拉取并重建容器。"
