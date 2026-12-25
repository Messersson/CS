# CS QUANT PRO 服务器部署指南

本系统基于 Python 标准库 HTTP 服务 + `numpy/scipy/pandas/scikit-learn/statsmodels`，支持 **Docker Compose 一键部署** 与 **Linux 原生 `systemd` 部署**。

> [!WARNING]
> **安全提醒**：本项目包含可修改模拟/托管账户状态与导出交易档案的接口（如 `/api/autopilot/reset`、`/api/paper/reset`、`/api/autopilot/journal/export`）。**切勿将 `8765` 端口裸露到公网**——请保持绑定 `127.0.0.1:8765`，并通过 **Nginx + HTTPS + Basic Auth** 或内网 VPN（如 Tailscale/WireGuard）访问。

---

## 一、推荐服务器配置
- **系统**：Ubuntu 22.04 / 24.04 LTS（或 Debian 12）
- **配置**：**2 vCPU / 2~4 GB 内存 / ≥ 10 GB 磁盘**（全库目录约 41 MB，100 品 365 日+小时线缓存约 150~300 MB）
- **时区**：`Asia/Shanghai`（与 SteamDT 日线 UTC+8 零点对齐）

---

## 二、方式 A：Docker Compose 一键部署（推荐）

1. **上传代码到服务器**（如 `/opt/cs-quant`，可通过 Git 或 `scp/rsync`；若用 `scp` 可跳过本地 `data/steamdt_api_key.txt` 后在服务器通过 `.env` 配置）。
2. **创建 `.env` 文件**：
   ```bash
   cp .env.example .env
   nano .env   # 填入你的 STEAMDT_API_KEY
   chmod 600 .env
   ```
3. **确保 `data/` 目录存在并启动**：
   ```bash
   mkdir -p data logs
   # 如需沿用本地已有的 sample_prices.csv / 真实缓存 / model_state.json，上传至 ./data/
   docker compose up -d --build
   ```
4. **查看运行状态与自动同步日志**：
   ```bash
   docker compose ps
   curl http://127.0.0.1:8765/api/health
   curl http://127.0.0.1:8765/api/data/sync-status
   docker compose logs -f --tail=50
   ```
   > 服务启动 2 秒后会自动运行后台同步线程（`auto_sync.py`），每 30 分钟增量拉取 SteamDT 最新真实行情并执行防过拟合闭环优化。

5. **后续更新代码**：
   ```bash
   git pull
   docker compose up -d --build
   ```
   `./data` 以宿主机卷挂载，**更新或重建容器不会丢失任何持仓、14 天误差台账、`model_state.json` 或交易训练档案**。

---

## 三、方式 B：Linux 原生 `systemd` 部署（无 Docker）

```bash
# 1. 创建虚拟环境并安装依赖
sudo mkdir -p /opt/cs-quant
sudo chown -R $USER:$USER /opt/cs-quant
cd /opt/cs-quant
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 2. 配置 .env（填入 STEAMDT_API_KEY）
cp .env.example .env
chmod 600 .env

# 3. 确认 data/sample_prices.csv 存在（若缺失可运行生成）
# python scripts/generate_sample_data.py

# 4. 安装并启动 systemd 服务
sudo chown -R www-data:www-data /opt/cs-quant/data /opt/cs-quant/logs
sudo cp deploy/cs-quant.service /etc/systemd/system/cs-quant.service
sudo systemctl daemon-reload
sudo systemctl enable --now cs-quant
sudo systemctl status cs-quant
```

查看实时日志：
```bash
sudo journalctl -u cs-quant -f
```

---

## 四、Nginx 反向代理 + Basic Auth + HTTPS

```bash
sudo apt install -y nginx apache2-utils
sudo htpasswd -c /etc/nginx/.htpasswd_csquant admin
sudo cp deploy/nginx.conf.example /etc/nginx/sites-available/cs-quant
# 修改 server_name 为你的域名
sudo nano /etc/nginx/sites-available/cs-quant
sudo ln -s /etc/nginx/sites-available/cs-quant /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx

# 如已绑定域名，申请免费 Let's Encrypt HTTPS 证书：
sudo apt install -y certbot python3-certbot-nginx
sudo certbot --nginx -d your-domain.example.com
```

---

## 五、线上更新（一键脚本 + GitHub Actions 自动部署）

### 方式 1：服务器上一键安全更新
每次 `git push` 后，在服务器上运行：
```bash
cd /opt/cs-quant
bash deploy/update.sh
```
脚本会自动完成：**备份核心状态文件 → `git pull --ff-only` → 重建/重启服务（自动识别 Docker 或 `systemd`）→ 等待 `/api/health` 就绪检查**。

### 方式 2：GitHub Actions 推送即自动线上更新（推荐）
已内置 [.github/workflows/ci.yml](.github/workflows/ci.yml)（自动跑 `node --check` + `pytest` + Docker 镜像构建校验）与 [.github/workflows/deploy.yml](.github/workflows/deploy.yml)（SSH 自动部署）。

在 GitHub 仓库页面 **`Settings → Secrets and variables → Actions → New repository secret`** 配置以下密钥即可启用推送即上线：

| Secret 名称 | 说明 | 必填 |
|---|---|---|
| `SERVER_HOST` | 服务器公网 IP 或域名 | 是 |
| `SERVER_USER` | SSH 登录用户名（如 `ubuntu` / `root`） | 是 |
| `SERVER_SSH_KEY` | 部署专用 SSH 私钥全文 | 是 |
| `SERVER_PORT` | SSH 端口（默认 `22`） | 否 |
| `DEPLOY_DIR` | 服务器项目路径（默认 `/opt/cs-quant`） | 否 |

> 未配置上述 Secret 前，`deploy.yml` 会安全跳过远程部署，不会误报红灯。

---

## 六、数据备份建议
建议通过 `crontab -e` 每天备份核心状态文件（排除可重新拉取的大缓存）：
```bash
0 4 * * * tar -czf /opt/backups/cs-quant-data-$(date +\%F).tar.gz -C /opt/cs-quant/data model_state.json optimizer_history.jsonl forecast_ledger.jsonl real_market_14d.jsonl ai_autopilot_account.json paper_account.json ai_trade_journal.jsonl 2>/dev/null || true
```
