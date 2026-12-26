# 更新日志（CHANGELOG）

本项目遵循 [语义化版本 2.0.0（SemVer）](https://semver.org/lang/zh-CN/)：`MAJOR.MINOR.PATCH`。
- **MAJOR**：不兼容的架构/接口/账本结构变更
- **MINOR**：向后兼容的新功能页面、模型或接口
- **PATCH**：Bug 修复、界面细节优化、参数微调与文档更新

发布新版本可使用辅助脚本：`python scripts/release.py patch|minor|major [--dry-run]`

---

## [1.17.1] - 2026-12-26

### 修复（Fixed）
- 修复 `真实账户` 净值曲线 `drawRealDeskEquityChart()` 调用主题色辅助函数 `getThemeColors()` 的引用问题及中等宽度视口下 `C5GAME` 余额卡片按钮自适应换行。

---

## [1.17.0] - 2026-12-26

### 深度升级（Institutional Real Desk Upgrade）
- **`真实账户`（`#realdesk`）机构级深度升级**：
  - **C5GAME 官方 OpenAPI 余额只读直连同步**：新增 `fetch_c5_balance_readonly()` 与 `sync_c5_balance_to_ledger()`（调用 `GET https://openapi.c5game.com/merchant/account/v2/balance`，支持 gzip 解压与全链路密钥脱敏），前端支持一键 **测试 C5 连接** 与 **官方同步余额**；
  - **分平台余额预算 + 5 档价格分散 + 跨三平台最优卖出引擎**：`generate_real_tickets()` 严格感知各平台真实可用现金（扣除未成交买单占用），自动覆盖 `<¥50` / `¥50-99` / `¥100-299` / `¥300-999` / `≥¥1000` 五个价位档并回收零头现金多买；Steam 满 T+7 解锁持仓支持在 BUFF / 悠悠有品 / C5 间跨平台择优卖出（自动推荐扣卖出费后净到手最高平台）；
  - **外部钱包 ⇄ 三平台充提资金账本 + 双口径净盈亏 + 真实净值曲线**：完整追踪外部钱包余额、累计投入本金、提现到账与已付提现费（充入 `0%` 费，提现 `1.0%` 费，总资产严格守恒），新增 4 张机构级 KPI 卡、常驻「提现后净盈亏」与 `#rdEquityChart` 总资产净值曲线；
  - **结构化成交确认弹窗 + 中文名自动识别 + CSV 批量导入**：以实时试算手续费/净盈亏/成交后余额的 `#rdConfirmModal` 弹窗取代原生 `prompt()`，录入持仓支持直接输入中文饰品名并新增 CSV 批量导入；
  - **17 维实盘特征闭环反哺递归自优化（`1.5×` 实盘权重）**：真实账户买入与满 T+7 卖出自动捕获并配对 17 维特征快照（`account_mode="real_desk_live"`）写入 `data/ai_trade_journal.jsonl`，`auto_optimizer.py` 以 `1.5×` 实盘权重联合学习方向子模型权重。

---

## [1.16.0] - 2026-12-26

### 新增与完善（Added / Improved）
- **`真实账户`（`#realdesk`）全闭环执行升级**：
  - 待执行指令单新增 **`打开平台`** 快捷直达链接（直跳网易 BUFF / 悠悠有品 / C5GAME 搜索页）；
  - 真实持仓明细新增 **`卖出`**（严格校验 T+7 锁定、实扣卖出平台手续费并自动写入成交流水与训练库）与 **`删除`**（清理误录）；
  - 新增 **`真实成交流水`** 审计表与 **`导出成交 CSV`** 接口（`GET /api/real-desk/fills/export`）；
  - `auto_sync.py` 每 30 分钟自动巡检真实持仓（仅满 T+7 且触发止盈/止损时生成 `SELL` 指令单并推送 Webhook 到手机）。

---

## [1.15.0] - 2026-12-26

### 新增（Added）
- **全新「真实账户」托管工作台（`#realdesk` · BUFF / 悠悠有品 / C5GAME 安全半自动执行）**：
  - 新增 `src/cs_quant/real_desk.py` 与 `/api/real-desk/*` 全套接口（严格零密码、零 Cookie、零 Steam API Key）；
  - **C5GAME 官方 OpenAPI 密钥加密保险箱**：`AES-256-GCM` 只写不读加密保存 `app-key` / `app-secret` 至 `data/c5_api_key.enc`；
  - **手机实时通知 Webhook 加密配置**：支持飞书 / 钉钉 / 企业微信 / Server酱 / 通用 JSON POST（加密保存至 `data/alert_webhook.enc`）；
  - **三平台真实余额 + 真实持仓账本（`data/real_accounts.json`，已 gitignore）**：分平台维护余额与持仓，支持手工录入已有持仓并强制启动 CS2 T+7 锁定倒计时；
  - **AI 半自动待执行交易指令单**：一键生成跨平台买/卖指令单（附一键复制英文原名与预期净收益），你在官方 App 下单后点 **`我已成交`** 自动更新余额、T+7 锁仓并永久写入训练日志。

---

## [1.14.1] - 2026-12-26

### 修复（Fixed）
- 修复 `误差追踪`（`loadTracker()`）中 `d.auto_opt_schedule` 未定义（应为 `sumP.auto_opt_schedule`）导致的 `ReferenceError`，恢复 `trackerChart`、分模型误差排行榜、分步长衰减曲线与每 2 周自动优化倒计时正常渲染。

---

## [1.14.0] - 2026-12-26

### 完成收尾（Completed All Code Gaps）
- **`买入排行` 接通跨平台最优路由徽章**：零阻塞读取已缓存多平台真实报价，直接标注 `最优买→最优卖` 路由与对比 BUFF 净省金额悬停提示；
- **`AI 托管` 卖出结算接通跨平台最优卖出**：`auto_best` 模式下，满 T+7 解锁触发止盈/止损/到期卖出时自动按最高净到手可提现平台真实挂单价与费率成交，并记录 `sell_platform`；
- **`/api/items` 增加 30 秒内存快照缓存**：与 `/api/items/names` 对齐，消除后台同步期间前端首屏加载超时；
- **`误差追踪` 新增「7 大量化训练数据留存总览」面板**：实时展示全部 7 类真实数据文件的记录数、体积、时间跨度、保留策略与接入状态。

---

## [1.13.0] - 2026-12-26

### 新增与强化（Added / Strengthened）
- **全链路训练数据永久/长周期留存与自动训练清单（`training_manifest.py`）**：
  - 新增 `src/cs_quant/training_manifest.py` 与 `data/training_manifest.json`（已 gitignore），统一汇总全部 **7 类真实训练数据源**（真实行情 14d 配对库、主预测台账、每 30 分钟重预测曲线、五大榜单真实 vs 预测7天、多平台价差时序、AI 托管交易与 17 维特征、SteamDT 盘中快照）；
  - `forecast_history_30m.py` 保留周期由 `14` 天延长至 **`30` 天**（覆盖完整两个 14 天递归自优化周期）；
  - `platform_compare.py` 新增 **`data/platform_quotes_history.jsonl`**（按 30 分钟槽位幂等追加，保留 **`90` 天**），并接入 `auto_sync.py` 每 30 分钟批量轮询（单次 `/open/cs2/v1/price/batch`）；
  - `auto_optimizer.py` 每次递归优化自动把榜单 `Hit@10`、30m 重预测曲线数量与多平台价差样本量写入 `model_state.json`；
  - `GET /api/tracker/retention` 新增返回 `training_inventory`；`/api/items/names` 增加 30s 内存快照缓存消除后台同步期间阻塞。

---

## [1.12.0] - 2026-12-26

### 新增（Added）
- **SteamDT 加密保险箱升级为「主 + 备」双密钥容灾切换（均 `AES-256-GCM` 加密、只写不读）**：
  - `secret_store.py` 新增 `backup` 槽位（独立密文文件 `data/steamdt_api_key_backup.enc`，已被 `.gitignore` 忽略），同时支持环境变量 `STEAMDT_BACKUP_API_KEY`；
  - `steamdt_openapi._request_json()` 仅在主密钥鉴权失效（HTTP `401/403`）时自动切换至备用密钥容灾（不对 HTTP `429` 限流做轮询绕过）；
  - 前端 `SteamDT 密钥` 弹窗同步展示主/备密钥状态、掩码与 SHA-256 指纹，新增写入槽位选择与独立清除按钮，顶部状态胶囊在备密钥就绪时显示 `+备`。

---

## [1.11.0] - 2026-12-26

### 新增与优化（Added / Improved）
- **各平台实时智能比价引擎（买入 0% · 综合卖出交易费与提现费）**：
  - 新增 `src/cs_quant/platform_compare.py`，对接 SteamDT 官方 `/open/cs2/v1/price/single` 与 `/open/cs2/v1/price/batch` 接口（10 分钟内存+磁盘缓存 `data/steamdt_platform_quotes.json`，已 gitignore），实时对比 `BUFF / 悠悠有品 / C5 / HaloSkins / CSFloat / Steam` 真实最低在售价与在售库存；
  - 自动选出 **`推荐买入平台`**（最低有库存价）、**`最优卖出（场内滚存，仅扣卖出费）`**、**`最优卖出（提现到手，扣卖出费+提现费）`**，并计算对比 BUFF 买卖的净省金额（Steam 余额不可提现，仅作参考不作为卖出目标）；
  - 新增 `GET /api/market/platform-compare` 与 `POST /api/market/platform-compare/batch` 接口；在 `总览` 新增 **`跨平台实时智能比价`** 面板与实时明细表；
  - `AI 托管` 在 `auto_best` 模式下自动批量调用多平台比价，按最优平台真实在售价买入并记录 `buy_platform → best_sell_platform` 路径；
  - 优化 `AI 托管` 展示细节：运行不足 30 天时不再外推年化 CAGR；`提现后净盈亏` 悬停拆分 `饰品提现费` 与 `闲置现金提现费`。

---

## [1.10.2] - 2026-12-25

### 修复（Fixed）
- **Docker / 无 `git` 服务器环境线上更新修复**：
  - `Dockerfile` 补充 `COPY VERSION CHANGELOG.md ./`，确保容器内正确读取项目版本号；
  - `updater.py` 在无 `.git` 目录或未安装 `git` 时跳过 `git ls-remote`，直接通过 GitHub REST API 检查新版本并给出准确的宿主机更新命令（`git pull && docker compose up -d --build`），彻底消除 `[Errno 2] No such file or directory: 'git'`。

---

## [1.10.1] - 2026-12-25

### 修复与一致性对齐（Fixed / Aligned）
- **全站成本口径统一**：`总览`（`_cost_model_from`）默认对齐全站 **`sell_fee_only_model()`（买入 0%、0% 滑点、仅卖出平台交易手续费）**，顶部胶囊显示 **`买0%/卖2.50% · T+7`**（显式传 `cost_mode=conservative` 仍可切换到保守吃单口径研究）；
- **中文名称防闪烁**：`AI 托管`（`loadAutopilotLive` / `init`）在词典未就绪时自动补拉 `/api/items/names` 并重绘，杜绝直接访问 `#autopilot` 时决策日志与持仓表闪现英文名；
- **界面文案与对齐修正**：`apSubtitle` 更新为 `701 品 × 365 天 · 买入0%仅卖出费 · 多价位分散与 T+7 锁定`；修正 `toolbar-row label.inline-check` 为水平内联对齐（`分散价位档+多买` 勾选框与文字同行显示）。

---

## [1.10.0] - 2026-12-25

### 新增（Added）
- **CS2 五大市场榜单 Top 10（真实当前 + 预测未来 7 天）与持久化训练归档**：
  - 新增 `src/cs_quant/market_boards.py`，覆盖 **`在售价涨幅榜`、`在售价跌幅榜`、`成交榜`（小时线活跃代理）、`热度榜`（综合代理）、`热度上升榜`（热度变化代理）**，每个榜单严格返回 **Top 10**；
  - 使用严格因果闭式岭回归（NumPy Ridge，仅使用已到期样本 `t <= latest_date - 7d`）同步生成五大榜单的 **未来 7 天预测 Top 10**（含目标价与 `P(UP)`）；
  - 每次刷新按交易日幂等归档至 `data/market_boards_history.jsonl`（默认留存 90 天，已加入 `.gitignore`），满 7 天后自动配对真实榜单核算 **`Hit@10` 命中率** 供后续模型训练使用；
  - 新增 `GET /api/market/boards/history` 接口；`总览` 顶部升级为宽幅双列 Top 10 榜单面板，支持一键切换 **`真实当前 ⇄ 预测未来 7 天`** 与五大榜单 Tab。

---

## [1.9.0] - 2026-12-25

### 新增（Added）
- **SteamDT OpenAPI 密钥前端加密保险箱（严格只写不读）**：
  - 新增 `src/cs_quant/secret_store.py`：使用 **`AES-256-GCM` 认证加密**（无 `cryptography` 环境自动降级为 `HMAC-SHA256-CTR`）+ 分离主密钥（`data/.steamdt_master.key` 或环境变量 `STEAMDT_MASTER_KEY`）加密保存密钥至 `data/steamdt_api_key.enc`；
  - 后端新增 `GET/POST /api/steamdt/config`、`POST /api/steamdt/config/migrate`、`POST /api/steamdt/config/delete`、`POST /api/steamdt/test`；**不提供任何明文读取或解密接口**，仅返回掩码（`••••xxxx`）、SHA-256 指纹与配置状态；
  - 顶部状态栏新增 **`SteamDT 密钥`** 按钮与加密保险箱弹窗：支持录入加密保存（保存后立即清空输入框）、一键迁移并覆写销毁旧版明文 `data/steamdt_api_key.txt`、连通性测试及清除；
  - `.gitignore` 新增 `data/steamdt_api_key.enc`、`data/.steamdt_*`、`data/*.enc`，确保密文与主密钥绝不提交至 GitHub。

---

## [1.8.2] - 2026-12-25

### 新增与优化（Added / Improved）
- **AI 托管多价格档位分散建仓 + 零头资金回收多买算法（`_plan_diversified_buys`）**：
  - 将标的按真实价格划分为 5 个档位：`超低价<¥50`、`几十元¥50-99`、`百元低¥100-299`、`百元高¥300-999`、`千元档≥¥1000`；
  - `Pass 1` 优先覆盖尚未持有的价格档位，每档取预期净收益最高且买得起的标的；`Pass 2` 柔和抑制已占档位权重以促进跨档分散；
  - 分配阶段先保证每只入选标的拿到最小起步份数，再把剩余可用现金按「收益 × 档位均衡系数」逐件加仓，最后回收零头资金补买次优高分低价标的，显著提升单次购入件数与资金利用率；
  - `max_return` 模式下仅优先选择扣费后预期净收益为正的标的，避免为凑档位买入负期望饰品；
  - 决策日志新增覆盖价位档统计与总购入件数；前端工具栏新增 **`分散价位档+多买`** 开关（默认开启），并修正 `⚡ 收益最大化预设` 的提示框 ID 及单品上限（默认 25% 兼顾收益与分散）。

---

## [1.8.1] - 2026-12-25

### 修复与优化（Fixed / Improved）
- **AI 托管账户总资产与盈亏卡片补齐「外部钱包余额」与「提现后净盈亏」**：
  - `账户总资产` 卡片新增绿色 **`外部钱包`** 分段条与金额行（含 `充/提` 一键定位按钮），汇总口径同时覆盖 `现金 + 仓库饰品 + 外部钱包`，避免提现后误显示虚假亏损；
  - `扣费净盈亏` 卡片常驻显示 **`提现后净盈亏`**（及悬停费用拆解），并新增 **`场内账面 ⇄ 提现到手`** 卡片内一键切换胶囊，无需再从参数栏或底部对比表中寻找；
  - `ai_autopilot._attach_fee_and_cashout()` 新增 `total_with_wallet_equity`、`in_platform_with_wallet_pnl`、`cash_out_with_wallet_equity`、`cash_out_with_wallet_pnl` 字段（已提现至钱包的资金不重复扣提现费）；
  - `api_server._send_static()` 为 HTML/CSS/JS 增加 `Cache-Control: no-store, must-revalidate` 并引入 `?v=1.8.1` 版本参数，防止浏览器加载旧版前端缓存。

---

## [1.8.0] - 2026-12-25

### 新增（Added）
- **SteamDT 官方 CS2 大盘实时指数 & 本地 701 品板块轮动/涨跌幅榜**：
  - 新增 `src/cs_quant/market_overview.py` 与 `/api/market/overview` 接口，调用官方开放平台 `GET /open/cs2/broad/v1/index`（带 10 分钟缓存与 `data/steamdt_broad_index.json` 落盘兜底）；
  - 在 `总览` 顶部新增紧凑三栏实时条：**CS2 大盘实时指数 + 24h 分时折线图**、**一级板块强弱（枪皮/手套/刀皮/武器箱/探员 1日 & 7日涨跌）**、**真实涨跌幅榜（一键切换涨幅/跌幅，点击跳转总览）**；
  - 纳入 `auto_sync.py` 每 30 分钟自动刷新队列。

---

## [1.7.1] - 2026-12-25

### 性能（Performance）
- **多线程高并发与 NumPy 向量化全链路加速（701 品 / 10.5 万样本）**：
  - `direction_model._precompute_item_features()`：消除逐日 `np.cov`/`np.std` 循环，全面向量化为 `np.cumsum` + `sliding_window_view`（701 品仅 **`0.85s`**）；
  - `ai_autopilot._prepare_panel_data()`：用向量化滚动方差替换 24 万次 `statistics.stdev()` 并新增 `_PANEL_DATA_CACHE` 内存缓存（冷算 **`55.84s → 6.86s`**，命中 **`0.0008s`**）；
  - `ai_autopilot._fit_engines_as_of()`：`ThreadPoolExecutor(4)` 并行拟合 `LR / HGB / ET (n_jobs=8) / Ridge`（**`5.28s → 3.36s`**，充分利用 32 核 CPU）；
  - `real_data._load_hourly_micro_by_slug()`：12 线程并发解析小时线 JSON；
  - 实测全量 701 品重算从 **`70.98s` 降至冷启动 `20.33s` / 热缓存 `~3.4s`**（再次点击命中排行缓存 **`<50ms`**）。

---

## [1.7.0] - 2026-12-25

### 新增（Added）
- **每 30 分钟全系统滚动重预测与历史预测轨迹叠加保留**：
  - 新增 `src/cs_quant/forecast_history_30m.py` 与持久化训练档案 `data/forecast_30m_history.jsonl`（滚动保留 14 天，已加入 `.gitignore`）；
  - 后台 `auto_sync.py` 每 30 分钟刷新真实价格与重估账本后，自动对 **在仓标的 + 近期查看标的 + 基准热门标的** 重跑预测并**追加保留**每次 30 分钟预测曲线（绝不覆盖前一次曲线）；
  - 新增 `/api/tracker/history-30m` 接口；访问 `/api/forecast` 时自动将该标的纳入 30 分钟滚动队列并记录当前槽预测；
  - `总览` 主图右上角新增 **`历史30m预测 (N)`** 勾选框（默认开启），直接在原预测曲线图上以渐隐金色虚线保留前几次 30 分钟预测轨迹，便于直观对比模型漂移与真实走势，同时为后续模型训练留存宝贵时间序列数据。

---

## [1.6.0] - 2026-12-25

### 新增（Added）
- **外部钱包 ⇄ 平台账户真实充提闭环（`AI 托管`）**：
  - 新增 `deposit_to_autopilot()` 与 `withdraw_from_autopilot()`（线程安全持久化至 `data/ai_autopilot_account.json` 的 `wallet_ledger`）及 `/api/autopilot/wallet/deposit|withdraw` 接口；
  - **钱包充入平台账户 `0%` 手续费**；
  - **从平台可用现金提现回外部钱包时，严格按平台提现费率实扣一次手续费**（如 BUFF `1.0%`：提 `¥1,000` 到账钱包 `¥990`，实付提现费 `¥10`；仓库饰品需先卖出成交变成可用现金后才可提现）；
  - 页面新增「我的钱包」划转栏，直观展示 **外部钱包余额、累计充入、累计提现到账、已实付提现费** 及 **`填可用现金 / 充值进账户 / 提现到钱包`** 快捷按钮。

---

## [1.5.0] - 2026-12-25

### 新增（Added）
- **真实 SteamDT 标的池扩容至 `700` 品（四平台全覆盖）**：
  - `gun`（枪皮）：`332 → 382`（`+50`）；
  - `glove`（手套）：`84 → 134`（`+50`）；
  - `knife`（刀皮）：`36 → 131`（`+95`）；
  - `case`（武器箱）：`41 → 46`（`+5`，补齐全部 CS2 四平台武器箱！）；
  - `other`（探员）：`7`。
- **`买入排行` (`#buy`) 一键分类计数标签栏**：新增 **`全部 / 枪皮 / 手套 / 刀皮 / 武器箱`** 快捷切换胶囊（实时显示各品类数量，0ms 即时筛选）；同步放开 `/api/items` 与下拉框上限至 `800`。
- **30 分钟全系统自动盯市刷新**：后台每 30 分钟强制刷新在仓饰品盘中真实价格并自动执行 `AI 托管` 与 `模拟实盘` 重估/止盈止损，前端自动同步刷新。

---

## [1.4.0] - 2026-12-25

### 新增（Added）
- **AI 托管「⚡ 收益最大化预设」（不限平台 / 不限件数 / 不限单品仓位）**：
  - 新增 `platform="auto_best"` 自动择优主流低费率平台（买入 `0%` / 卖出 `2.0%` 悠悠有品场内口径）；
  - 放开硬性上限：`max_positions` 提至 `1~50`、`max_single_weight` 提至 `5%~100%`（允许全仓单个最优标的）、`cash_reserve` 支持 `0%`；
  - 新增 `sizing_mode="max_return"`：按扣卖出手续费后的预期净收益 × 置信优势排序并集中买满可用资金（剩余资金顺延配置次优标的）；
  - `AI 托管` 页面新增一键 **`⚡ 收益最大化预设`** 按钮，并将默认 `盈利口径` 切换为 **`场内滚存(仅卖出费)`**。

---

## [1.3.0] - 2026-12-25

### 新增（Added）
- **总览图表「✦ AI 预测」一键叠加曲线与研判报告**：
  - 在 `总览` 主图右上角新增 **`✦ AI 预测`** 按钮（未配置 AI 服务商时自动弹出 `配置 AI 模型` 弹窗）；
  - 点击后调用当前启用的 AI 服务商，直接在主图上叠加粉色虚线 **`◆ AI预测`** 曲线（兼容滚轮缩放、拖拽平移、Y 轴自适应及悬停十字线实时读数）；
  - 图表下方展开结构化研判卡片：包含 **价格走向分析**、**主力资金态度与依据**、**切实购买建议（含挂单入场区间、止盈/止损、建议仓位与 T+7 锁定风险提醒）**，扣卖出手续费净收益由后端 `sell_fee_only_model()` 精确计算；
  - 新增 `_align_ai_price_curve()` 严格对齐预测日期并限制 ±35% 安全包络，防止模型输出缺项或极端值导致图表失真。

---

## [1.2.0] - 2026-12-25

### 新增（Added）
- **多服务商 AI 模型接入配置中心（`智能体` → `配置 AI 模型`）**：
  - 新增 `src/cs_quant/llm_providers.py` 与 `/api/llm/config|profiles|profiles/activate|profiles/delete|models|test` 接口；
  - 内置 **8 大 OpenAI 兼容服务商预设**（DeepSeek、智谱 GLM、Kimi 月之暗面、通义千问、硅基流动、火山方舟豆包、MiniMax、其他/自定义），支持两步式弹窗选择与自定义接口地址；
  - 支持 **多条配置并存与一键切换**、**`自动获取模型`**（调用 `GET {base_url}/models`）、**`测试连接`**；
  - API Key 仅保存于本机 `data/llm_config.json`（已加入 `.gitignore`），对外接口严格脱敏，永不回传明文 Key。
- **AI 二次复核兼容所有配置服务商**：`gpt_forecast.py` 升级为通用 OpenAI 兼容 `chat/completions` 调用（自动剥离 `<think>` 与 ```json 代码块），并修复前端 `runGptForecast()` 字段映射（`d.gpt_forecast`）。

---

## [1.1.1] - 2026-12-25

### 修复（Fixed）
- **统一全站真实挂单成本口径（买入 0% 手续费，卖出仅扣平台交易手续费）**：
  - 新增 `costs.sell_fee_only_model()`（`half_spread=0`、`slippage=0`、`withdraw_fee_rate=0`），保留 `DEFAULT_COST_MODEL` 兼容已有风控与保守吃单研究测试；
  - `模拟实盘` (`paper_trading.py` / `/api/paper/order`) 默认按 **买入 `¥0.00` 手续费（`exec_price == market_price`）、卖出仅扣平台费（BUFF `2.5%` / C5 `2.0%` / 悠悠有品 `2.0%`）** 结算，不再每笔叠加 `1.2%+1.2%` 价差滑点或重复扣提现费；
  - `AI 托管` (`ai_autopilot.py`) 新增 `cost_mode`（默认 `"fee_only"`，可选 `"conservative"`），场内滚存与 6 平台对比表均按 **买入 0 费 / 卖出仅平台费** 执行，提现抽点仅在「预计一次性提现到手」单独扣除一次。

---

## [1.1.0] - 2026-12-25

### 新增（Added）
- **501 品真实 SteamDT 流动性标的池**：将 `CORE_LIQUID_ITEMS` 扩展至 **500+ 已验证四平台高流动性饰品**（覆盖几十/百/千元档枪皮、手套、刀具与武器箱），默认聚焦 `gun_glove_core`。
- **全量真实 `买入排行` (`#buy`) 与三档成本口径即时切换**：基于全部 501 个真实 SteamDT 标的按综合买入推荐值排序（`P(UP) 35% + 扣费净收益 30% + 威科夫承接 20% + 波动稳定性 15%`）；默认采用 **`仅卖出手续费（场内滚存）`**，支持 0ms 切换对比 **`卖出手续费+提现（一次性出金）`** 与 **`含价差+滑点（保守吃单）`**。
- **14 天自动递归自优化**：`auto_sync.py` 严格按每 2 周周期（`AUTO_OPT_INTERVAL_DAYS = 14`）自动触发 `run_optimization_cycle()` 并融合方向命中率联合权重与实盘反馈门槛。
- **安全与并发加固**：新增 `src/cs_quant/security.py`（可重入状态锁、CSRF `Origin` 校验、可选 `CS_QUANT_API_TOKEN` 写接口鉴权与 HTTP 安全响应头）。
- **应用内更新增强**：`updater.py` 兼容 Windows 平台安全平滑重启，增加未提交改动提示与更完整的单元验证。

### 修复与优化（Fixed / Performance）
- **100% 中文真实标的下拉菜单**：`/api/items` 默认只返回真实 SteamDT 标的并补齐 `★ ` 前缀与磨损兜底中文翻译，彻底消除下拉框中的 35 个虚构英文样例条目（`501/501` 零英文残留）。
- **数据集缓存与并发去抖**：为 `real_data.py` 增加线程安全目录签名缓存与单文件 `(mtime_ns, size)` 微缓存（命中耗时降至 **`3.5ms`**，内存峰值从 `1.76 GB` 降至 `~476 MB`），为 `buy_ranking.py` 增加 singleflight 互斥锁并降低后台同步缓存失效频率。
- **单测修复**：`tests/test_updater.py` 改用动态读取 `VERSION` 校验，避免版本升级后断言失效。

---

## [1.0.0] - 2026-12-25

### 新增（Added）
- **量化核心与风控升级**：精确乘法往返成本模型（7 大平台预设 + 提现费率 + 强制 CS2 T+7 锁定）、`GARCH(1,1)` / `HAR` 波动率预测、`VaR/CVaR`、显著性门控分数凯利仓位、Benjamini-Hochberg FDR 多重检验修正、保形预测区间校准与事件驱动策略回测。
- **真实 SteamDT 数据管线与自动同步**：修复 `type=1`/`type=2` 混淆问题，融合 365 日真实日线 OHLC 与 1 小时高频微观结构；内置后台自动增量同步线程（`auto_sync.py`，启动即运行、每 30 分钟增量更新），支持全库 **45,000+ 饰品** 中英文即时检索与一键拉取并入全局真实池（`/api/items/search`、`/api/items/pull`、`/api/data/sync-status`）。
- **曲线主力与高置信方向模型**：新增无成交量纯曲线威科夫检测模式、`wyckoff_panel` 面板模型与 17 维黄金特征方向堆叠分类器（`LR + HGB + ExtraTrees`，置信度门控与 `ABSTAIN` 机制）。
- **`AI 托管` 新功能页面（`#autopilot`）**：
  - 默认「持续托管账户（从今日起算）」，严格禁止回溯历史日期伪造盈利（`_live_account_is_honest()` 自动审计清零），强制执行 T+7 交易冷却期；
  - 独立「历史因果回测（研究用）」模式，绝不污染实盘账户与真实训练档案；
  - 初始资产完全由用户输入（最低 ¥100，跨 `AI 托管 / 策略回测 / 模拟实盘重置` 自动记忆联动）；
  - 精确区分 **平台交易手续费 + 滑点 + 在仓预计变现费 + 提现手续费**，内置 **6 大平台真实到手盈亏横向对比表**；
  - 永久真实交易训练档案（`data/ai_trade_journal.jsonl`），完整记录买入/卖出时间、真实盘口 OHLC、子模型概率拆分、买入分析原因及 17 维无前视特征向量，支持一键导出 CSV/JSONL。
- **全自动闭环学习与防过拟合验证**：14 天滚动保留库（预测曲线 vs 真实走势）；每 30 分钟随行情同步自动执行 `run_optimization_cycle()`（点预测防退化闸门）与 `compute_direction_weights_from_journal()`（仅用 `live_autopilot` 且满 T+7 成交，≥20 笔门槛 + 时序 70/30 样本外 Brier 验证闸门，自动更新 `LR / HGB / ET` 线上权重）。
- **前端终端重设计与中英文一键切换**：全新 `CS QUANT PRO` 暗色/亮色双主题终端（10 个视图），顶部新增 **`中文名 ⇄ EN`** 一键全局切换按钮（对接本地 SteamDT 官方中文词典，中英文混合检索）。
- **模拟实盘防作弊加固**：成交价与成交日期完全锁定服务器端最新 SteamDT 真实行情与当日系统日期（`#paperQuote` 只读），强制 T+7 拦截。
- **部署与工程化**：补齐 `requirements.txt`、`Dockerfile`、`docker-compose.yml`、`.dockerignore`、`.gitignore`、`.env.example`、`deploy/cs-quant.service`、`deploy/nginx.conf.example`、`deploy/update.sh`、`DEPLOY.md`、GitHub Actions（`ci.yml` + `deploy.yml`）与 SemVer 版本管理体系（`VERSION`、`CHANGELOG.md`、`scripts/release.py`）。

### 验证（Verified）
- `pytest -q`：**203 passed**
- `node --check web/assets/app.js`：`JS SYNTAX OK`
- `docker compose config --quiet`：`OK`
