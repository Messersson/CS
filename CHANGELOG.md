# 更新日志（CHANGELOG）

本项目遵循 [语义化版本 2.0.0（SemVer）](https://semver.org/lang/zh-CN/)：`MAJOR.MINOR.PATCH`。
- **MAJOR**：不兼容的架构/接口/账本结构变更
- **MINOR**：向后兼容的新功能页面、模型或接口
- **PATCH**：Bug 修复、界面细节优化、参数微调与文档更新

发布新版本可使用辅助脚本：`python scripts/release.py patch|minor|major [--dry-run]`

## v1.41.0 — 2026-12-27

- 月度提案冻结后使用新的 30 天行情验收，限制可发布参数，支持回滚并防止重复应用。
- 托管模拟盘增加零成交后重评、待单去重、筛选诊断与独立研究采样。
- 面板模型统一离线和实时评分，新增账户回放、成本归因与小时特征对照实验；研究模型未替换线上引擎。

---

## [1.40.0] - 2026-12-27

### 闭环全部多 AI 委员会缺口 + LightGBM 跨周期（7/14/21/30 天）实测排行榜
- **Panel ML 跨周期 × 头部集中度实测**（`src/cs_quant/panel_ml.py`）：
  - 新增 `run_panel_horizon_sweep()`（7/14/21/30 天 × Top-5 / Top-10 / Top-20 × BUFF 2.5% vs 悠悠 2.0%）、`get_panel_ranking_latest()` 与接口 `/api/panel-ml/horizons`、`/api/panel-ml/ranking`、`/api/panel-ml/horizon-sweep`；
  - CatBoost 启用 `allow_writing_files=False`，杜绝临时目录 `catboost_info/` 污染仓库；
  - **`模型对比`** 页新增跨周期实测结果表。
- **彻底闭环多 AI 委员会与月度训练 5 个细项**：
  - `src/cs_quant/ai_autopilot.py`：`vote_gate` 真正拦截 ≥50% AI 看空的拟买单；`supplement` 将通过本地净收益与 T+7 闸门的 AI 提名加入买入规划（并复用结果避免重复调 API）；
  - `src/cs_quant/ai_committee.py`：`summarize_committee_status()` 新增对照到期真实收盘价计算的 `accuracy_pk`（真实命中率 / 买入胜率 / 平均收益）；
  - `src/cs_quant/monthly_ai_trainer.py`：诊断摘要拼入 `real_desk` 实盘摘要与 `optimizer_history.jsonl` 历史记录；`apply_monthly_proposal()` / `rollback_monthly_proposal()` 同步更新并备份托管账户 `buy_threshold` / `take_profit_pct` / `stop_loss_pct`；支持 Webhook 自动推送月度报告；
  - `web/assets/js/ai_committee.js`：`AI 趋势` 单元格支持点击直达 `单品分析` 查看叠加曲线。

---

## [1.39.0] - 2026-12-27

### 核心量化模型深度升级：全市场横截面 Panel GBDT 引擎（真 LightGBM · XGBoost · CatBoost）
- **升级工业级 GBDT 依赖**（`requirements.txt`、`Dockerfile` 增加 `libgomp1`）：接入真实 **`lightgbm`**、**`xgboost`**、**`catboost`**，替代原有手写单层决策树桩代理；缺失时自动优雅回退至 `sklearn HistGradientBoosting`。
- **新建全市场横截面多因子引擎（`src/cs_quant/panel_ml.py`）**：
  - 将全部真实标的日线（701 品 × 365 天）拼接为统一横截面面板（**45 维严格因果因子**：多周期动量/均线偏离/回撤分位/RSI/Z-Score、威科夫微观 CLV/影线/收敛、真实小时线订单流、当日横截面大盘/板块相对强弱与百分位排名）；
  - 预测目标对齐真实交易：**横截面超额收益** + **二分类涨跌概率** + **T+7 三重障碍胜率（Triple-Barrier）** + **LightGBM 分位数回归（P10 / P50 / P90）**；
  - 严格 **Purged Walk-Forward**（强制隔离带 = 预测周期）样本外 PK，诚实输出 **Rank IC / ICIR / AUC / Brier / Top-20 扣费净收益（BUFF 2.5%）/ 超额 Alpha / 三重障碍胜率**。
- **接口与前端接入**：
  - 新增 `GET /api/panel-ml/status`、`GET /api/panel-ml/predict`、`POST /api/panel-ml/benchmark`；
  - **`模型对比`** 页新增「全市场 Panel GBDT 样本外基准 PK」排行榜与一键评估按钮；
  - **`行情 → 单品分析`** 图表工具条新增 **`P10/50/90`** 非对称情景带按钮与各模型投票分解条。

---

## [1.38.0] - 2026-12-27

### 多 AI 投研委员会全面接入（托管/实盘/雷达/买入榜 + 月度自动训练进化）
- **新增多 AI 联合投研委员会（`src/cs_quant/ai_committee.py`）**：
  - 支持统一设置持久化（`autopilot_enabled/mode`、`realdesk_enabled/mode`、`profile_ids`、`monthly_auto_apply`），提供三种协同模式：**`仅附带建议`**（默认最稳妥）、**`联合投票把关`**（≥50% AI 看空警示）、**`联合把关 + AI 补充选品提名`**；
  - 批量预测接口（`POST /api/ai-committee/predict-batch`）带 **6 小时磁盘缓存**与全量意见归档（`data/ai_committee_opinions.jsonl`），未配置 AI 或超时时自动优雅降级，绝不阻塞本地量化执行。
- **`AI 托管（模拟账户）` 与 `实盘账本` 接入多 AI 联合意见开关**：
  - 在两个页面顶部均新增 **`🤖 多 AI 联合意见`** 独立开关与模式下拉框；
  - 模拟托管每小时决策日志附带多 AI 投票胶囊与风险警示（`ai_committee` 字段落盘）；实盘账本仅在建议单上附加 AI 意见与看空提示，绝不自动操作真实平台资金。
- **`买入榜` 与 `选品雷达` 接入多 AI 趋势与迷你曲线**：
  - 新增 **`✦ AI 预测 Top 10`** 按钮与 **`AI 趋势`** 列（内嵌 SVG 迷你预测折线 + 涨跌结论 + 多模型投票比例）。
- **新增月度多 AI 协助训练引擎（`src/cs_quant/monthly_ai_trainer.py`）**：
  - 与现有 14 天贝叶斯数学优化协同，每 **30 天**（`auto_sync.py` 自动调度）汇总近 30 天权重、模拟账户归因与委员会记录，调用多 AI 提交**严格白名单数值调参提案**（`direction_weights {lr/hgb/et}` 单月步长 ≤ ±0.15、`buy_threshold`、`take_profit_pct`、`stop_loss_pct`、`consensus_blend_alpha`）；
  - 所有提案须通过 **T+7 严格因果样本外回测体检闸门**（净收益不降且回撤恶化 ≤ 1%），支持手动「立即跑一次月度诊断」、一键应用与一键回滚，并在 **`误差复盘`** 页新增管理面板。

---

## [1.37.0] - 2026-12-26

### 精简 `AI 设置` + 支持多 AI 大模型并发预测与对比曲线
- **精简 `AI 设置` 页面**：
  - 移除重复的「AI 大模型二次复核」文字旧卡片及早期遗留的「vn.py 事件引擎回放」卡片；
  - 保留清爽的 **「AI 大模型服务商管理」** 单卡片，并在顶栏右上 **`系统 ▾`** 内新增 **`AI 模型`** 快捷入口（与 `API 密钥` 并排）。
- **多 AI 大模型并发预测（`行情 → 单品分析`）**：
  - 后端新增 `get_llm_runtime_by_id` / `get_llm_runtimes_by_ids`（`llm_providers.py`）与 `gpt_forecast_item_multi`（`gpt_forecast.py`，`ThreadPoolExecutor` 并发调用 + 自动计算多模型均值共识曲线与投票结论，单模型失败不影响其余）；`/api/gpt-forecast` 新增可选 `profile_ids=` 参数（完全向后兼容）；
  - 前端 `✦ AI 预测` 左侧升级为多选弹窗 **`AI 模型 (K/N) ▾`**（支持勾选任意多个已配置模型、全选、快捷跳转配置）；
  - 价格图支持同屏叠加**多条不同颜色的 AI 预测虚线 + `均值共识` 曲线**及末端标签；
  - 研判卡片新增 **`#aiRepTabs` 模型切换页签**（均值共识 / 各模型独立走向、主力态度与购买建议）及失败模型提示。

---

## [1.36.5] - 2026-12-26

### 新增已配置 AI 大模型切换下拉框
- 在 **`行情 → 单品分析`**（`✦ AI 预测` 按钮左侧）与 **`更多 ▾ → AI 设置`** 内同步新增 **`[data-sync-llm-profile]`** 模型切换下拉框（`#aiModelQuickSelect` / `#aiSettingsModelSelect`）；
- 显示全部已配置的服务商与具体模型名（`服务商 · 模型名`），切换即调用 `/api/llm/profiles/activate` 实时生效；末尾提供 `＋ 配置 / 管理模型...` 快捷入口；
- 同步优化切换胶囊标签（`服务商 · 模型名`）。

---

## [1.36.4] - 2026-12-26

### 页面内联参数补齐与双向同步
- 保持顶部单行 `56px` 导航栏极简不变，将 `预测周期` 与 `平台费率` 同步控件补齐至实际依赖它们的页面内：
  - **`买入榜`**：补齐 `预测周期` + `平台费率`，切换后即时刷新榜单；
  - **`策略回测`**：补齐 `回测周期` + `平台费率`；
  - **`模拟盘`**：补齐 `平台费率`（用于下单与重置账户手续费口径）。
- 通过 `data-sync-horizon` / `data-sync-platform` 与 `行情 → 单品分析` 保持双向实时同步，切换任意一处全局一致且不破坏原有接口。

---

## [1.36.3] - 2026-12-26

### 选品雷达分页处理
- 新增可复用分页组件（`.table-pager`），为 **`选品雷达`** 结果列表增加客户端分页（默认 `20 条/页`，支持切换 `20 / 50 / 100 条/页`、`首页 / 上一页 / 页码 / 下一页 / 末页` 与当前范围提示），避免一次性渲染数百行造成长滚动。

---

## [1.36.2] - 2026-12-26

### 顶栏极简化（饰品搜索下沉至 `行情` 页面内）
- 将全局饰品全库搜索框（`#itemSearch` + `#catalogSearchBtn` + `#catalogPopover`）从顶部导航栏移至 **`行情` 子页签栏右侧**，在 `市场大盘 / 单品分析 / 比价套利` 内随时可用且完整显示占位文字 `搜索饰品（回车全库 45,907）`；
- 搜索结果弹窗改为右对齐（`.catalog-popover-right`），避免右侧溢出；顶部导航栏更清爽通透，不再干扰 `AI 托管 / 模拟盘 / 实盘账本` 等页面。

---

## [1.36.1] - 2026-12-26

### 顶栏右侧版本区重构
- 将「当前版本」「检查更新 / 立即更新」「GitHub 仓库链接」从 `系统 ▾` 下拉框移至顶栏最右侧常驻显示；
- 合并「检查更新」与「立即更新」为单个智能按钮 **`检查版本与更新`**（未检测到更新时点击检查；检测到新版本后自动高亮切换为 **`立即更新 vX.Y.Z`**）；
- GitHub 仓库跳转键改用官方猫型 Octocat 矢量图标，并在右侧并排显示当前平台版本号（如 **`v1.36.1`**）。

---

## [1.36.0] - 2026-12-26

### 结构性瘦身与模块化重构（清理冗余体积约 682 MB，零功能回退）
- **清理无用体积与一次性脚本**：
  - 删除未使用的 `external_projects/vnpy/`（释放 **`681.64 MB`** / 313 个文件）及临时 `data/sim_*.csv`、`data/steamdt_base_probe.json`；
  - 将 12 个一次性研究脚本归档至 `scripts/research/`，保持 `scripts/` 根目录清爽。
- **纯 Python `vnpy_bridge` 轻量兼容层与接口去重**：
  - `src/cs_quant/vnpy_bridge.py`：在未安装 `vnpy` 外部包时提供零依赖轻量数据结构兼容，启动与测试不再依赖 682MB 第三方源码；
  - `src/cs_quant/api_server.py`：`/api/items/names` 复用 `_load_grouped_data_cached`，`/api/market/horizon-comparison`（及启动预热）优先使用真实行情 `steamdt_real_prices.csv`。
- **前后端核心大文件模块化拆分（100% 兼容原有符号与事件）**：
  - `src/cs_quant/ai_autopilot.py`（`4,089` → **`2,266` 行**）：拆出 `src/cs_quant/autopilot/{config,planning,scoring,accounting}.py`；
  - `web/assets/app.js`（`5,268` → **`2,528` 行**）：拆出 `web/assets/js/{charts,forecast,autopilot,realdesk}.js`，按依赖顺序加载并统一 `?v=1.36.0` 版本号。
- **桌面端单行 `56px` 顶栏与归因表宽屏修复**：
  - 修复 `@media` 断点（`1360px → 1080px`）并刷新静态缓存版本号，确保 `1280×800` 下顶栏严格保持单行 **`56px`**；
  - `AI 托管 → 持仓与日志` 中的「单饰品盈亏归因排行」调整为全宽卡片，消除窄列横向滚动条；
  - 修复 `更多 ▾` 下拉菜单二次点击收起/误跳回总览，以及 `AI 托管` 子页签高亮联动（`switchAutopilotSubtab`）。

---

## [1.35.0] - 2026-12-26

### 界面精简（彻底移除全局第二行工具条，全站单栏顶部导航）
- **移除全局 `.ticker-strip` 第二栏**：释放全站 `+50~80px` 垂直首屏视野，达到 SkinPan 极简单行顶栏体验。
- **单品分析控件归位**：`饰品下拉` / `周期` / `平台` / `模型(6)` / `实时` / `分析` 移入 `行情 → 单品分析` 子页签内专属工具条，不再出现在市场大盘、买入榜、AI 托管等无关页面。
- **系统状态与 API 密钥统一收进顶栏右上 `系统 ▾`**：`真实标的池`、`分析状态`、`API 密钥`、`数据来源`、`费率规则`、`模型校准`、`当前版本`、`检查更新`、`立即更新`、`GitHub` 全部整合到一处。

---

## [1.34.0] - 2026-12-26

### 界面整理（告别长页面垂直堆叠，按子页签清晰分层）
- **`行情` 拆分为 3 个清爽子页签**（`web/index.html`、`web/assets/styles.css`、`web/assets/app.js`）：
  - **`市场大盘`**（默认首页）：仅展示 `CS2 大盘指数` + `一级板块强弱` + `五大榜单 Top 10`，一屏清爽直观；
  - **`单品分析`**：4 张核心 KPI + 预测曲线 + `AI 预测` + 模型排名（点击「分析」或任意榜单饰品自动切到本页）；
  - **`比价套利`**：`跨平台比价` + `套利机会` 独立大空间展示。
- **`AI 托管` 拆分为 4 个清爽子页签**：`账户概览` / `持仓与日志` / `资金与策略` / `监控与台账`，彻底告别 11 个模块上下硬堆。
- **`买入榜` 紧凑排版**：收紧单元格边距并允许最右列 `主驱动理由` 换行，解决 `1280px` 宽屏下右侧轻微裁切。

---

## [1.33.0] - 2026-12-26

### 界面重设计（参考 SkinPan 精简导航、暖橙视觉体系与直白按钮文案）
- **导航栏瘦身（11 项 → 6 项主入口 +「更多 ▾」下拉）**（`web/index.html`、`web/assets/app.js`）：主导航精简为 `行情` / `买入榜` / `选品雷达` / `AI 托管` / `模拟盘` / `实盘账本`，采用 SkinPan 风格 `2px` 底部激活下划线；`主力资金`、`模型对比`、`策略回测`、`误差复盘`、`AI 设置` 收纳进 `更多 ▾`。
- **顶栏与工具条降噪**：搜索框移至顶栏右侧，中/英文切换与浅/深主题收进统一胶囊；版本检查、数据源、费率口径与闭环校准收进右侧 `系统 ▾` 弹窗，释放首屏视野。
- **SkinPan 暖橙视觉系统**（`web/assets/styles.css`）：收敛主色为暖橙 `#ea580c`，统一暗色（黑曜石 `#0b0d10`）与浅色（纯净白 `#ffffff` + 暖桃顶光渐变）层次、圆角与发丝边框。
- **全站按钮文案口语化精简**：如 `运行分析 → 分析`、`刷新全量排行 → 刷新榜单`、`执行今日 AI 调仓 → 立即决策`、`按最新行情盯市 → 更新净值`、`从今日新建空账户 → 重置账户`、`生成今日交易指令单 → 生成指令`、`扫描聚焦标的池 → 开始扫描`、`搜全库 → 搜索`、`SteamDT 密钥 → API 密钥`。

---

## [1.32.0] - 2026-12-26

### 性能优化（`买入排行` 毫秒级秒开 + 落盘缓存 + 筛选复用打分）
- **模型打分复用 + 30 分钟内存/落盘双缓存**（`src/cs_quant/buy_ranking.py`）：新增 `_REAL_SCORES_CACHE` 复用同日同周期全市场模型打分（切换聚焦池/平台/条数不再重训 701 品模型，由 `15.7s` 降至 **`15ms`**）；新增 `data/.buy_ranking_cache.json` 落盘缓存（重启服务后依然秒开，且随最新日期/池规模变化自动失效）；`build_horizon_comparison()` 复用 `_load_grouped_data_cached` 并缓存 30 分钟（`2.28s → 2ms`）。
- **后台预热 + 前端解耦渲染**（`src/cs_quant/api_server.py`、`web/assets/app.js`）：启动预热线程自动预热 `horizon=14/7` 买入排行与周期对比表；前端 `runBuyRanking()` 不再等待 `horizon-comparison`，排行表返回即刻渲染。

---

## [1.31.0] - 2026-12-26

### 修复（内置 700 品官方中文字典，彻底解决新服务器英文/残缺饰品名问题）
- **随仓库内置 `src/cs_quant/core_zh_names.json`（700/700 官方中文名，61KB，零密钥零行情）**：此前 `data/steamdt_base_items.json` 因体积 41MB 未入库，导致全新部署的服务器在拉取目录完成前没有任何英→中映射。现启动即毫秒级加载内置 700 品官方中文字典，并在 `steamdt_base_items.json` 到位后自动叠加扩充至 4.5 万品。
- **兼容历史残留残缺 slug 名中文显示**（`src/cs_quant/real_data.py`）：新增 `_get_space_slug_zh_map()` 兜底，即便历史日志/榜单中残留 `AK-47 Fire Serpent Field-Tested`、`Blueberries Buckshot NSWC SEAL` 等无 `|`/`()` 名称，也能自动准确显示官方中文名。

---

## [1.30.1] - 2026-12-26

### 修复（全站请求瞬断自动重试与友好中文提示）
- **修复 `fetchJson()` 无重试导致重启/闪断期间页面直接报英文 `计算失败: Failed to fetch`**（`web/assets/app.js`）：遇到瞬时网络错误自动间隔 900ms 重试 1 次；仍失败时统一展示友好中文提示「连接中断或服务正在重启，请稍候点击刷新重试」。

---

## [1.30.0] - 2026-12-26

### 交易机制升级（AI 托管实时模式改为「昨日日线出信号 → 当下真实市价即时成交 + 严格 T+7」）
- **双模式严格隔离**（`src/cs_quant/ai_autopilot.py`）：
  - **实时托管默认 `execution_mode="live_instant"`**：模型决策严格仅使用**已走完的前一日及更早日线（`r.date < as_of`）**（杜绝偷看今日未收盘价）；产生买/卖信号后**立刻按当下最新真实市价成交**（`exec_price_basis="live_quote_from_prior_close_signal"`），买入记录严格满足 `signal_date < entry_date` 且 `unlock_date = entry_date + 7d`（T+7 锁定期间严禁卖出）；
  - **历史回测 / `execution_mode="next_bar_close"`**：100% 保留原有 `T+1` 次日收盘价撮合规则，避免历史回测同 bar 虚增收益。
- **平滑过渡旧版挂单**：实时托管遇到旧版 `next_bar_close` 遗留的未到期 `pending_buys` 时自动释放预留资金并基于已完成昨日日线按实时价即时建仓。
- **回归测试**：新增 `test_live_instant_uses_prior_close_signal_and_strict_t7` 验证零前视、即时成交与严格 T+7。

---

## [1.29.0] - 2026-12-26

### 新增功能（AI 托管每 1 小时自动决策与完整决策日志）
- **后台每 1 小时自动执行一次 AI 决策并撰写完整记录**（`src/cs_quant/ai_autopilot.py`、`src/cs_quant/auto_sync.py`）：
  - `auto_sync.py` 在 30 分钟行情同步循环内按整点小时槽位 `last_hourly_decision_slot`（`YYYY-MM-DD HH:00`）自动触发 `step_autopilot_live(trigger_source="hourly_auto")`，确保每小时严格执行一次重评且同小时不重复；
  - 每次决策记录包含：整点时段、决策类型（`挂买计划` / `挂卖计划` / `成交执行` / `持仓观察` / `空仓观望` / `风控熔断`）、触发来源、权益/现金/仓位、持仓与 T+7 锁定笔数、Top 3 候选信号（`P(UP)` 与扣成本净预期）及完整中文理由；
  - 账户内存滚动保留最近 168 条（7 天 × 24 小时），并全量追加归档至 `data/ai_hourly_decisions.jsonl`（供后期复盘与模型训练，已加入 `.gitignore`）。
- **前端界面升级**（`web/index.html`、`web/assets/app.js`）：原「AI 每日自动调仓决策日志」升级为「**AI 每小时自动决策日志**」，显示整点时间、触发来源徽章与决策类型标签。

---

## [1.28.0] - 2026-12-26

### 性能优化（消除重复校准折 + 启动全模型预热 + 前端防超时重试）
- **复用回测折残差完成 Split Conformal 保形校准**（`src/cs_quant/backtest.py`、`src/cs_quant/calibration.py`、`src/cs_quant/pipeline.py`）：`fast_holdout_backtest()` 新增可选 `residual_sink`，直接将样本外残差交给 `calibrate_and_conformal_k_from_samples()`，消除全部 4 折完全重复的模型拟合（既提速 ~40%，又让校准基于更充分的回测折残差）；`SklearnHGBForecaster` 纳入 `HEAVY_MODEL_NAMES`（4 折 ≥56 样本，满足可靠性门槛）。
- **服务启动后台全链路预热**（`src/cs_quant/api_server.py`）：启动后自动异步预热 `real_data` → `market_overview` → `wyckoff_panel` → `direction_model (14d/7d)`，彻底消除首位用户点击饰品时的 20~40s 冷建模等待。
- **前端防闪断自动重试与比价卡片同步**（`web/assets/app.js`）：`runForecast()` 遇 `Failed to fetch` 自动重试一次并展示友好中文提示；切换饰品时立即更新 `#platCmpSub` 且丢弃过期响应，防止底部比价卡残留上一饰品名称。

---

## [1.27.1] - 2026-12-26

### 性能优化与修复（全站 HTTP Gzip 压缩 + 方向扫描缓存 + 根治冷启动残缺饰品名）
- **全站响应开启 Gzip 压缩 + 紧凑 JSON**（`src/cs_quant/api_server.py`）：移除 `indent=2` 冗余空白，并对 ≥1KB 的 API JSON 与静态 JS/CSS/HTML 启用 `Accept-Encoding: gzip` 传输压缩与静态内存双缓存（`?v=` 版本化静态资源支持 `max-age=86400` 强缓存），将 `/api/direction/scan`、`/api/items`、`/api/data/real-status`、`app.js` 传输体积压缩 **10×~20×**，大幅降低远程服务器公网读取延迟。
- **`/api/direction/scan` 120s 缓存与精简**（`src/cs_quant/api_server.py`）：扫描结果按 `(horizon, threshold, focus, pool_count, latest_date)` 缓存 120 秒并剔除每行重复的 `calibration` 嵌套明细，复查耗时由 `15.3s` 降至毫秒级。
- **服务启动后台预热**（`src/cs_quant/api_server.py`）：启动后自动异步预热真实数据集与大盘概览缓存，减少首个访客冷启动等待。
- **根治新服务器冷启动残缺饰品名（如 `AK-47 Asiimov Battle-Scarred`）**（`src/cs_quant/real_data.py`、`src/cs_quant/steamdt_openapi.py`）：缓存 JSON 自带 canonical `market_hash_name`；`_ensure_item_caches()` 启动即预置 `CORE_LIQUID_ITEMS` 映射且随 `steamdt_base_items.json` 更新自动重建中文名字典。

---

## [1.27.0] - 2026-12-26

### 性能优化（服务器冷同步 & 单品分析加载大幅提速）
- **SteamDT OpenAPI 持久 Keep-Alive + Gzip + 温和令牌桶限速**（`src/cs_quant/steamdt_openapi.py`）：改用线程本地持久 `HTTPSConnection` 复用连接并开启 `gzip` 压缩，消除每次请求 150~400ms 的重复 TLS 握手；新增进程级温和限速器（`STEAMDT_KLINE_RPS` 默认 `1.8 req/s ≈ 108/min`，严守官方 120 次/分限制；遇 `429`/`4005` 全局退避，绝不轮换密钥绕过限频）；新增 `O(1)` 稀有度内存字典索引 `get_base_item_rarity()`，避免反复解析 41MB 目录 JSON 并线性扫描 4.5 万条饰品。
- **`auto_sync` 并发拉取 + 优先锚点队列**（`src/cs_quant/auto_sync.py`）：日线同步改为 `ThreadPoolExecutor`（`AUTO_SYNC_WORKERS` 默认 `4`），小时线补全（单轮上限 `50→100`）与在仓刷新同样并发执行；冷启动优先同步 `AK-47 | Redline`、`AWP | Asiimov`、`Dreams & Nightmares Case` 等高流动性锚点标的，顶部进度胶囊实时显示同步速率（`品/s`）。
- **真实数据集冷启动提速 2.8×**（`src/cs_quant/real_data.py`）：为 701 个小时线微观结构文件建立落盘增量索引 `data/.hourly_micro_index.json`（冷读 `11.75s → 0.61s`，提速 **19×**）；`market.sqlite3` 移除慢速 `ROW_NUMBER()` 窗口函数改用单次扫描字典去重（`11.64s → 2.00s`，提速 **5.8×**）；并行读取未缓存日线 JSON 并跳过未变化的 `dataclass.replace()`；整体冷加载 **`17.76s → 6.30s`**（热命中 `6ms`）。
- **单品预测分析并行化与 180s LRU 缓存**（`src/cs_quant/pipeline.py`、`src/cs_quant/direction_model.py`）：缓存 `group_by_item` 结果；当日真实 K 线已就绪时跳过慢速 HTML 网页抓取并复用 6h 小时线缓存；7 个候选模型与方向概率堆叠并行执行；扩展预测缓存为 64 品 LRU（TTL `20s → 180s`，覆盖 `live=1` 与 `live=0`），并返回 `elapsed_ms` 与 `cache_hit`；方向堆叠 OOF 折并行拟合且在冷启动池小幅扩容时复用同日模型。
- **前端取消过期请求防卡死**（`web/assets/app.js`）：`runForecast()` 引入 `AbortController` 与请求序列号，快速切换饰品时立即取消旧请求且避免报错后标题停留在「正在加载分析...」，状态栏显示实测耗时/缓存命中。

---

## [1.26.4] - 2026-12-26

### 修复（SteamDT 连通性测试误报密钥无效）
- **修复 `/api/steamdt/test` 误用低配额大盘接口导致 `4005` 限频被误报为密钥无效**：实测同一密钥请求 `/open/cs2/broad/v1/index` 触发 `errorCode: 4005（当前接口请求已达到上限）`，而 `/open/cs2/v1/price/single`（60 次/分）正常返回实时报价。现改用 `price/single` 探测，并让 `steamdt_openapi.py` 正确解析 `errorCode` / `errorMsg`（不再返回 `None`），精确区分限频、鉴权失败与网络超时。

---

## [1.26.3] - 2026-12-26

### 修复（写入 SteamDT 密钥后立即唤醒后台同步）
- **修复新部署服务器写入 SteamDT 密钥后长时间停留在 `真实池 0 品` 的缺陷**：此前 `auto_sync._loop()` 在启动未检测到密钥时会直接休眠 30 分钟，且 `POST /api/steamdt/config` 与 `/config/migrate` 保存密钥后未触发后台同步。现保存/迁移密钥后立即调用 `trigger_sync_async()` 唤醒同步；未配密钥时轮询间隔由 1800 秒缩短为 30 秒；冷启动前 50 品期间每拉取 20 品即刷新面板缓存。

---

## [1.26.2] - 2026-12-26

### 修复（后台自动执行 AI 托管调仓）
- **修复服务器上 `AI 托管` 从不自动买入的问题**（`src/cs_quant/auto_sync.py`）：此前 30 分钟后台轮询仅调用 `mark_autopilot_live()`（盯市与卖出）而未调用 `step_autopilot_live()`（买入规划与 T+1 挂单成交）。现当真实标的池 `≥20` 品、未触发熔断且当日未执行调仓或存在已到期挂单时，后台会自动调用 `step_autopilot_live()` 完成 T+1 成交与新买单规划，并随即同步给 `step_paper_strategy()`。

---

## [1.26.1] - 2026-12-26

### 新增与优化（AI 托管原地保存配置 + 保守压力门槛开关）
- **原地更新持续托管配置**：新增 `update_autopilot_config()` 与 `POST /api/autopilot/config`，在 `#autopilot` 新增 **`保存配置`** 按钮与 **`保守压力门槛`** 勾选框（默认仍开启约 4.9% 防守门槛；关闭后仅要求扣真实卖出费后净预期 > 0，绝不重置现有现金/持仓/T+7 锁）。
- **升级 `⚡ 收益最大化预设`**：一键切换为 `auto_best (2.0%)`、全 701 品池、最多 25 仓位、单品上限 25%、0% 现金缓冲、置信阈值 `0.06`、关闭保守压力门槛，并支持 `step_autopilot_live(force_replan=True)` 在当日无待买挂单时重新规划 T+1 次日收盘成交挂单（严禁同 bar 成交）。

---

## [1.26.0] - 2026-12-26

### 新增（Docker 网页一键更新 · 方案二：宿主机轻量安全更新代理）
- **宿主机轻量更新代理 `deploy/host_updater.py`**：零第三方依赖、零 `docker.sock` 挂载；默认仅监听 `127.0.0.1` 或 Docker 网桥 `docker0`（默认端口 `8766`），强制校验 `HOST_UPDATER_TOKEN`（≥16 位随机密钥，`hmac.compare_digest` 恒定时间比对），只执行固定 `deploy/update.sh`，内置串行锁（`409` 防并发）与冷却期（`429` 防连点），返回 `202 Accepted` 后台重建容器。
- **一键安装脚本与 systemd 服务模板**：新增 `deploy/install_host_updater.sh` 与 `deploy/cs-quant-updater.service`；`.env.example` 与 `docker-compose.yml` 补充说明与 `host.docker.internal:host-gateway`；`.gitignore` 新增 `.host_updater.env`。
- **应用内更新器联动**（`src/cs_quant/updater.py`）：在无 `.git` / 无 `git` 的容器环境中，若配置了 `HOST_UPDATE_WEBHOOK_URL` 与 `HOST_UPDATE_WEBHOOK_TOKEN`，`check_for_updates()` 与 `apply_update()` 自动转调宿主机安全更新代理，网页点击 **`立即更新`** 即可完成拉取与容器重建（绝不回显密钥）。

---

## [1.25.0] - 2026-12-26

### 新增与完善（模拟实盘自动跟随接线 + 真实账户对账/回写前端界面）
- **模拟实盘自动跟随 AI 信号全面接线**（`paper_strategy.py` / `api_server.py` / `auto_sync.py` / `web/`）：
  - 新增 API：`POST /api/paper/auto/config`（开关自动跟随策略）与 `POST /api/paper/auto/step`（立即执行一轮自动策略并返回快照）；
  - `auto_sync.py` 每 30 分钟在自动盯市后自动触发 `step_paper_strategy(grouped=g_mtm)`（按权益比例缩放 AI 信号、T+1 收盘成交、严格校验 T+7 锁定与幂等导入）；
  - `#paper` 页面新增「自动跟随 AI 信号」控制栏、待成交挂单表以及 4 项绩效 KPI（`夏普 / PSR`、`平仓胜率 / 笔数`、`等权基准收益`、`T+7 拦截次数`）。
- **真实账户 CSV 只读对账与幂等成交回写界面**（`web/index.html` / `web/assets/app.js`）：
  - `#realdesk` 新增「平台成交 CSV 只读对账 & 幂等回写」卡片，支持 `填入表头模板`、`只读对账`、`预览导入`、`确认幂等回写` 与 `同步更新余额` 开关，完整展示匹配/差异/重复/阻断问题与预计影响。

---

## [1.24.0] - 2026-12-26

### 新增与修复（第六轮：市场广度分层校准、校准器版本化/冠军门控、真实账户成交幂等回写）
- **市场广度状态 `breadth`（`probability_calibration.py`）**：新增 `compute_market_breadth(close_by_date, dates, lookback=5)`（近 5 个交易日上涨标的占比，严格只用截至当日收盘价）与 `classify_breadth`（`<45% weak / 45~55% mid / >55% strong`）。`select_calibrator` 新增 `state_variants` 参数，每个状态维度生成独立的 `platt_{name}` 分层候选（`platt_regime` 趋势候选保留）；`apply_calibration` 支持状态字典（`{"trend": "bull", "breadth": "strong"}`），按校准器 `state_key` 取对应状态、缺失回退全局。`ai_autopilot` 与 `direction_model` 的打分输出新增 `breadth_regime / breadth`。
  - **真实数据（as_of 2026-12-26，blend，7 日，16,081 条 OOF）**：5 个候选中 `platt_breadth` 入选，holdout **Brier 0.2539 → 0.2192、ECE 0.132 → 0.076**（优于趋势分层 `platt_regime` 0.2311 / 0.115 与全局 Platt 0.2352）；分状态参数：strong a=0.05(夹紧)/b=0.48≈常数 0.62、weak a=1.06/b=-0.93、mid a=1.83/b=-0.57。2026-12-26 当日广度 0.909（strong），Top 校准 `p_up≈0.627`、`edge≈0.106` 低于 0.12 阈值 → 不会因看涨而放宽入场。
- **校准器版本化与冠军/挑战者门控 `src/cs_quant/calibration_registry.py`**：
  - 线上生效校准器（含版本、摘要、holdout 指标、候选信息）持久化到 `data/calibration_state.json`，保留最近 50 条历史；槽位键 `engine:horizon`。
  - 每次实盘重训的新候选与已持久化冠军在**同一批 OOF 日期分组 + purge holdout** 上比较 Brier：新候选更好 ≥1e-4 才晋级（`promoted`）；否则保留线上版本（`kept_persisted`）；新候选为恒等映射且旧冠军已差于原始分时降级（`demoted_to_identity`）；holdout <50 条时不做对比直接晋级。为避免全量重拟合见过 holdout 导致偏乐观，对比时使用 `select_calibrator` 返回的 fit-only `holdout_candidate`。
  - `_fit_engines_as_of(..., calibration_state_path=...)`、`step_autopilot_live(..., calibration_state_path=...)` 接入；bundle 增 `calibration_version / calibration_decision / calibration_decision_reason / calibration_holdout / calibration_candidate`，实验记录同步写入；仅在真实行情（或显式传参）启用，回测/合成测试不污染状态文件。真实数据实测：首次 `promoted (v1)`（holdout 候选 0.2192 vs 原始 0.2539），同数据重训 `kept_persisted (v2)`。
  - API `GET /api/calibration/monitor` 新增 `calibrator` 字段（当前生效版本 + 历史摘要）；前端校准监控卡片副标题展示线上校准器版本与最近一次拟合的版本/决策。
- **在线监控扩展**：实时预测台账新增 `breadth_regime` 字段；`evaluate_direction_monitor` 新增 `by_breadth`（各广度状态的冠军/原始 Brier）。
- **真实账户成交幂等回写 `src/cs_quant/broker_import.py`**（补齐 P0 执行层写侧）：
  - `import_broker_fills(csv_text, apply=False, ...)`：默认**预览**（不改账户），输出将新增成交、能匹配到已有手工记录的成交（仅补写 `external_key` 关联）、已导入成交、CSV 重复行、解析错误，以及每笔成交对余额/持仓批次/已实现盈亏/手续费的预览（含 FIFO 跨平台成本分配、卖出费缺省时按平台默认费率补算并标注 `fee_source`、T+7 提前卖出/跨平台卖出告警）；
  - `apply=True` 时在账户副本上重放并校验（平台白名单、卖出持仓是否足够、余额是否为负），全部通过才一次性原子写回并写入训练日志（`account_mode=real_desk_live`，卖出带 `label_win / net_return / exit_reason=BROKER_IMPORT_SELL`）；任一阻断问题（解析错误、重复行、`insufficient_holding`、`insufficient_balance`、`unsupported_platform`）不写入任何修改；
  - 幂等：每笔平台成交生成 `external_key`（优先 `order_id`，否则 日期|平台|动作|标的|数量|价格 的 SHA1 前缀），重复导入同一 CSV 不重复建仓/计盈亏；`update_balances=False` 时按「存量持仓」口径把买入成本计入 `total_deposited` 而不动现金余额。
  - API：`POST /api/real-desk/broker-import`（写接口鉴权沿用 `check_write_access`），body `{"csv": "...", "apply": false, "update_balances": true, "allow_negative_balance": false, "allow_duplicates": false}`；应用成功时返回最新 `desk` 快照。
- **测试**：新增 `tests/test_v124_governance.py`（9 项：广度计算严格因果与分级、状态字典校准/回退、广度候选择优、校准器晋级/保留/降级与历史、实盘面板校准器持久化与 kept_persisted、成交导入预览/应用/幂等/关联已有手工记录、阻断条件（持仓/余额/重复/解析错误）、默认费率与跨平台标记、监控 `by_breadth`）；全量 `pytest` **295 passed + 49 subtests**；`node --check web/assets/app.js` 通过。
- **文档**：新增 `docs/第六轮_广度校准与成交回写_v1.24.0.md`。
- **上线前审查修复**：
  - `.gitignore` 补齐 `data/calibration_state.json`、`data/direction_predictions.jsonl`、`data/model_experiments.jsonl`、`data/*.sqlite3*` 与 `data/*.serve.lock`；
  - `broker_import._import_plan` 按 `(date, BUY优先于SELL, row)` 正序重放，修复倒序导出 CSV 误报 `insufficient_holding` 的问题（已补回归单测）；
  - `collector/__main__.py` 热名单补入 `pending_sells`；
  - `training_manifest.py` 与 `#tracker` 标题升级为 **11 大数据源留存总览**（新增方向概率台账、实验日志、校准器状态与 SQLite PIT 主库）；
  - 提前纳入的 `paper_strategy.py`（v1.25.0 模拟实盘自动跟随核心）已补写 `tests/test_paper_strategy.py` 并通过（后续再补齐 API/前端/后台调度接线）。

---

## [1.23.0] - 2026-12-26

### 新增与修复（第五轮：挂单深度容量约束、状态分层概率校准、在线校准监控/实验记录、采集进程锁）
- **挂单深度容量约束 `src/cs_quant/capacity.py`**：按平台报价 `sell_count / bidding_count` 计算可承载最大件数 `max_qty = floor(min(买入平台挂单深度, 最厚卖出平台挂单深度) × participation_rate)`，附 `depth_notional / bid_depth / liquidity_grade / quote_age_minutes / stale / reasons`。`_plan_diversified_buys` 新增 `capacity_map`：容量不足最小下单额的候选直接剔除，分配阶段件数截断到 `max_qty`（无报价的标的视为未知、不约束）。`AutopilotConfig` 新增 `capacity_check=true`、`max_liquidity_participation=0.15`（API 白名单已加）；`step_autopilot_live` 用最新平台报价（`auto_best` 用刚拉取的 batch，其余读缓存）构建容量图，挂单/分析记录 `max_qty / capacity`，容量拦截写入决策日志。
- **状态分层概率校准**（`probability_calibration.py` / `ai_autopilot.py` / `direction_model.py`）：
  - 新增市场状态 `bull / side / bear`（20 日等权市场累计对数收益 ±3% 阈值）与 `compute_market_regimes / market_regime_at`；`_prepare_panel_data` 输出 `mkt_daily`，打分结果新增 `regime`。
  - 校准证据改为**滚动时间外样本（walk-forward OOF）**：方向集成模型按扩展窗口多折训练（真实数据 8~9 折、16,081 条 OOF 样本、覆盖 2026-06~12 的 bull/side/bear），验证折做 purge（验证起始日 ≥ 训练最后标签结束日）；最终生产模型用全部截至 `as_of` 的样本重训。小样本（<400 条）仍退回 80/20 留出。
  - `select_calibrator` 支持 `dates / regimes / label_end_dates`：按日期分组切分 + purge（不把同一天横截面拆到两边），候选包括 `platt / isotonic / platt_decay（时间衰减）/ platt_regime（按状态分层，样本不足回退全局）`；`fit_platt` 增加单调约束（斜率 < 0.05 时夹到 0.05 并按该状态基准率重算截距，禁止校准把排序反过来）。
  - **真实数据结果（as_of 2026-12-26，blend，7 日）**：`platt_regime` 通过闸门，holdout Brier **0.2539 → 0.2311**、ECE 0.132 → 0.115（`split_method=date_purged`）；`platt_regime` bull 斜率被夹到 0.05（状态内原始分几乎无区分度，退化为该状态基准率）、bear a=0.98/b=-0.74、side a=0.12/b=-0.84。回测窗口内各调仓日（09-28 / 10-26 / 11-23 / 12-21）校准均被采纳（Brier 改善 0.03~0.06），把原始分 0.56~0.60 的“看涨”在熊市/震荡状态下校准为 0.31~0.41，`edge` 归零 → 默认 90 天回测仍 0 成交（收益 0.00%，基准 −2.92%）。
- **在线校准监控 / 冠军-挑战者 / 实验记录 `src/cs_quant/model_monitor.py`**：
  - `direction_predictions.jsonl`：每次实盘 step 记录**全横截面**概率（`p_up / p_up_raw / p_lr / p_hgb / p_et / edge / exp_ret / method / regime / anchor`），去重键 `(as_of,item,horizon,engine,source)`，按 `retention_days=180` 清理。
  - `evaluate_direction_monitor`：到期结果 = 实际收盘(as_of+horizon) > 锚定收盘(as_of)；输出 `brier_champion / brier_raw / ece_champion / ece_raw / calibration_gap / calibration_slope / brier_skill_score / models[] / reliability 分箱 / by_regime / weekly_drift`；冠军 vs `raw / lr / hgb / et / climatology` 做配对 Brier 差 + 配对 t 检验（正态近似），仅当 `n≥200 且 p<0.05` 且有挑战者更优时给出 `promotion.action="review_recalibration"`，否则 `keep_champion`。
  - `model_experiments.jsonl`：每次实盘拟合追加一条（`as_of / engine / horizon / regime / train_samples / calibration_samples / calibration_source / oof_folds / calibration 摘要 / scored_items / top_edge`），同 `(as_of,engine,horizon)` 去重。
  - API：`GET /api/calibration/monitor?window_days=90&limit=12`；前端 AI 托管新增「概率校准监控（在线 Brier / ECE · 冠军-挑战者）」卡片（KPI + 各概率来源对比表 + 说明）。
- **采集器进程锁**：`collector/scheduler.py` 新增跨平台 `acquire_process_lock / release_process_lock`（Windows `msvcrt.locking` / POSIX `fcntl.flock`），`serve(..., lock_path=...)` 启动前取锁、退出释放；CLI `serve` 默认锁文件 `<db>.serve.lock`（`--no-lock` 仅调试），已有进程持锁时报错退出，避免两个常驻进程各自按预算表计数导致超发。
- **测试**：新增 `tests/test_capacity_governance.py`（12 项：容量公式/阈值/容量图、买入计划截断与剔除、状态划分与分层校准/单调约束、walk-forward 校准字段、实时台账去重与到期评估、冠军-挑战者晋级门槛、实验去重、step 落盘与同日幂等、serve 进程锁互斥）；全量 `pytest` **286 passed + 49 subtests**；`node --check web/assets/app.js` 通过；本地只读 API 冒烟 `/api/calibration/monitor` 返回 200（无台账时优雅返回 `no_predictions_recorded`）。
- **文档**：新增 `docs/第五轮_容量与模型治理_v1.23.0.md`。

---

## [1.22.0] - 2026-12-26

### 新增与修复（第四轮：PIT 数据落地、分层采集调度器、真实账户只读对账）
- **采集调度器 `src/cs_quant/collector/scheduler.py`**：`assign_tiers`（热名单优先 → 报价活跃度 → 日线覆盖，A=200 / B=1000 / C=其余）、`run_cycle`（目录按 SteamDT 交易日 1 次 → A 层单标的报价游标轮转 → B/C 批量报价游标轮转且被预算拒绝不推进 → 日线补缺按 A→B→C 优先级）、`serve` 常驻循环（独立进程，不随 API 启动）。新增表 `instrument_tiers / collector_state`；CLI 新增 `assign-tiers / run-once / serve`，自动把 AI 托管在仓/挂单与真实账户持仓/待处理指令并入热名单。
- **修复 `items.last_seen` 口径**：`record_catalog` 改为记录目录快照日期（与 `mark_delisted` 一致），修复首次采目录后所有标的被误标下架的缺陷。
- **业务读模型接入 PIT**：`platform_compare.get_cached_platform_quotes` 优先读 `quotes_latest`（只读 `CS_QUANT_MARKET_DB` 或 `data/market.sqlite3`），JSON 缓存兜底；`real_data.load_real_kline_dataset` 在旧 JSON 数据之上叠加 PIT 日线（同日保留旧成交量/供给/微观字段仅更新 OHLC；新日期/新标的直接补充）；缓存签名包含主库与 `-wal` 的 `(mtime_ns,size)`，collector 写入后自动失效；支持仅 PIT 库无 JSON 目录运行。
- **真实账户只读对账 `src/cs_quant/execution_reconcile.py`**：解析平台成交 CSV（`date,platform,action,item_id,qty,price,fee,order_id`）→ 与账户 `fills` 贪心匹配（日期容差 ±1 天）→ 输出价格/费用差异、重复行、仅平台有/仅账户有、持仓无对应 BUY fill 的溯源问题；任一异常 `ok=False`。API 新增 `GET /api/real-desk/reconcile/template` 与 `POST /api/real-desk/reconcile`（只读，不改账户）。
- **测试**：新增 `tests/test_data_landing_and_reconcile.py`（6 项：分层、调度全链路与预算/游标、PIT 报价读取与缓存失效、PIT 日线叠加、对账干净/脏数据/超差/孤儿持仓）；全量 `pytest` **274 passed + 49 subtests**。真实 API 冒烟（临时库）：单标的日线 `rows_inserted=365`、单标的报价 `quotes_changed=5`。
- **文档**：新增 `docs/第四轮_数据落地与执行对账_v1.22.0.md`。

---

## [1.21.0] - 2026-12-26

### 新增与修复（第三轮对标顶级量化：统计稳健性、去重叠采样、组合级风控）
- **统计稳健性 `src/cs_quant/backtest_stats.py`**：新增 PSR（概率化 Sharpe）、DSR（Deflated Sharpe，按 `n_trials` 惩罚多重检验）、移动块自助法 95% CI、最小 Track Record 长度；退化序列（样本不足/无波动）一律返回 `None`。接入 `_compute_metrics` 摘要：`sharpe_psr / sharpe_dsr / dsr_trials / sharpe_ci_low / sharpe_ci_high / min_track_record_days / return_skew / return_kurtosis`；`run_autopilot_simulation(..., n_trials=10)` 支持声明试验次数。
- **训练样本去重叠 + purge/embargo**：`ai_autopilot._fit_engines_as_of` 与 `direction_model._fit_panel_classifier` 采样步长由 2 改为预测视界（3/7/14 天）；校准集要求起始日 ≥ 训练集最后标签结束日；bundle 新增 `label_stride / calibration_purged / purge_boundary / calibration_min_start`。真实 701 标的 `blend` 样本由 108,430 降为 31,071（train 24,856 + cal 5,568），消除重叠标签带来的伪独立。
- **组合级风控 `src/cs_quant/portfolio_risk.py`**：新增 `drawdown_throttle`（回撤达 `dd_throttle_start` 后线性节流新开仓）、`dated_log_returns / returns_map_for_items`（严格截断 `as_of` 防前视）、`correlation_from_dated / max_correlation`、`category_room`。`AutopilotConfig` 新增 `max_category_weight=0.35 / max_pair_correlation=0.95 / dd_throttle_start=0.50`；`_plan_diversified_buys` 支持 `risk_scale / held_category_values / corr_returns / held_corr_items`，Stage A/B/C 每次买入都校验品类剩余额度，候选过滤与 Pass1/Pass2 选择校验与持仓/已选标的相关性；模拟与实盘 `step_autopilot_live` 均已传入。新增字段加入 `/api/autopilot/*` 白名单。
- **前端**：AI 托管「Sharpe / Sortino」悬停展示 PSR、DSR、95% CI、最小样本天数；暴露栏追加 PSR。
- **测试**：新增 `tests/test_quant_controls.py`（6 项：PSR/DSR/自助法/最小 Track Record、摘要嵌入、去重叠与 purge 元数据、回撤节流与品类上限、相关性否决、as_of 截断）；全量 `pytest` **268 passed + 49 subtests**。真实数据验证见 `docs/对标顶级量化系统_第三轮_2026-12-26.md`。

---

## [1.20.0] - 2026-12-26

### 新增与修复（第二轮审计整改：卖出执行、收益口径、概率校准、PIT 采集骨架）
- **卖出侧次日成交**：`mark_autopilot_live` 与 `step_autopilot_live` 的止盈/止损/最长持有/熔断/模型卖出不再按信号当日收盘价立即成交，改为写入 `pending_sells`，仅当 `as_of > signal_date`（出现下一根真实日线）才按该日收盘价成交；与买入侧对称，成交流水新增 `signal_date` 与 `exec_price_basis="next_bar_close"`。`auto_best` 下用缓存报价卖出的乐观口径同步移除（统一按真实收盘价）。
- **挂单前端展示**：AI 托管新增「待成交挂单」表，展示待买/待卖方向、信号日、参考/现价、预算/数量、触发原因与成交时点；`/api/autopilot/account`、`/step`、`/mark` 快照均返回 `pending_sells`。
- **入金/出金不再改初始本金**：`deposit_to_autopilot` 不再修改 `config.initial_capital`，改为记录 `daily_flows` 并计入 TWR；`_compute_metrics` 用时间加权收益率（TWR）计算 `total_return / benchmark_return / max_drawdown / Sharpe / Sortino / CAGR`，`net_pnl` 扣除净外部流；等权基准随入金增持、出金按比例减持（`_adjust_bench_for_flow`）；`_attach_fee_and_cashout` 的 `cash_out_pnl/return` 改用 `capital_base = initial + net_external_flows`；摘要新增 `net_external_flows / capital_contributed / twr_index`。
- **方向概率校准**：新增 `src/cs_quant/probability_calibration.py`（Platt scaling / Isotonic regression、Brier、ECE、按时间切分 holdout 选择校准器，无改善则恒等返回）。`ai_autopilot._fit_engines_as_of` 与 `direction_model._fit_panel_classifier` 用最后 20% 时间样本作为校准集（基础模型仅用前 80% 训练）；`_score_universe` 与 `predict_direction_signal` 输出校准后的 `p_up`，并保留 `p_up_raw / calibration_method / calibration` 审计字段。
- **实时采集第一版（SQLite PIT + 令牌桶）**：新增 `src/cs_quant/collector/`：
  - `store.py`：SQLite（WAL）表 `catalog_snapshot / items / kline_daily / kline_hourly / quotes_pit / quotes_latest / coverage / api_budget / collector_runs`；日线只追加并带 `is_final` 修订历史；报价仅在价格/数量变化时追加，支持 `quotes_as_of` 任意时点回放；目录快照跟踪下架标的；`migrate_legacy_caches` 幂等迁移现有 JSON 缓存。
  - `budget.py`：按 SteamDT 官方限额 70% 的持久化分钟 + 自然日两级令牌桶（kline 84/分、price_single 42/分、price_batch 1/分、base 1/日、wear 420/分）。
  - `sources.py` / `runner.py` / `__main__.py`：官方 SteamDT 源封装、可选采集任务（catalog/daily/hourly/quotes）与 CLI（`python -m cs_quant.collector init|migrate|status|collect-*`）。**不随 API 服务自动启动**，需显式运行。
  - 用真实缓存试迁移：45,951 目录、701 个日线标的 / 252,620 行、701 个小时线标的 / 1,513,959 根、34 个报价标的 / 169 行。
- **测试**：新增 `tests/test_twr_and_calibration.py`（入金 TWR、Platt/Isotonic 降低过度自信、小样本拒用、`_score_universe` 应用校准 4 项）、`tests/test_collector.py`（预算限额与持久化、日线 PIT 追加/终值、报价仅变化追加与 as_of、小时线去重、旧缓存幂等迁移、runner 假源采集 6 项）；`test_ai_autopilot.py` 的卖出用例改为「信号日挂单 → 次日收盘成交」；全量 `pytest` **262 passed + 49 subtests**。
- **文档**：新增 `docs/第二批整改_v1.20.0.md`。

---

## [1.19.0] - 2026-12-26

### 新增（参考 SkinPan 方法论：跨平台套利路线 + T+7 保本跌幅）
- **新增 `src/cs_quant/arbitrage.py`**：逐件计算跨平台套利路线（`买入平台最低在售价 → 卖出平台最低在售价`），按平台费率扣卖出费后给出 `profit / roi`，并同时输出「场内滚存」与「提现到手」两个口径、`breakeven_sell_price`、`breakeven_drop`（T+7 保护期内卖出价可下跌而不亏损的幅度）以及基于求购价的「立即卖出」利润。
- **T+7 历史破位风险 `protection_risk`**：用该饰品真实日线统计过去 90 个交易日内「买入后 7 日窗口最低价相对买入价的最大跌幅」，对比路线保本跌幅，给出 `breach_days / breach_ratio / max_drop / p90_drop / verdict`（安全 / 偏低 / 警戒 / 高危）。
- **流动性分级 `liquidity_grade`**：挂单深度 45 + 双边求购单 20 + 近 7 日活跃时长 35 综合为 0~100 分，分高 / 中 / 低，并列出依据；默认把低流动性排在后面。
- **全池扫描 `screen_arbitrage`**：支持 `min_profit / min_roi / liquidity / buy_platforms / sell_platforms / max_age_minutes / sort_by / limit` 过滤；每条路线带报价时效（`quote_age_minutes`、`stale`）；输出中位利润/利润率、流动性分布、当前费率表（支持 `fees` 覆盖，对应 SkinPan 计算器的可改费率）。
- **API**：`GET /api/market/arbitrage`（默认扫描缓存报价，可传 `items` 批量拉取；支持上述过滤参数）与 `GET /api/market/arbitrage/item?item=...`（单件详情）。
- **前端**：`总览` 新增「跨平台套利路线（扣费后利润 · T+7 保本跌幅 · 流动性分级）」面板（11 列 + 4 个汇总 KPI），初始化与刷新比价时自动加载；静态资源版本参数更新为 `?v=1.19.0`。
- **买入排行**：`build_real_buy_ranking` 每行新增 `t7_breakeven_drop` 与 `t7_risk`（按 fee_only 成本线换算保本跌幅并做历史 7 日破位统计）。
- **`platform_compare.get_cached_platform_quotes()`**：只读返回内存/磁盘缓存的多平台报价，供套利扫描离线使用（不发起网络请求）。
- **文档**：新增 `docs/对标SkinPan_可借鉴点_2026-12-26.md`（SkinPan 评估、可借鉴/不可照搬清单、本次落地范围）。
- **测试**：新增 `tests/test_arbitrage.py`（6 项：SkinPan 示例口径数值、费率覆盖、T+7 破位统计、流动性分级、扫描过滤/排序/时效、费率表）；全量 `pytest` **252 passed + 49 subtests**。

---

## [1.18.0] - 2026-12-26

### 修复（审计整改：执行口径、成本门槛与统计证据）
- **成交价去同 bar 偏差**：`_exec_bar_price` 由「执行日 open」改为「执行日收盘价」。SteamDT 日线 `open` 实测 99.08% 等于前一日收盘（小时线日开盘 90/90 同理），旧口径等价于按信号当日收盘价成交；现在回测与成交流水统一记为 `exec_price_basis="next_bar_close"`，至少滞后一根 bar。
- **实盘托管改为「次日挂单成交」**：`step_autopilot_live` 不再用信号当日收盘价立即买入，而是生成 `pending_buys` 待成交买单，仅当行情推进到 `as_of > signal_date`（下一根真实日线）后才按新 bar 收盘价成交；挂单占用资金计入可用现金约束；熔断时自动撤单；快照新增 `pending_buys`，决策日志新增 `pending_buy_count`。
- **成本硬门槛**：`_plan_diversified_buys` 对所有 sizing mode 强制 `net_ret > 0`；新增 `AutopilotConfig.cost_stress_check`（默认开启），候选还须在「交易费 + 双边半价差 0.8% + 双边滑点 0.4%」的保守口径下净收益为正；模拟与实盘候选过滤同步生效，决策日志区分「未达阈值」与「未过成本门槛」。
- **预测台账实时/回填分家**：`record_forecast_run` 新增 `origin`（`live` / `backfill`）并纳入去重键；`backfill_ledger_from_records` 写入记录标记 `forecast_origin="backfill"`；`load_ledger` / `summarize_tracking` 支持 `origin` 过滤；旧版无标记记录按 `legacy` 处理。
- **闭环优化证据闸门**：`run_optimization_cycle` 仅允许 `origin="live"` 且单模型实时到期预测 ≥20 条的样本驱动权重/收缩/k 更新；回填台账仅用于误差展示，状态新增 `evidence_status`、`live_matured_forecasts`、`all_matured_forecasts`；`MIN_MATURED_FOR_ADAPT` 8→20、`MIN_JOURNAL_TRADES_FOR_ADAPT` 20→40；方向权重学习新增验证集 ≥8 笔与 Brier 改善 ≥0.002 的双重门槛。
- **统计口径修正**：`summarize_tracking` 的 `edge_t_stat` 改为按 `as_of_date` 聚类（同一信号日的横截面多标的/相邻切点不得冒充独立样本），旧算法保留为 `edge_t_stat_naive`，新增 `independent_dates`。
- **停更标的剔除**：`market_boards.compute_all_boards`、`buy_ranking.build_real_buy_ranking`、`/api/direction/scan` 不再纳入最后日期早于最新交易日的标的。
- **安全**：`requirements.txt` 增加 `cryptography>=42.0`（避免容器内 AES-256-GCM 静默降级为自研 HMAC-CTR）；`llm_providers._save_raw` 落盘后设置 `chmod 600`。
- **测试**：新增 `tests/test_audit_fixes.py`（成交价、成本门槛、次日挂单成交、台账来源分离与证据闸门、停更标剔除 5 项回归）；全量 `pytest` **246 passed + 49 subtests**。
- **实测效果**：在 2026-09-28~12-26 真实数据 90 天窗口、原实盘模拟配置下，旧版回测 −18.42%（基准 −2.92%）；整改后同一配置在高置信阈值下**全部止步于成本门槛，0 成交、0.00% 收益**（基准 −2.92%），系统不再在证据不足时强行交易。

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
