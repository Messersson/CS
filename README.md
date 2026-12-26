# CS 饰品交易量化预测系统

一个可本地运行的 CS2 / Steam 饰品行情量化预测 MVP，包含行情样例数据、SteamDT 实时快照接入、特征工程、主流预测模型、滚动回测、主力布局研判、预测 API 和可视化交易面板。

> **重要：本系统会主动告诉你「现在不该交易」。**
> 在随机漫步型行情上，绝大多数时序模型都跑不赢「明天等于今天」；再加上饰品约 2.5% 手续费与滑点构成的 **4.9% 往返成本**，绝大多数看似为正的预测其实是亏的。
> 系统的设计目标不是「多给信号」，而是**只在扣完成本、且样本外确实跑赢随机漫步时才允许给出方向性结论**。

## 执行与成本口径（v1.18.0 起，务必先读）

- **成交价**：回测与实盘托管的买入信号都在 t 日收盘后生成，成交必须落在 **t+1 日收盘价**（`exec_price_basis="next_bar_close"`）。不再使用 `open`：SteamDT 日线 `open` 实测 99.08% 等于前一日收盘（小时线日开盘 90/90 同理），用它等价于按信号当日收盘价成交（同 bar 偏差）。
- **实盘托管挂单（买卖双向）**：`POST /api/autopilot/step` 首次调用只生成 `pending_buys`（待成交买单），要等行情推进到下一根真实日线后再次 step 才按新收盘价成交；卖出侧（止盈/止损/最长持有/熔断/模型卖出）自 v1.20.0 起同样只写入 `pending_sells`，次日再按新 bar 收盘价成交。熔断触发时自动撤单；挂单占用资金计入现金约束；快照、决策日志与「AI 托管 → 待成交挂单」表格会显示待成交数量与触发原因。
- **成本硬门槛**：所有仓位模式都要求扣当前成本后 `net_ret > 0`；默认 `cost_stress_check=true`，候选还必须在「手续费 + 双边半价差 0.8% + 双边滑点 0.4%」的保守口径下净收益为正（BUFF 即约 4.9% 往返）。通不过就观望，并在决策日志说明「未过成本门槛」。如只想按 `fee_only` 口径做研究，可在 `/api/autopilot/simulate` 传 `cost_stress_check=false`（会明显放宽门槛，不应作为实盘依据）。
- **闭环优化只吃实时前瞻样本**：`record_forecast_run(origin="live")` 才是证据；`backfill_ledger_from_records` 写入的记录标记 `backfill`，只用于误差展示。单模型实时到期样本不足 20 条时，`run_optimization_cycle` 返回 `evidence_status="insufficient_live_evidence"` 并保留上一版参数；旧版无 `origin` 的记录按 `legacy` 处理。
- **统计口径**：误差追踪的 `edge_t_stat` 按 `as_of_date` 聚类计算（旧算法保留为 `edge_t_stat_naive`，并给出 `independent_dates`），同日横截面多标的与相邻切点不再冒充独立样本。
- **停更标的**：最后日期不是最新交易日的标的不会进入五大榜单、买入排行与方向扫描。

## 收益口径、概率校准与实时采集骨架（v1.20.0 起）

- **入金/出金是外部资金流**：`deposit_to_autopilot` / `withdraw_from_autopilot` 不再修改 `initial_capital`，而是写入账户 `daily_flows` 并让等权基准同步增减（`_adjust_bench_for_flow`）。`summary.total_return`、`benchmark_return`、`max_drawdown`、`Sharpe/Sortino/CAGR` 均为**时间加权（TWR）口径**，`net_pnl = final_equity − initial_capital − net_external_flows`；`cash_out_pnl/return` 以 `capital_base = initial_capital + net_external_flows` 为基数；新增字段 `net_external_flows / capital_contributed / twr_index`。无资金流账户的数值与旧口径完全一致。
- **方向概率校准**：`src/cs_quant/probability_calibration.py` 实现 Platt scaling 与 Isotonic regression，用 Brier / ECE 评估，按时间切分 60% 拟合 / 40% 校验，只有校验集 Brier 确实改善才启用（否则 `method="none"`）。`ai_autopilot` 与 `direction_model` 均把最后 20% 时间样本留作校准集（基础模型只用前 80% 训练），输出附 `p_up_raw / calibration_method / calibration{brier_raw,brier_cal,ece_raw,ece_cal,n}` 供审计；只有当 `calibration_method` 为 `platt`/`isotonic` 时 `p_up` 才是校准概率。**当时真实数据实测**：校准集内部出现显著状态切换（拟合段上涨占比 26.7% vs 最近校验段 68.8%），Platt/Isotonic 的 holdout Brier 0.419 远差于原始 0.260，闸门返回 `none` 并保留原始分（详见 `docs/第二批整改_v1.20.0.md` §3）。**v1.23.0 起已升级为滚动时间外样本 + 市场状态分层校准，真实数据上 `platt_regime` 通过闸门（Brier 0.2539→0.2311），见下文「容量约束、状态分层校准与模型治理」**。前端「托管观望列表」`P=` 悬停可见原始分、校准方法与市场状态。
- **实时采集第一版（SQLite PIT）**：新增独立采集包 `src/cs_quant/collector/`，**不随 API 服务自动启动**，需显式运行：

```powershell
$env:PYTHONPATH="src"
python -m cs_quant.collector init
python -m cs_quant.collector migrate    # 幂等迁入现有 JSON 缓存：45,951 目录 / 701 日线标的 / 1,513,959 小时线
python -m cs_quant.collector status
python -m cs_quant.collector collect-daily --limit 200
python -m cs_quant.collector collect-quotes --items "AK-47 | Redline (Field-Tested)" --mode single
```

  - 数据库默认 `data/market.sqlite3`（WAL）；表：`catalog_snapshot / items / kline_daily / kline_hourly / quotes_pit / quotes_latest / coverage / api_budget / collector_runs`。
  - 日线只追加并带 `is_final`（严格早于 UTC+8 当日才为终值）；报价仅在价格/数量变化时追加 `quotes_pit` 并更新 `quotes_latest`，支持 `quotes_as_of(...)` 任意时点回放；目录快照记录下架标的（`mark_delisted`），为后续修复幸存者偏差打底。
  - 令牌桶按官方限额约 70% 设置：kline 84/分、price_single 42/分、price_batch 1/分、base 1/日、wear 420/分；持久化在 `api_budget`，重启不丢，超限返回 `retry_after`。
  - 完整方案与分层预算见 `docs/全量实时数据采集方案_2026-12-26.md`；本轮只完成骨架/存储/预算/迁移，常驻调度器（A 层 5 分钟 / B 层 30 分钟 / C 层 24 小时）与业务读模型切换留待下一轮。

## 统计稳健性与组合级风控（v1.21.0 起）

- **统计显著性**：新增 `src/cs_quant/backtest_stats.py`。回测/托管摘要新增 `sharpe_psr`（真实 Sharpe>0 的概率）、`sharpe_dsr`（按 `dsr_trials` 次试验惩罚后的概率）、`sharpe_ci_low / sharpe_ci_high`（移动块自助法 95% CI）、`min_track_record_days`（达到 95% 置信所需最少样本）、`return_skew / return_kurtosis`。`run_autopilot_simulation(cfg, n_trials=10)` 可声明为得到该配置尝试过的参数/模型数；`n_trials=1` 时 DSR 退化为 PSR。样本不足或无波动时这些字段为 `None`（不伪造显著性）。前端 Sharpe/Sortino 悬停可看完整统计。
- **训练样本去重叠 + purge**：`ai_autopilot._fit_engines_as_of` 与 `direction_model._fit_panel_classifier` 的采样步长由 2 改为预测视界（3/7/14 天），同一标的不再出现重叠标签；校准集要求起始日不早于训练集最后标签结束日。真实 701 标的 `blend` 训练样本由 108,430 降为 31,071（train 24,856 + cal 5,568），模型更保守、默认 90 天窗口仍为 0 成交。
- **组合级风控**（`src/cs_quant/portfolio_risk.py`，模拟与实盘托管均已接入）：
  - `dd_throttle_start`（默认 0.50）：回撤超过 `max_drawdown_limit × 该比例` 后，新开仓预算与单仓上限线性缩减，到熔断线降为 0；
  - `max_category_weight`（默认 0.35）：同一品类（gun/knife/glove/case/other）持仓市值占净值上限，现有持仓 + 本次分配合并计算；
  - `max_pair_correlation`（默认 0.95）：新候选与现有持仓/本次已选标的的 60 日收益相关系数超过上限即拒绝（`returns_map_for_items(..., as_of=决策日)` 严格截断，无前视；共同交易日不足 15 天视为 0）。
  - 三个新字段均可通过 `/api/autopilot/*` 配置；旧账户 JSON 缺失时自动用默认值。
- **第三轮对比报告**：`docs/对标顶级量化系统_第三轮_2026-12-26.md`（逐层对比、真实数据验证、剩余差距与下轮路线）。仍未做：PIT 数据回填与业务切换、真实执行对账 OMS、状态分层概率校准、模型治理/漂移监控。

## PIT 数据落地与执行对账（v1.22.0 起）

- **分层采集调度器**（`collector/scheduler.py`，仍是独立进程，不随 API 启动）：

```powershell
$env:PYTHONPATH="src"
python -m cs_quant.collector assign-tiers        # 热名单(托管/真实账户持仓) → 报价活跃度 → 日线覆盖；A=200/B=1000/C=其余
python -m cs_quant.collector run-once            # 单轮：目录→A层single→B/C层batch→日线补缺（受令牌桶约束）
python -m cs_quant.collector serve --interval 30 # 常驻循环，单轮异常不退出；建议夜间首次全量回填时跑
```

  - A 层用 `price/single` 游标轮转（默认每轮 20 个）；B/C 层用 `price/batch` 游标轮转（每批 100 个，1 次/分）；被预算拒绝时不推进游标；日线只补「缺少昨日终值 bar」的标的，按 A→B→C 优先级每轮默认 20 个。
  - 新增表 `instrument_tiers` 与 `collector_state`（已有库自动补建）；修复 `items.last_seen` 与 `mark_delisted` 口径不一致导致标的被误标下架的问题。
- **业务读模型接入 PIT**：
  - `platform_compare.get_cached_platform_quotes()` 优先读 `quotes_latest`，JSON 缓存兜底；套利扫描/比价自动使用 collector 写入的最新报价（带 `captured_at / tier`）。
  - `real_data.load_real_kline_dataset()` 在旧 JSON 数据之上叠加 `kline_daily` 的最新修订（同日保留成交量/供给/小时线微观字段，仅更新 OHLC；新日期/新标的直接补充）；也可在完全没有 JSON 目录时只靠 PIT 库运行。
  - 数据库路径可用环境变量 `CS_QUANT_MARKET_DB` 覆盖；缓存签名包含主库与 `-wal` 的 `(mtime_ns,size)`，写入后自动失效。
- **真实账户只读对账**：`execution_reconcile.reconcile_real_account(account, csv)` 解析平台成交 CSV（`date,platform,action,item_id,qty,price,fee,order_id`），与账户 `fills` 逐笔匹配并报告：`matched / mismatches(价格或费用超差) / duplicates / unmatched_broker / missing_in_broker / holding_issues(持仓找不到对应 BUY fill)`；任何异常 `ok=False`。**只读，不改账户 JSON**。API：`GET /api/real-desk/reconcile/template`、`POST /api/real-desk/reconcile`（body `{"csv":"..."}`）。
- **注意**：全量 45,951 条日线回填尚未执行（按 70% 限额需约 9 小时，建议夜间跑 `serve` 并观察 `status` 的 `api_budget`）；本轮仅做单标的真实 API 冒烟（日线 365 行、报价 5 平台）。

## 容量约束、状态分层校准与模型治理（v1.23.0 起）

- **挂单深度容量约束**（`src/cs_quant/capacity.py`）：不再只按「净值 × 单仓上限」下单，而是读取平台最新报价的 `sell_count / bidding_count` 估算可承载件数：`max_qty = floor(min(买入平台挂单数, 最厚卖出平台挂单数) × participation_rate)`。`AutopilotConfig` 新增 `capacity_check=true`、`max_liquidity_participation=0.15`（`/api/autopilot/*` 可传）。实盘 `step_autopilot_live` 用最新平台报价（`auto_best` 用刚拉取的 batch，其余读缓存）建容量图：容量不足最小下单额的候选剔除，分配阶段件数截断到 `max_qty`；`pending_buys` 与分析记录带 `max_qty / capacity{entry_depth,exit_depth,bid_depth,liquidity_grade,quote_age_minutes,stale}`，决策日志会写明容量拦截数量。无报价的标的视为未知、不施加约束；**回测无历史挂单深度，因此容量约束仅在实盘生效**（局限已在报告中注明）。
- **状态分层概率校准**（`probability_calibration.py`）：
  - 市场状态：用 20 日等权市场累计对数收益划分 `bull (>+3%) / side / bear (<-3%)`（`compute_market_regimes / market_regime_at`，严格只用截至当日数据）；打分结果新增 `regime`，`_score_universe` 按当日状态选用对应校准器。
  - 校准证据改为**滚动时间外样本（walk-forward OOF）**：方向集成模型按扩展窗口多折训练，每折只用该折起始日之前已结束的标签，验证折 purge 后收集样本外原始概率（真实数据 8~9 折、16,081 条、覆盖 2026-06~12 的 bull/side/bear）；最终生产模型用全部截至 `as_of` 的样本重训。小样本（<400 条）自动退回旧的 80/20 留出。
  - 闸门：`select_calibrator(scores, labels, dates=..., regimes=..., label_end_dates=...)` 按**日期分组**切分（同一天横截面不拆到两边）并 purge，在 holdout 上比较 `platt / isotonic / platt_decay（时间衰减）/ platt_regime（按状态分层，样本不足回退全局）` 的 Brier，只有确实改善才启用；`fit_platt` 强制单调（斜率 <0.05 时夹到 0.05 并按该状态基准率重算截距），校准不会把模型排序反过来。
  - **真实数据实测（as_of 2026-12-26，blend，7 日）**：`calibration_source=walk_forward_oof`，`platt_regime` 入选，holdout Brier **0.2539 → 0.2311**、ECE 0.132 → 0.115；`bull` 斜率被夹到 0.05（状态内原始分几乎无区分度，退化为该状态基准率 ≈0.82），`bear` a=0.98/b=-0.74，`side` a=0.12/b=-0.84。回测窗口内调仓日（09-28 / 10-26 / 11-23 / 12-21）校准均通过（Brier 改善 0.03~0.06），把原始分 0.56~0.60 的“看涨”在熊市/震荡状态下校准为 0.31~0.41，`edge` 归零 → 默认 90 天回测仍为 0 成交（收益 0.00%，基准 −2.92%）。**局限**：校准后的 `p_up` 在 `bull` 状态下接近常数（反映市场基准率而非个券排序），原始分仍在 `p_up_raw` 中如实暴露；4 个候选在同一 holdout 上择优存在轻微选择乐观，后续由在线监控兜底。
- **在线校准监控 / 冠军-挑战者 / 实验记录**（`src/cs_quant/model_monitor.py`）：
  - `data/direction_predictions.jsonl`：每次实盘 `step` 记录全横截面概率（`p_up / p_up_raw / p_lr / p_hgb / p_et / edge / exp_ret / method / regime / anchor`），去重键 `(as_of,item,horizon,engine,source)`，保留 180 天；`data/model_experiments.jsonl` 记录每次拟合/校准摘要（`calibration_source / oof_folds / calibration`）。
  - `evaluate_direction_monitor`：到期结果 = 实际收盘(`as_of+horizon`) > 锚定收盘(`as_of`)；输出 `brier_champion / brier_raw / ece_champion / ece_raw / calibration_gap / calibration_slope / brier_skill_score / models[] / reliability / by_regime / weekly_drift`，并把生产概率与 `raw / lr / hgb / et / climatology` 做配对 Brier 差 + 配对 t 检验（正态近似）；仅当 `n≥200 且 p<0.05` 且挑战者更优才给 `promotion.action="review_recalibration"`，否则 `keep_champion`。
  - API：`GET /api/calibration/monitor?window_days=90&limit=12`；AI 托管页面新增「概率校准监控（在线 Brier / ECE · 冠军-挑战者）」卡片（显示到期样本、生产/原始 Brier、ECE、平均预测 vs 实际、校准斜率、技能分、各来源对比表与最近一次拟合摘要）。
- **采集进程锁**：`python -m cs_quant.collector serve` 默认获取 `<db>.serve.lock` 独占锁（Windows `msvcrt` / POSIX `fcntl`），已有常驻进程时直接报错退出，避免并发超发；`--no-lock` 仅用于调试。
- **报告**：`docs/第五轮_容量与模型治理_v1.23.0.md`。仍未做：全量日线回填（需夜间跑 `serve`）、真实执行写侧对账/幂等成交导入、校准器持久化与更细状态划分、回测中的历史挂单深度。

## 市场广度校准、校准器版本化与成交回写（v1.24.0 起）

- **市场广度状态 `breadth`**（`probability_calibration.py`）：
  - `compute_market_breadth(close_by_date, dates, lookback=5)` 计算每个交易日「近 5 日上涨标的占比」（严格只用截至当日收盘价，无前视）；`classify_breadth` 划分为 `weak (<45%) / mid / strong (>55%)`。
  - `select_calibrator` 新增 `state_variants`：除趋势分层 `platt_regime` 外，为广度维度生成 `platt_breadth` 候选参与同一 holdout 择优；`apply_calibration(prob, calibrator, regime=...)` 支持状态字典（`{"trend": "bull", "breadth": "strong"}`），按校准器 `state_key` 取对应状态、缺失回退全局。打分输出新增 `breadth_regime / breadth`，校准方法为 `platt_breadth`。
  - **真实数据实测（as_of 2026-12-26，blend，7 日，16,081 条 OOF）**：`platt_breadth` 入选，holdout **Brier 0.2539 → 0.2192、ECE 0.132 → 0.076**，优于趋势分层（0.2311 / 0.115）与全局 Platt（0.2352）。原因：广度强（>55%）时未来 7 日上涨占比历史约 58%、广度弱（<45%）仅约 28%，而原始分在两种状态下几乎相同（≈0.51）——广度比趋势更能解释基准率。分状态参数：strong 斜率夹到 0.05、b=0.481（≈常数 0.62）、weak a=1.06/b=-0.93、mid a=1.83/b=-0.57。2026-12-26 当日广度 0.909（strong），Top 校准 `p_up≈0.627`、`edge≈0.106` < 0.12 阈值 → 不会因看涨放宽入场。
- **校准器版本化与冠军/挑战者门控**（`calibration_registry.py`）：
  - 线上生效校准器（版本、摘要、holdout 指标、候选信息）持久化到 `data/calibration_state.json`（槽位 `engine:horizon`，历史最多 50 条）。
  - 每次实盘重训：新候选与线上冠军在**同一批日期分组 + purge 的 OOF holdout** 上比较 Brier（新候选使用 `select_calibrator` 返回的 fit-only `holdout_candidate`，避免全量重拟合见过 holdout 导致偏乐观）：新候选优于冠军 ≥ `1e-4` → `promoted`；否则 `kept_persisted`；新候选为恒等映射且旧冠军已差于原始分 → `demoted_to_identity`；holdout <50 条不做比较直接晋级。
  - `step_autopilot_live(..., calibration_state_path=...)` 真实行情下默认使用 `data/calibration_state.json`；bundle 输出 `calibration_version / calibration_decision / calibration_holdout`，实验记录同步写入；回测/合成测试不传就不写状态文件。真实数据实测：首次 `promoted (v1)`，同数据重训 `kept_persisted (v2)`。
  - `GET /api/calibration/monitor` 返回 `calibrator`（当前生效版本 + 历史摘要）；前端校准监控卡片副标题展示线上校准器版本与最近一次拟合版本/决策。
- **在线监控扩展**：方向预测台账新增 `breadth_regime`，`evaluate_direction_monitor` 新增 `by_breadth`。
- **真实账户成交幂等回写**（`src/cs_quant/broker_import.py`，补齐执行层写侧）：
  - `POST /api/real-desk/broker-import`（body `{"csv": "...", "apply": false, "update_balances": true, "allow_negative_balance": false, "allow_duplicates": false}`）。CSV 列同对账模板：`date,platform,action,item_id,qty,price,fee,order_id`。
  - 默认 `apply=false` 仅**预览**：将新增的 BUY/SELL、可匹配到已有手工记录的成交（只补写 `external_key`，不重复建仓/计盈亏）、已导入成交、CSV 重复行、解析错误，以及每笔成交对余额/持仓批次/已实现盈亏/手续费的预览（FIFO 成本分配，同平台优先、不够再跨平台；卖出 `fee` 留空按平台默认费率补算并标注 `fee_source`；T+7 提前卖出与跨平台卖出给 warning）。
  - `apply=true` 时在账户副本重放并校验（平台白名单、持仓是否足够、余额是否为负），全部通过才原子写回账户并写训练日志（`account_mode=real_desk_live`，卖出带 `label_win / net_return / exit_reason=BROKER_IMPORT_SELL`）；任何阻断问题（解析错误、重复行、`insufficient_holding`、`insufficient_balance`、`unsupported_platform`）账户不做任何修改。
  - **幂等**：每笔带 `external_key`（优先 `order_id`，否则 `日期|平台|动作|标的|数量|价格` 的 SHA1 前缀），重复导入同一 CSV 直接跳过；`update_balances=false` 时按「存量持仓」口径把买入成本计入 `total_deposited` 而不动现金余额。
- **报告**：`docs/第六轮_广度校准与成交回写_v1.24.0.md`。仍未做：全量日线回填（需夜间跑 `serve`）、回测中的历史挂单深度容量、更细状态（广度连续值/多维交互）、真实账户跨进程锁与成交 CSV 自动拉取。

## 跨平台套利路线与 T+7 保本跌幅（参考 SkinPan 方法论）

SkinPan（skinpan.com）值得借鉴的做法：逐件计算、扣费后利润、保本跌幅、价格时效、流动性分级。本项目在自有 SteamDT 多平台报价（BUFF / 悠悠有品 / C5 / HaloSkins / CSFloat / Skinport / DMarket / Waxpeer / Steam 参考）与 365 天真实日线上复刻了这些能力：

- `GET /api/market/arbitrage`：全池套利路线扫描（默认只读缓存报价，不发起网络请求）；参数：`items`（逗号分隔，缺省=缓存全部）、`min_profit`、`min_roi`、`liquidity=高,中`、`buy_platforms=BUFF,HALOSKINS`、`sell_platforms=C5,YOUPIN`、`max_age_minutes`、`sort_by=profit|roi`、`limit`、`lock_days`、`lookback_days`、`include_steam`。
- `GET /api/market/arbitrage/item?item=AK-47%20%7C%20Redline%20(Field-Tested)`：单件详情（各平台挂单价/挂单数/求购、所有正利润路线）。
- 每条路线：`profit`/`roi`（最低在售价挂单卖出）、`cash_out_profit`/`cash_out_roi`（含提现）、`instant_profit`（按求购价立即卖）、`breakeven_sell_price`、`breakeven_drop`（T+7 保护期内卖出价可下跌而不亏损的幅度）、`t7_risk`、`liquidity_grade`、`quote_age_minutes`。
- `t7_risk`：过去 90 个交易日「买入后 7 日窗口内最低价相对买入价的最大跌幅」超过保本跌幅的天数占比，结论分 安全 / 偏低 / 警戒 / 高危。
- 买入排行每行新增 `t7_breakeven_drop` 与 `t7_risk`。
- 手续费率沿用 `platform_compare.PLATFORM_FEE_SCHEDULE`（BUFF 2.5%、悠悠 2%、C5 2% 等）；如平台实际费率不同，可在调用 `screen_arbitrage(..., fees={"BUFF": {"sell_fee": 0.015}})` 覆盖。注意：SkinPan 页面显示的 BUFF 1.5% / 悠悠 1% / C5 1% 与本项目预设不一致，实盘前务必按自己账户的实际费率核对。
- 局限：只按当前最低在售价静态试算，未计成交排队概率、T+7 价格漂移、充值/提现门槛、汇兑与账户限制；不构成投资建议。

## 上线前的可信度体检（先跑这个）

```powershell
$env:PYTHONPATH="src"
python scripts/validate_models.py --items 12 --folds 4
```

它在多个标的、多个时间折上，把每个模型与**随机漫步基准**对比：

```text
model                mape  rw_mape     edge      t    dir    win    n
arima              0.0454   0.0457    +1.6%  +0.64   0.52  44.0%   10
naive              0.0457   0.0457    +0.0%  +0.00   0.50   0.0%   10
ensemble           0.0489   0.0457    -8.4%  -1.96   0.51  40.0%   10
```

- `edge`：相对随机漫步的误差改善；≤0 说明该模型没有预测力
- `t`：跨标的配对 t 统计量，`> 2.0` 才说明领先不是运气
- `win`：在多少比例的折上真的赢了随机漫步
- 同时输出**区间覆盖率**，检查报出去的 90% 是否真的是 90%

**判断标准：`edge > 1%` 且 `win >= 60%` 且 `t > 2.0` 才值得进入生产配置。**

还有一个更严格的实验台，用来验证「某个改进到底有没有用」：

```powershell
python scripts/accuracy_lab.py --items 40 --folds 6 --horizon 14
```

它做**严格配对比较**（同一 item、同一 fold 下比较两个方案），
并给出配对 t 统计量。任何改动只要通不过这个检验，就不应写进代码。

## 已接入模型

- `ARIMA`：原生 ARIMA(p,1,0) 风格差分价格模型，可替换为 `statsmodels`
- `Prophet Style`：趋势 + 周/月季节性模型，可替换为 Meta Prophet
- `Kalman Trend Filter`：卡尔曼局部趋势滤波，适合噪声较大的实时价格
- `GARCH Risk Adjusted`：GARCH 风格波动率模型，识别波动聚集并做风险调整
- `Theta Forecast`：Theta 分解模型，兼顾长期漂移和短期平滑
- `Mean Reversion AR(1)`：对数收益一阶自回归，吃买卖价差跳动带来的回吐；**φ 不显著为负时自动退化为随机漫步**
- `Ridge Factor Regression`：多因子回归，预测次日对数收益
- `Return Stacking`：Ridge 因子模型 + 提升树残差修正
- `KNN Similar Pattern`：相似形态匹配，参考历史相近状态的下一步收益
- `SVR RBF Kernel`：RBF 核（Nadaraya-Watson）平滑，捕捉非线性因子关系
- `Random Forest` / `Extra Trees`：随机森林与极随机树
- `XGBoost / GBDT Native`、`LightGBM Histogram GBDT`：原生梯度提升树桩模型
- `LSTM Sequence Proxy`：门控指数记忆序列模型
- `Weighted Quant Ensemble`：多折验证选成员 + 权重向等权收缩的加权集成
- `Naive`、`Moving Average`、`ETS`：基准与稳健对照

当前核心版本不强制安装第三方依赖，`requirements.txt` 列出了生产环境可选模型包。

## 准确率相关的关键修正

如果只看「预测能不能跑」，很容易做出一个**看起来准、实盘必亏**的系统。本版本修掉了以下会直接导致亏损的问题：

| 问题 | 后果 | 修正 |
| --- | --- | --- |
| 回测失败时返回 `mape=0` | 训练失败的模型被排成「最优」 | 返回 `valid=0`，排序强制沉底 |
| 单折 holdout 评估 | 选择偏差，集成反而不如基准 | 改为 3 折滚动前推，按折平均 |
| 基准用「逐日滞后真实价」 | 基准追噪声，naive 被算出正技能 | 基准改为**随机漫步平坦预测** |
| 多步方向命中率算法错误 | naive 平线被算成 82% 命中 | 改用路径逐步方向，平线记 0.5 |
| 特征含绝对价格 | 跨价位不可比；递归多步坍缩 | 全部改为无量纲/平稳特征 |
| 模型直接回归价格水平 | KNN/SVR 14 步坍缩 −19% | 统一预测对数收益，从锚点复利还原 |
| 集成在累积收益上二次累加 | 14 步冲到 +18% | 在累积空间混合，只还原一次 |
| 固定 +5.5% / −3.5% 信号阈值 | 忽略成本与波动率差异 | 阈值 = 成本线 + 波动率噪声门槛 |
| 无交易成本 | +3% 的预测实际是亏的 | 引入成本模型，按净收益决策 |
| 评估只有 2 折 28 个样本 | 排名等同掷骰子 | 改为 8 折 112 样本 + 配对 t 检验 |
| 只看平均 edge 判优劣 | 被一两折极端值撑起来 | 要求配对 t > 2.0 才算有预测力 |
| 区间固定 1.65σ | 实际覆盖仅 81%~85% | 经验分位数校准，实测 88%~92% |
| 收缩强度看 MAPE 改善 | MAPE 噪声 CV 达 50%~65% | 改用 t 统计量作为证据强度 |
| 115 个标的独立建模 | 浪费横截面信息 | 组合层风险平价 + 分散化 |

### 第二轮：评估可信度与区间校准

这一轮的核心发现是：**原来的模型排名基本是噪声。**

```
同一模型在不同 holdout 窗口上的 MAPE：
  naive  mean=0.0350  std=0.0178  变异系数 50.8%
  arima  mean=0.0340  std=0.0222  变异系数 65.5%
```

而旧评估器只用了 **2 折、28 个样本**。用变异系数 50% 的指标、
28 个观测去给 17 个模型排名，统计上没有任何意义。

修正：

1. **评估样本放大 4 倍**：8 折 × 14 天 = 112 个样本，重模型自动减半到 4 折。
2. **配对 t 检验**：逐折比较「基准误差 − 模型误差」，消除折难度差异。
   只有 `edge_t_stat > 2.0` 才算真有预测力。
3. **可信度三重门槛**：回测有效 + 样本 ≥40 + 折数 ≥4。

一个必须成立的自洽检验：**`naive` 的 edge 必须恰好是 0.000000**。
如果它不是 0，说明基准又写错了。实测 8 个标的全部精确为 0。

### 区间校准：让 90% 真的是 90%

旧实现用固定 `1.65σ` 画区间，实测覆盖率只有 **81%~85%**。
报 90% 却只覆盖 81%，在实盘里比没有区间更危险——它让人误以为风险可控。

正确的构造是 `带宽 = k × σ_当期 × sqrt(step)`，
其中 `k` 从样本外残差学，`σ_当期` 用建模时点的波动率：

```
PRIOR_K=1.8  -> 覆盖 86.6%（偏窄）
PRIOR_K=2.0  -> 覆盖 89.1%
PRIOR_K=2.2  -> 覆盖 91.6%   <- 选这个
PRIOR_K=2.4  -> 覆盖 93.4%（带宽浪费）
```

迭代过程中踩过三个坑，都已在代码注释里记录：

- 残差直接取分位数再乘 `sqrt(step)` → 重复计算跨度，覆盖 100%（区间失效）
- 按 step 分组取分位数再取中位数 → 丢掉厚尾，覆盖掉到 75%~80%
- 只用已积累样本直接取分位数 → 14 个样本时 q90 估计偏低 2 倍，覆盖崩到 28.6%

最终方案：`残差 / (σ·sqrt(step))` 归一化后合并取分位数，
并用**固定先验**做贝叶斯收缩（先验不能用小样本自己的 σ，那样等于用噪声校准噪声）。

实测结果（10~12 个标的）：

```
model            经验覆盖   旧法1.65σ    平均带宽
naive             92.1%      85.1%      20.9%
arima             91.8%      82.9%      21.4%
ensemble          89.6%      83.3%      21.4%
random_forest     89.6%      79.2%      22.2%
```

**跨 horizon 的覆盖率验证**（区间校准不能只在 horizon=14 上成立）：

```
horizon    经验覆盖   旧法1.65σ    带宽     k
      7      93.9%      87.3%     15.7%  1.99
     14      92.9%      85.2%     20.5%  1.92
     30      91.6%      84.4%     28.9%  1.89
     60      89.2%      88.1%     37.0%  1.73
```

所有 horizon 都达到目标，且明显优于固定 `1.65σ`。

### 包络与区间必须解耦

`_prediction_bounds` 曾经同时承担两个职责：拦模型离谱外推、限制区间宽度。
两者用同一个 `clip` 完成，会互相打架：

```
horizon    包络能容纳的最大 k
      7          2.39
     14          2.33
     30          2.25
     60          2.14  <- 小于校准 k=2.2，区间被截断
```

horizon=60 时校准好的区间会被硬切，覆盖率因此系统性偏低。
更糟的是 `clip` 会悄悄抹掉「模型外推离谱」这个重要事实。

现在职责分层：

- 包络放宽到 `3.5σ`（只拦真正荒谬的值），被拦下时写入 `envelope_clipped: true`
- 区间完全由 `calibration.k` 决定，**不受包络限制**

另外顺带验证了多步误差的增长指数：按 `|r| ~ step^p` 回归得 **p=0.494**，
与 `sqrt` 的 0.5 基本一致，说明开方增长是对的，不需要改成线性。

### 组合层面：唯一真正的准确率提升

单标的预测已撞到理论天花板。用严格配对的实验台
（`scripts/accuracy_lab.py`，40 标的 × 6 折 = 240 个配对样本）实测：

```
candidate             mape     vs_rw   t_stat    wins
ar1                0.03918  +0.00005    +0.53   3.8%
random_walk        0.03923  +0.00000    +0.00   0.0%
drift60            0.03947  -0.00025    -0.56  52.9%
drift30            0.04090  -0.00167    -2.52  42.5%
robust_anchor3     0.04102  -0.00179    -2.59  33.8%
damped_trend       0.04328  -0.00405    -3.73  43.3%
ma10               0.04615  -0.00692    -5.10  40.4%
holt               0.04665  -0.00743    -5.50  34.2%
```

**没有任何方案显著优于随机漫步。AR(1) 的 t=+0.53 也不显著。**

这不再是"模型不够好"的问题。日频价格本身就是随机漫步，
单序列点预测在这里已经到理论下限，继续调参只会拟合噪声。

但**组合层面**有真实改善。实测分散化效果：

```
1 个标的   日波动 1.89%
10 个标的  日波动 0.71%（降到 37.8%）
20 个标的  日波动 0.57%（降到 30.3%）
```

组合波动按约 `1/sqrt(N)` 衰减。20 个标的的风险平价组合，
预测误差尺度降低约 **67%**，且各标的风险贡献被均衡到完全相等
（实测 max/min = 1.00）。

注意措辞的准确性：**组合预测更准，不等于组合更赚钱。**
收益期望同样被摊薄。这一层的价值在压低波动与回撤，让风险预算可控。

### 交易成本模型

`cs_quant.costs.CostModel` 默认值（可用 API 参数覆盖）：

- 手续费 `fee_rate=2.5%`（卖出时收取）
- 单边价差 `half_spread=0.8%` + 滑点 `slippage=0.4%`
- 合计往返成本约 **4.9%**

也就是说：**预测涨幅不到 5% 的交易，扣完成本基本不赚钱。** 系统会据此把这类信号自动压成 `HOLD`。

## 数据质量与时效校验

`cs_quant.quality.check_quality` 在建模前清洗并打分：

- 同日重复记录（保留最新）
- 非正价格（剔除）
- 历史缺口比例
- 单日跳变 > 35%（疑似异常报价）
- 数据停更天数

数据停更超过 10 天，或质量分过低时，**买入会被硬阻断**，并在前端展示风险提示。

## 借鉴 vn.py 的交易工程改进

参考 vn.py 的「标准对象 + 引擎边界 + 风控先行」思想，加入轻量交易计划层：

- `cs_quant.constants`：统一 `BUY/HOLD/SELL`、计划状态、风险级别和订单意图
- `cs_quant.trade_plan`：把模型信号、主力阶段、流动性、价差、波动率、回测表现和**成本**汇总成结构化 `trade_plan`
- `/api/forecast`：每个模型同时返回原始 `signal` 和风控后的 `trade_plan`
- 前端面板：展示计划状态、风险级别和建议仓位，并显式列出阻断原因

交易计划中任何一条 `blockers` 成立，仓位都会被压到 0：

- 回测未完成 / 样本外样本 < 20
- **样本外未跑赢随机漫步**
- 数据质量不足或数据停更 > 10 天
- 毛收益扣完成本后为负
- 流动性不足 / 跨平台价差过大 / 波动率过高

## 深度集成 vn.py

项目已在 `external_projects/vnpy` 复用本地 vn.py 源码中的轻量核心模块，不需要启动 vn.py 桌面 GUI：

- `vnpy.event.EventEngine`：饰品行情、预测结果和交易计划通过事件引擎发布
- `vnpy.trader.object.ContractData`：每个饰品磨损度标的映射为本地现货合约
- `vnpy.trader.object.BarData` / `TickData`：历史日线与最新快照转换
- `cs_quant.vnpy_bridge.SkinVnpyBridge`：负责合约发布、历史回放、tick 生成与事件发布

新增 API：

```text
GET /api/vnpy/status
GET /api/vnpy/replay?item=AK-47%20%7C%20Redline%20(Factory%20New)&limit=90&horizon=14&models=arima,ridge,ensemble
```

当前集成聚焦研究与模拟信号流，尚未连接真实交易账户或报单柜台。

## 快速启动

```powershell
python scripts/generate_sample_data.py
python run_server.py --host 127.0.0.1 --port 8765
```

浏览器打开 `http://127.0.0.1:8765`。

界面分为 5 个视图，可用顶部标签切换，也支持 URL 直达与刷新保持：

| 视图 | hash | 内容 |
|---|---|---|
| 总览 | `#overview` | 量化结论、盘口压力、价格曲线、模型排名 |
| 主力研判 | `#flow` | 吸货证据、跨平台盘口、资金动向、回报排行 |
| 买入排行 | `#buy` | 扣成本净收益榜单 + 持有周期对比 |
| 模型对比 | `#models` | 收益卡片、量价结构、交易明细 |
| 智能体 | `#agents` | GPT 复核、vn.py 集成 |

### 价格曲线图的缩放

图表支持自由放缩，操作方式：

| 操作 | 效果 |
|---|---|
| 滚轮 | 以光标位置为锚点缩放时间轴 |
| Shift + 滚轮 | 只缩放价格轴（纵轴） |
| 拖拽 | 平移视图 |
| 双击 / 点「复位」 | 回到默认全览 |
| 双指捏合 | 触屏缩放 |

几个刻意的设计：

- **缩放锚点跟随光标**，不是画布中心。以中心缩放时，想放大的那一段会从视野里跑掉。
- **纵轴默认自动贴合可见区间**，一旦手动缩放过就锁定，不再被重绘改回去。否则用户刚调好的纵向比例会在下一帧弹回原样。
- **已经缩到极限时不再拦截滚轮**，把滚动交还给页面。长页面里鼠标停在图上就滚不动，观感像卡死。
- 视图状态存的是「点序号 + 价格」而不是像素，窗口缩放后视图不会偏移；换标的或换周期自动复位。
- 补齐了 X 轴日期刻度——原来完全没有，放大后无法判断看的是哪一段。
- 曲线裁剪到绘图区内，放大时不会溢出到坐标轴标签上。

## API

```text
GET /api/health
GET /api/items
GET /api/models
GET /api/costs?horizon=14&fee=0.025&spread=0.008&slippage=0.004
GET /api/portfolio?limit=20&method=risk_parity&horizon=14
GET /api/steamdt?item=AK-47%20%7C%20Redline%20(Minimal%20Wear)
GET /api/forecast?item=AWP%20%7C%20Asiimov%20(Field-Tested)&horizon=14&models=arima,ridge,ensemble&live=0
GET /api/gpt-forecast?item=AWP%20%7C%20Asiimov%20(Field-Tested)&horizon=14&models=arima,ridge,ensemble&live=0
```

`/api/forecast` 的关键字段：

- `data_quality`：数据质量报告（缺口、跳变、停更天数、评分、是否可用）
- `cost_model`：本次使用的成本假设与往返成本
- `warnings`：需要在界面上明确提示的风险
- `best_model_reliable` / `best_model_beats_baseline`：最佳模型是否样本充足、是否真跑赢随机漫步
- 每个模型：`valid`、`reliable`、`beats_baseline`、`shrink`（向基准收缩的比例）
- 每个 `metrics`：`folds`、`sample_count`、`edge_t_stat`（配对 t 统计量）、`edge_std`
- 每个 `signal`：`expected_return`（毛）、`net_expected_return`（净）、`breakeven_return`（成本线）、`suppressed_reason`（被抑制的原因）

**读指标时请注意**：`mape` 低不代表模型有预测力。
必须看 `baseline_mape`（随机漫步）和 `edge_t_stat`。
`beats_baseline=false` 时，无论 MAPE 多好看，系统都不会给出买卖信号。

`/api/portfolio` 给出组合层面的风险与权重建议：

- `weights`：各标的权重（`method=equal` 等权 / `risk_parity` 风险平价）
- `forecast.portfolio_daily_volatility`：组合日波动
- `forecast.diversification_ratio`：分散化比率（越大越分散）
- `forecast.sigma_reduction`：相对单标的的预测误差降低幅度

`live=1` 会尝试从 SteamDT 公开饰品页读取实时快照；访问失败时回退到本地历史或缓存快照。

`/api/gpt-forecast` 是可选的大模型复核接口，会先跑本地量化预测，再把模型排名、交易计划、主力阶段、盘口和近期历史压缩后提交给 OpenAI Responses API。使用前需配置：

```powershell
$env:OPENAI_API_KEY="你的 OpenAI API Key"
$env:OPENAI_GPT_FORECAST_MODEL="gpt-4.1"   # 可选
```

## 数据字段

`data/sample_prices.csv` 使用人民币口径，覆盖「基础饰品 × 五档磨损度」。字段：

- `item_id`、`date`、`price`、`volume`、`supply`、`rarity`、`sentiment`、`steam_index`

样例数据由 `scripts/generate_sample_data.py` 生成，价格按**收益率**逐日演进（日波动 1.8%~2.6%），是干净的随机漫步，**不含可套利的人工规律**。这是刻意的设计：

> 早期生成器把噪声直接加到价格**水平**上，等价于对白噪声做一阶差分，产生了约 −0.5 的收益自相关。那会让「均值回归」模型看起来神准（9 折中赢 8 折），但那是**数据的假象**——真实市场没有这么好赚的价差。用这种数据训练出来的模型一上实盘就会失效。

因此，**看到样例数据上「没有模型跑赢随机漫步」是正确的、健康的结果。** 要验证真实的预测能力，请接入真实行情后重跑 `validate_models.py`。

替换真实数据时保持字段一致即可。生产接入可从 Steam Community Market、Buff、悠悠有品或自有成交库同步后写入同格式 CSV。

## 主力布局研判

结合价格走向、交易量、供给变化、SteamDT 盘口和模型预期收益，输出五类阶段：

- `吸筹布局`：价格横盘 + 公开供给持续下降（供给下降是必要条件，横盘单独出现不给分）
- `拉升进攻`：短期价格上行 + 供给仍然偏紧
- `派发出货`：30 日仍在高位 + 短期动能衰减（滞涨）+ 供给由降转升
- `砸盘下行`：短期急跌 + 供给加速释放
- `震荡观望`：没有明确方向，或几个方向分数接近、证据自相矛盾

这是结构化研判，不是直接交易指令。

### 为什么放量不是独立加分项

打分逻辑里刻意**不让成交量单独决定阶段**。原因是放量同时出现在吸筹、拉升、派发、
砸盘里，它只能确认已有的方向，不能创造方向。早期实现把它当成独立加分行，
实测把派发阶段整个压掉（召回率从 56% 掉到 44%），因为拉升的动量项本来就更容易触发。
现在的做法是 `volume_boost = 0.55 + 0.45 × 放量确认度`，只放大已存在的证据。

配套的一个细节：放量必须对**安静期的地板**度量，即
`近 7 日均量 / 近 120 日成交量的 20% 分位数`。
用「7 日均量 / 30 日均量」是错的——它天然贴着 1.0，持续放量时反而回落到 1 附近，
会把「一直在放量」读成「没有放量」。用 60 日中位数也不行，放量持续超过半个窗口后
中位数被抬高，倍数又回到 1.0，等于换了个更长的窗口重犯同一个错。

### 置信度是校准过的，不是装饰品

早期公式 `min(0.92, score/total + min(len(evidence),5)*0.035)` 有两个硬伤：
`score=1.4` 和 `score=1.8` 都算出 0.92（41% 的样本钉在上限），
而且实测 `conf=0.92` 那一档的真实命中率只有 38.9%，**比中档的 62.3% 还低**——
置信度最高的反而是最容易错的一组，拿它做仓位管理会直接放大亏损。
根因是把「证据条数」当成确定性叠加：只要触发一条规则，无论信号多弱都顶到上限。

现在只依据两件事：**领先第二名的幅度**（margin）和**历史长度是否够**。
实测置信度恢复单调：

| 分组 | 真实命中率 |
|---|---|
| 低置信度 | 55.6% |
| 中置信度 | 74.8% |
| 高置信度 | 79.2% |

Spearman(confidence, 命中) = +0.744。上限也从 0.92 降到 0.90，
因为没有任何一个基于日频量价的规则配得上 92% 的把握。

### 怎么验证它是否真的有效

`data/sample_prices.csv` 的成交量与价格之间没有因果关系（成交量由供给和随机项驱动，
不反馈到价格上）。但要注意它**并不是无漂移的随机漫步**：
`scripts/generate_sample_data.py` 为 23 个标的模板各设了一个 `drift` 参数，
实测全部为正（每日 0.034%~0.072%，均值折合年化 +18.1%）。
所以这份数据自带系统性上涨，任何「持有越久收益越高」的结论都可能只是这条漂移的反映，
不能直接当成选股能力。检验检测器时用注入机制的数据（`sim_*.csv`）更干净。
在这样的数据上检验主力检测器，**无论结论是有效还是无效都没有意义**——
找不到一个根本不存在的东西，是数据的问题，不是算法的问题。

所以先注入一个**已知机制**再检验：

```bash
# 生成含主力战役的数据 + 真实阶段标签
python scripts/inject_main_force.py --out data/sim_main_force.csv
# 生成无机制的对照集
python scripts/inject_main_force.py --out data/sim_null.csv --no-mechanism
# 三层诊断：机制是否存在 / 检测器能否识别 / 置信度是否有意义
python scripts/diagnose_main_force.py --data data/sim_main_force.csv
python scripts/diagnose_main_force.py --data data/sim_null.csv
```

注入的机制是一个四段式战役（吸筹→拉升→派发→砸盘），
价格、成交量、供给三条序列由**同一个隐状态**驱动——这正是「主力动向」可被观测的定义。

实测结果（每项按重叠窗口修正后的 t 值，除 `sqrt(horizon)` 以避免高估有效样本）：

| 检测器输出 | 含机制：14 日超额收益 | t | 纯噪声：超额收益 | t |
|---|---|---|---|---|
| 吸筹布局 | +8.06% | +6.20 | +1.94% | +0.97 |
| 拉升进攻 | +4.98% | +3.05 | −1.40% | −0.63 |
| 派发出货 | −12.23% | −5.44 | +1.05% | +0.41 |
| 砸盘下行 | −6.16% | −3.94 | +0.94% | +0.93 |

信号存在时 t 全部显著且方向正确；纯噪声时 t 全部小于 1 且方向错乱。
这才是有意义的判别力证据：它同时证明了「能找到」和「不会凭空找到」。

另一项稳健性检查是阈值敏感性扫描（`scripts/sweep_thresholds.py`）：
在整个参数网格上，多空收益差稳定在 14.3%~15.0%，存在明确的平台区。
如果只在某个精确值上最好，说明拟合的是噪声。

### 它现在能做什么、不能做什么

**能做的**：在供给、成交量与价格确实存在因果结构的数据上，
识别出高胜率的阶段，并把把握度诚实地报出来。

**不能做的**：如果真实市场里主力并不通过「供给下降 / 上升」留下痕迹
（例如全部走私下交易、或者供给数据本身是平台汇总的滞后值），
那么这套检测器就退化为噪声。**上实盘前必须先用真实历史数据跑一遍
`diagnose_main_force.py` 的判别力检验**，而不是相信这里的合成数据结论。

## 学习式阶段识别（规则之上再加一层）

### 先回答一个问题：瓶颈在特征还是规则写法

手写规则到了天花板，通常有两种可能：特征不够，或者规则写法浪费了特征。
这两者的解法完全不同，所以要先测出来。

`scripts/ml_ceiling_probe.py` 用**完全相同的 11 个特征**做对照：
一边是现有规则，一边是 softmax 回归和单隐层 MLP，再加一个用真实标签的 oracle 作上限。
按时间前推切分（绝不随机切分，否则同一场战役相邻日会同时进训练集和测试集，指标虚高）。

在 `sim_n1.0` 上：

| 模型 | 5 类命中 | 方向命中 | 多空收益差 | t 值 |
|---|---|---|---|---|
| oracle（真实标签，上限） | 100.0% | 100.0% | +19.01% | +9.32 |
| **规则（现状）** | **70.7%** | **78.8%** | **+15.06%** | **+6.86** |
| softmax（同特征） | 91.1% | 95.3% | +17.96% | +8.35 |
| MLP（同特征） | 91.8% | 95.0% | +18.20% | +8.39 |

同一批特征，换成学习式写法，5 类命中从 70.7% 跳到 91.1%。
MLP 只比 softmax 高 0.7 个点，说明**几乎没有需要非线性才能表达的交互**——
瓶颈在于规则写法（阈值固定、证据线性加权）丢失了特征间的相对关系，而不是特征缺失。

再做一次噪声扫描，确认结论在不同难度下都成立：

| 噪声倍数 | 规则 5 类命中 | softmax 5 类命中 | 规则多空差 | softmax 多空差 |
|---|---|---|---|---|
| 1.0 | 68.5% | **89.9%** | +15.1% | **+18.4%** |
| 2.0 | 44.6% | **82.3%** | +8.9% | **+17.8%** |
| 3.0 | 33.2% | **74.0%** | +4.3% | **+14.3%** |
| 4.5 | 28.5% | **64.9%** | −2.4% | **+8.4%** |

噪声越大，学习式的相对优势越大。到 4.5 倍噪声时规则的多空收益差已经是负的
（规则被噪声带偏，反向交易），学习式仍有 +8.4%。这正说明规则缺少的是
**随信噪比自适应调整阈值**的能力，而这恰好是学习式的强项。

```bash
python scripts/ml_ceiling_probe.py --data data/sim_main_force.csv
```

### 生产实现

`src/cs_quant/phase_model.py` 是上面结论的落地版本：

- 11 个特征与规则完全一致（`ret_7/14/30`、`vol_expansion`、`vol_ratio`、
  `supply_chg_14/30`、`momentum_decel`、`volatility_30`、`price_vs_ma30`、`turnover_proxy`）
- 训练 400 样本起、每类至少 25 样本，否则拒绝训练并回退规则（`train_phase_model` 会打印原因）
- 特征严格只用 `records[:index+1]`，未来数据不得参与（有专门的无前视测试）
- softmax 概率经**等频分箱校准 + 单调化**，映射到实测命中率——逻辑回归天生过度自信

训练与验证：

```bash
python scripts/train_phase_model.py --data data/sim_n3.0.csv
# 14400 样本，5 折按时间前推 → 73.1% 命中 / 80.6% 方向命中
# 产物：data/phase_model.json
```

### 防「自信地胡说」的两道闸门

模型接入后立刻暴露了一个严重问题：**三个完全不同的标的都输出「吸筹布局」，conf 全是 0.82**。
查下来是模型在 `sim_n3.0` 上训练、却拿去推 `sample_prices`，
两个数据集分布严重偏移（`volatility_30` 的推理均值比训练均值低 2.06σ），
模型在陌生的分布上照样给出了高置信度。

纯统计阈值挡不住这种情况，所以加了两道闸门（`market_maker.learned_layout`）：

1. **训练来源校验**（`trained_on`）：模型记录训练所用数据文件名，
   与当前数据文件名不一致直接回退。这比任何统计检验都硬。
2. **分布外检测**（OOD）：单样本最大标准化偏离 `max|z|`，
   超过训练集 p99 × 1.5 判定不可信，回退规则。

回退不是悄悄发生的——生成 `LayoutSignal.source = "rule"`，
并在证据列表首条明确写出原因，前端同时显示橙色提示条：

> 模型训练数据（sim_n3.0.csv）与当前数据（sample_prices.csv）不一致，已回退规则判断。

模型与数据同源时，`source = "learned"`，与规则判断一致则置信度 × 1.12、冲突则 × 0.85。

**这条经验值得单独记：没有真实标签就不该假装模型可信。回退并说明原因，比给出一个漂亮的数字诚实得多。**

## 买入排行：为什么排序基准必须是净收益

前端的「买入排行」视图按**扣除往返成本后的净收益**排序，不是按毛收益。
这不是设计偏好，而是唯一的正确做法。

### 按毛收益排会系统性推荐亏钱的标的

`MarketFlowRow.expected_return` 是毛收益。而往返成本是
手续费 2.5% + 两次半价差 1.6% + 两次滑点 0.8% = **4.90%**。实测 115 个标的：

| 指标 | 数值 |
|---|---|
| 最高毛收益 | +5.86% |
| 最高净收益 | **+0.96%** |
| 净收益 > 0 | **2 / 115** |
| 净收益 ≥ 2% | **0** |

按毛收益排名，榜首那个 +5.86% 的标的实际只赚 +0.96%，
而排在后面的 +1.86% 实际亏 3%。**排序错了，推荐就全错了。**

### 分档规则

| 净收益 | 结论 |
|---|---|
| ≥ +2% | 值得买入 |
| ≥ 0% | 可小额试仓 |
| ≥ −1.5% | 接近成本线 |
| < −1.5% | 不满足成本门槛 |

2% 门槛不是拍脑袋：净收益低于 2% 时，一次滑点扩大或成交延迟就能吃光利润。
门槛是硬的，不接受吸筹分、流动性分等其他因子推翻。

当前样例数据的结论是**没有值得买入的标的**，界面直接把这句话放在最显眼处，
而不是给一个漂亮但会亏钱的榜单。

```bash
python scripts/...  # 无独立脚本，直接走 API
curl "http://127.0.0.1:8765/api/market/buy-ranking?limit=30&horizon=14"
```

### 持有周期对比：成本摊不薄

一个常见的直觉是「拉长持有期来摊薄成本」。**这个说法是错的。**

手续费和买卖价差是**按下单次数**收的，拿 7 天还是 90 天都是 4.90%。
`CostModel.holding_cost` 只在 `capital_rate_annual > 0` 时才有非零值，默认是 0。
真正随持有期变化的只有资金占用成本，不是交易成本。

长周期为什么可能有更多标的达标？因为**价格本身有漂移**，
持有越久累积的期望涨幅越大，越容易越过同一条成本线。代价是更久的时间敞口
和更大的波动。历史实测（`/api/market/horizon-comparison`）：

| 持有周期 | 净收益 > 0 | 达标 | 达标占比 | 市场均值 | 市场中位 | 最高净收益 |
|---|---|---|---|---|---|---|
| 7 天 | 0 / 115 | 0 | 0.0% | −4.50% | −4.49% | −2.30% |
| 14 天 | 1 / 115 | 0 | 0.9% | −4.11% | −4.11% | +0.13% |
| 30 天 | 17 / 115 | 7 | 14.8% | −3.37% | −3.42% | +5.85% |
| 60 天 | 37 / 115 | 29 | 32.2% | −2.26% | −2.37% | +18.75% |
| 90 天 | 49 / 115 | 40 | 42.6% | −1.09% | −1.81% | +31.91% |

**重要**：这张表用历史数据实测，不做任何外推。开发时踩过两个坑：

1. 把 14 天尺度的 `expected_return` 当日收益 × horizon 线性外推 → 90 天 **+522%**
2. 改成几何缩放 → 90 天仍有 **+39%**（毛收益 527%）

两者都站不住，因为模型只在 14 天尺度上有估计。现在改为「每个标的在所有可用 H 天
窗口上的真实收益均值」，数字有实际发生过的价格支撑。`test_returns_are_plausible`
锁死了这个行为：任何周期的净收益出现三位数百分比就会失败。

#### 为什么必须给「达标占比」配一条市场基准

只看达标占比会得出完全相反的结论。90 天有 42.6% 标的达标，
听起来「近一半标的可以买」；但同期**全市场等权平均净收益是 −1.09%，
中位数 −1.81%**——也就是说随便挑一个典型标的，拿 90 天照样亏钱。

这说明达标者集中在**右尾**：少数暴涨标的把占比拉了上去，收益分布严重右偏
（90 天均值 − 中位数 = +0.72 个百分点，前四个周期都在 ±0.1 以内）。
在这种分布下，达标占比衡量的是「尾部有多肥」，不是「你选得准不准」。

因此接口为每个周期都输出了三个基准字段：

| 字段 | 含义 |
|---|---|
| `market_mean_net` | 全市场等权平均净收益，即「闭眼买全市场」的成绩 |
| `market_median_net` | 全市场中位数净收益，即「随便挑一个」的典型结果 |
| `right_skew` | 均值 − 中位数，显著为正说明收益靠少数标的拉动 |

`_horizon_verdict()` 据此分三种情形给结论，并且不允许在「市场平均仍亏」时
声称具备选品价值。`test_verdict_does_not_overclaim` 锁死这个判据——
初版结论曾写「跑在市场前面，具备选品价值」，被自己的数据推翻。

另外要留意：`sample_prices.csv` 的标的漂移全部为正（年化 +18.1%），
所以长周期的正收益里有相当一部分来自这条人为设定的漂移，不代表选品能力。

## SteamDT 历史数据

若要做长期历史预测，建议：

- 定时调用 `/api/steamdt?item=...`，把快照追加到 `data/steamdt_snapshots.jsonl`，逐步形成自己的分钟/小时级历史库
- 若有 SteamDT 官方或授权 API，把返回映射到 `MarketRecord` 字段即可复用现有模型和前端

## 测试

```powershell
$env:PYTHONPATH="src"
python -m unittest discover -s tests
```

测试覆盖了以下曾经的**真实缺陷**，防止回归：

- 回测失败的模型不得被排成最优（`test_metrics_ranking`）
- 平线预测不得获得方向命中分（`test_metrics_ranking`）
- 少折（<4）时指标不可信，不得进入排名（`test_metrics_ranking`）
- 平均 edge 好看但 t 不显著时，不得认为有预测力（`test_metrics_ranking`）
- 多步路径不得坍缩或爆炸（`test_models.NoCollapseRegressionTests`）
- 特征必须尺度无关（`test_models.FeatureScaleTests`）
- 没有证据时预测必须收缩到随机漫步（`test_calibration`）
- 小样本分位数必须被先验拉住（`test_calibration`）
- 区间必须随波动率缩放、随 horizon 按 sqrt 增长（`test_calibration`）
- 实际覆盖率必须达到 87% 以上（`test_calibration.CoverageTargetTests`）
- 区间不得被价格包络截断（`test_pipeline_intervals`）
- 离谱外推被拦下时必须留标记（`test_pipeline_intervals`）
- 风险平价的风险贡献必须均衡（`test_portfolio`）
- 分散化必须真的降低组合波动（`test_portfolio`）
- 扣完成本为负时必须阻断买入（`test_trade_plan`）
- 未跑赢随机漫步时不得放行买入（`test_trade_plan`）
- 数据重复 / 非正价 / 停更 / 跳变必须被识别（`test_costs_quality`）
- 主力置信度不得被钉在上限、不同强度必须给出不同置信度（`test_market_maker`）
- 派发必须在成交量温和时也能被识别，不得依赖量比 > 1.35（`test_market_maker`）
- 价格横盘单独出现时不得被判成吸筹（`test_market_maker`）
- 放量倍数必须对长期地板度量，7/30 量比不得替代它（`test_market_maker`）
- 篡改未来价格不得影响当前特征，模型不得有前视（`test_phase_model.NoLookaheadTests`）
- 小样本 / 稀有类别必须拒绝训练（`test_phase_model.TrainingGuardTests`）
- 校准表必须单调，无校准表时概率必须向 0.5 收缩（`test_phase_model.CalibrationTests`）
- 模型文件缺失或损坏必须回退规则，不得抛错（`test_phase_model.FallbackTests`）
- 模型与数据不同源时必须回退规则并降置信度（`test_phase_model.FallbackTests`）
- 买入排行必须按**净收益**排序，毛收益为正但扣成本后为负不得判为可买（`test_buy_ranking`）
- 排行顺序必须与净收益单调一致，不能被吸筹分抢走排序权（`test_buy_ranking`）
- 各持有周期的成本必须恒定，长周期收益不得出现三位数百分比（`test_buy_ranking.HorizonComparisonTests`）
- 每个周期必须同时给出市场均值与中位数，否则无法区分普涨与选品能力（`test_buy_ranking`）
- 市场平均仍亏损时，结论不得声称「具备选品价值」（`test_buy_ranking`）

当前共 **163 个测试**。

## 能不能靠优化算法赚钱：一次决策层检验

> 结论先说：**在 4.90% 的往返成本下，优化预测算法不是正确的着力点。**
> 下面是得出这个结论的完整证据，以及唯一还有效的那个方向。

### 换一套判据：从「猜得准」到「赚得到」

`accuracy_lab.py` 证明的是点位精度打不过随机漫步，但那只说明「猜不准」，
不能直接推出「不能赚钱」——一个 MAPE 很差但方向略微偏正的模型仍可能盈利。

所以另建了一套决策层检验（`scripts/edge_lab.py`），直接问四个问题：

1. 随便买一个持有到底，扣成本后赚钱的概率是多少？（基准率）
2. 信号与未来收益的横截面秩相关（IC）是否显著不为 0？
3. 方向命中率是否显著高于 50%？
4. 按信号分五档，最高档减最低档的收益差能否覆盖成本？

两个设计约束保证结论不被高估：**不重叠采样**（每隔 H 天取一点，
否则相邻样本共享 H−1 天价格，t 值会虚高数倍）；**信号只用到决策时点及之前的数据**。

### 基准率：成本已经把大部分可能性关掉了

14 天持有期，2645 个观测（23 个不重叠采样日 × 115 标的）：

| 指标 | 数值 |
|---|---|
| 平均毛收益 | +0.72% |
| 平均净收益 | **−4.18%** |
| 净收益 > 0 占比 | **26.9%** |
| 毛收益标准差 | 7.53% |

**随便买一个，四分之三的情况是亏的。** 这不是选品问题，是成本 4.90% 相对
7.53% 的波动太厚。

### 12 个信号，没有一个能跨过成本线

四个持有周期（14/30/60/90 天）× 12 个信号（动量、反转、均线偏离、
波动调整动量、供给变化、成交量放大、情绪、Steam 指数），最强的一组：

| 信号 | 周期 | IC | IC_t | 方向命中 | 多空差 |
|---|---|---|---|---|---|
| momentum_90 | 14 天 | +0.034 | +2.05 | 51.6% | +0.57% |
| reversal_30 | 30 天 | +0.054 | +3.31 | 53.0% | +1.32% |
| reversal_7 | 90 天 | +0.054 | +1.54 | 50.4% | +3.72% |

三个看起来「有效」的结果，全部经不起推敲：

- `reversal_30` 只在 30 天周期显著（IC_t=3.31），在 14 天是 +0.49、
  60 天是 −0.62、90 天是 +0.05。**参数一动就崩，这是拟合噪声的典型症状。**
- 12 信号 × 4 周期 = 48 次检验，p<0.05 下本就该出现 2~3 个假阳性。
- **最关键的：最大的多空差是 1.32%，而往返成本是 4.90%。**
  多空策略还要付两次成本。差距是 3.7 倍，不是靠调参能补的。

按最强信号分五档，最高档扣成本后仍是 −2.37% 到 +1.89%。
**即使每次都买在信号最强的 20%，也没有稳定正收益。**

### 那什么才是可预测的？波动率

同一套数据、同一套检验方法，换一个预测目标：

| 目标 | IC | t 值 | 结论 |
|---|---|---|---|
| 未来 14 天**收益方向** | ≈ 0 | < 2 | 不可预测 |
| 未来 14 天**收益绝对值** | **+0.170** | **+9.16** | **可预测** |

高波动组未来收益绝对值比低波动组高 **2.19 个百分点**。

这不是巧合，而是金融时间序列的普遍规律：波动率有强聚集性（GARCH 效应），
收益率方向则接近鞅。**方向是噪声，波动是信号。**

因此 `src/cs_quant/risk.py` 把可预测的那部分做成功能，回答三个能算清楚的问题：

1. 这个标的未来 H 天大概波动多少？（EWMA 日波动 × √H）
2. 零漂移假设下，这笔交易**靠运气**覆盖 4.90% 成本的概率是多少？（1 − Φ(c/σ_H)）
3. 要让单笔最大亏损不超过总资金 1%，该下多大仓位？（1% / σ_H，上限 25%）

### 界面上的「覆盖成本概率」是什么意思

它是本系统最诚实的一个数字，但很容易被误读，所以必须说清楚：

    P(r > c) = 1 − Φ(c / σ_H)，  假设 r ~ N(0, σ_H²)

- 它衡量的是**在没有预测能力时**，收益超过成本的概率上限；
- 它**不是盈利概率**——把「收益 > 成本」算作成功，且假设均值为 0；
- 当前 115 个标的中位数是 **23.7%**，102 个低于 30%。

含义是：**中位标的即使方向判断完全正确，成本也会吃掉大部分收益。**
这直接指向了真正的瓶颈。

### 真正该优化的三个地方（按杠杆从大到小）

| 方向 | 为什么 |
|---|---|
| **降低往返成本** | 4.90% → 2.0% 时，覆盖成本所需标准差从 0.72σ 降到 0.29σ，可达标的数量级增长。这是唯一一个不用证明任何 alpha 就能改善结果的杠杆。 |
| **换成真实数据** | 当前 `sample_prices.csv` 是合成的（drift + 周期 + 噪声），供给与价格在生成上就独立。**关于「有没有 alpha」的任何结论都不能从合成数据得出**——只能说这套检验方法可用。 |
| **控制仓位与回撤** | 波动率可预测，因此风险可管理。它不提高期望收益，但决定你能不能在负期望的环境里活下来。 |

反过来，**最该停止做的事就是继续加模型、调参数**。
`accuracy_lab.py` 与 `edge_lab.py` 两套独立判据都指向同一结论：
在日频、4.90% 成本、无真实数据的条件下，模型复杂度不是约束条件。

## 已知局限（实盘前必须清楚）

> **如果只读一条：当前系统不具备投入真金白银的条件。**
> 不是模型不够好，而是三件事同时不成立：数据是合成的、
> 信号打不过 4.90% 成本、没有可复现的正期望。
> 详见上一节「能不能靠优化算法赚钱」。

1. **日频单序列预测已到理论天花板。** 严格配对实验（`accuracy_lab.py`，240 个样本）显示：没有任何方案显著优于随机漫步，AR(1) 的 t 只有 +0.53。这不是模型不够好，而是日频价格本身就是随机漫步。**继续增加模型或调参只会拟合噪声。**
2. **决策层检验同样为零。** 12 个信号 × 4 个周期，最大多空差 1.32%，而成本 4.90%。按最强信号分五档，最高档扣成本后仍无稳定正收益（`edge_lab.py`）。**精度不够和赚不到钱，是同一个事实的两面。**
3. **主力检测器的有效性尚未在真实数据上得到验证。** 它只在注入的合成机制上被证明能识别信号（t=3.05~6.20），在纯噪声上被证明不会凭空产生信号（t<1.0）。但真实市场是否通过「供给变化」留下主力痕迹，目前无法从样例数据得知。**上实盘前必须用真实历史数据重跑 `diagnose_main_force.py`。**
4. **样例数据是合成的，这是最根本的限制。** `generate_sample_data.py` 用「drift + 市场周期 + 事件冲击 + 噪声」生成价格，供给量则是独立的线性递减加噪声——**两者在生成方式上就不相关**。所以「供给信号无效」这类结论反映的是数据构造，不能用来否定真实市场；反过来，「波动率可预测」这类结论也需在真实数据上复核。
5. **饰品市场没有可靠公开高频数据。** 系统上限受限于数据质量，不是模型选择。
6. **成本是最大的敌人。** 4.90% 往返成本意味着低于 5% 的预测没有交易价值；降低手续费（走自有渠道）比换模型更能提升收益。成本降到 2% 时，覆盖成本所需标准差从 0.72σ 降到 0.29σ，可达标的数量级增长。
7. **流动性不可忽略。** 薄盘饰品挂单可能数日不成交，`turnover_proxy` 只是代理指标，真实成交概率需要盘口深度数据。
8. **所有指标都是样本外估算。** `edge` 是历史统计，不代表未来；`edge_t_stat < 2` 的模型不应重仓。
9. **组合层只做了风险分散，没做收益优化。** 风险平价能压低波动约 67%，但**不会提高期望收益**。真正提高期望需要单标的有正 edge，而这一点尚未被证明。
10. **未接入真实交易。** 系统只产出计划与信号，下单、撤单、库存管理需另行实现。
9. **相关矩阵用收缩估计。** 115 标的 × 419 天时样本相关矩阵严重失真，已向单位矩阵收缩 50%，但这不是精确解。
10. **统计检验必须按重叠窗口修正。** 逐日采样但用 14 日前视收益时，相邻样本高度相关，直接算 t 会把有效样本高估约 14 倍。本文所有 t 值都已除以 `sqrt(horizon)`。这个坑很贵：20 标的时「砸盘下行 −0.90%」看起来有预测力，扩到 40 标的后翻成 +0.65%。

### 如果目标是真正提高收益，优先级应该是

1. **接入真实行情数据**（SteamDT / Buff 历史成交），重新跑 `validate_models.py`
2. **降低交易成本**（自有渠道 / 批量成交），这比任何模型改进的收益都大
3. **做长周期（月/季度）预测**而非日频——低频率上基本面因子可能有效
4. **只在有真实 edge 时交易**，其余时间空仓

## 说明

系统输出的是研究与风控辅助信号，**不构成投资建议**。真实交易前应补充：真实手续费率、实际盘口深度、封禁与交易限制风险、库存周转周期，以及小资金实盘验证。
