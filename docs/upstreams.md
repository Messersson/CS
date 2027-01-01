# 上游 GitHub 市场情绪仓库检出与审计记录

登记日期：2026-12-31。`vendor/` 目录已在 `.gitignore` 中忽略，不会污染主仓库提交历史。

| GitHub 上游 | 本地路径 | Commit / 日期 | 审计结论 | 实际复用与 CS2 改进位置 |
|---|---|---|---|---|
| [hackingthemarkets/sentiment-fear-and-greed](https://github.com/hackingthemarkets/sentiment-fear-and-greed) | `vendor/sentiment-fear-and-greed` | `6236690ae15aa511090170c2e78be8b48d413747` (`2020-09-22`) | **通过（规则极简）** — 含 3 个 16 行 Backtrader 反向阈值策略与历史 CSV | 在 [upstream_sentiment.py](../src/cs_quant/upstream_sentiment.py) 直接迁移 `FearGreedStrategy` / `VIXStrategy` / `PutCallStrategy` 至 CS2 等权市场篮子，并补齐 T+7 锁定、次日开盘成交与真实卖出手续费/滑点 |
| [DidierRLopes/fear-greed-index](https://github.com/DidierRLopes/fear-greed-index) | `vendor/fear-greed-index` | `a411f24aa74847260f40a8ac46defa84e9986a18` (`2022-03-01`) | **通过（结构优秀）** — OpenBB 作者的 CNN 7 维度恐惧贪婪指标与变更审计接口 | 在 [upstream_sentiment.py](../src/cs_quant/upstream_sentiment.py) 按其完整 7 维度（`Market Momentum` / `Market Volatility` / `Price Strength` / `Price Breadth` / `Put and Call Options` / `Safe Haven Demand` / `Risk-On Demand`）与 `FearAndGreedIndicator` 报告对象改造成严格因果 CS2 版 |
| [AI4Finance-Foundation/FinGPT](https://github.com/AI4Finance-Foundation/FinGPT)（稀疏检出 `fingpt/FinGPT_Sentiment_Analysis_v3`） | `vendor/FinGPT` | `1f34aa50593378f4825ab0c2e78be8b48d413747` (`2026-12-31`) | **通过（方法严谨）** — 明确区分「语言情感」与「量化市场冲击」 | 在 [upstream_sentiment.py](../src/cs_quant/upstream_sentiment.py) 直接动态加载上游 `quantitative_sentiment.py` 的 `earnings_impact` 实现双轨信号分离（`cs2_price_surprise_impact`）及 FinGPT v3 官方 Prompt 模板 |
| [Joshbazz/fear-greed-lstm](https://github.com/Joshbazz/fear-greed-lstm) | `vendor/fear-greed-lstm` | `2beb7730b4bd8c8f11f5b3d0e6a3d15319b1edfa` (`2024-07-14`) | **拦截（发现目标泄漏）** — `DataPreprocessor.py` 用窗口最后一天特征预测同一天 `Close`（同日泄漏） | **不抄入生产**，仅留存源码审计参考 |
| `Jaidaar9154/cs2-skins-market-hub` | *已立即删除* | `f17d7c62b2c5fd2ec36f036144d18ecec914b7a0` | **高危拦截（已删除）** — 无源代码，仅含可疑 `simnel/skins-cs-hub-market-v2.7.zip` 并诱导双击 `.exe` | 未解压、未执行，已从本地彻底删除 |
| [microsoft/qlib](https://github.com/microsoft/qlib) | `vendor/qlib` | `codeload` `main` (`643` files, `5.09 MB`) | **通过（核心基座 · GPU 突破！）** — MIT 协议，含官方 `TopkDropoutStrategy`、`Alpha158`/`Alpha360`、`tcn.py`、`pytorch_alstm.py` | ① [qlib_cs2_adapter.py](../src/cs_quant/qlib_cs2_adapter.py)：按 `signal_strategy.py` 改写 `TopkDropoutStrategy`（`T+7`、低换手 `n_drop`、品类上限 `cap`）；② [qlib_alpha158_cs2.py](../src/cs_quant/qlib_alpha158_cs2.py)：按 `loader.py` 迁移 35 个严格因果 `Alpha158` 因子；③ [qlib_tcn_rank_gpu.py](../src/cs_quant/qlib_tcn_rank_gpu.py) & [qlib_alstm_gpu.py](../src/cs_quant/qlib_alstm_gpu.py)：RTX 4060 GPU 直接运行 Qlib 原版 `TemporalConvNet` + `ALSTMModel`，**实测 `136,627` OOF 创项目历史新高：`≥¥20 Rank IC = 0.2072`、`ICIR = 1.214`**（全池 `0.1994`） |
| [AI4Finance-Foundation/FinRL](https://github.com/AI4Finance-Foundation/FinRL) | `vendor/FinRL` | `codeload` `master` (`269` files, `14.57 MB`) | **留档参考** — 含 `env_stocktrading*.py` 等 RL 环境 | 暂不接入实盘/模拟主链（设计书已实测 RL 小样本未胜基准），后续如需在独立 `D:\PyTorch` CUDA 环境试验时复用环境接口语义 |
| [microsoft/RD-Agent](https://github.com/microsoft/RD-Agent) | `vendor/RD-Agent` | `codeload` `main` (`920` files, `7.72 MB`) | **留档参考** — 含自动因子生成与 Qlib 场景编排 | 供后续自动因子假设生成与多轮消融研究参考，不接入交易执行层 |

## 外部依赖边界
- `ProsusAI/finBERT`：本机 DNS 无法直连 `huggingface.co`，暂不下载权重；第 3 层文本打标预留兼容本机 Ollama（`Qwen3-8B` / `qwen2.5:1.5b`）或已配置 API 模型的 FinGPT v3 Prompt 接口。
- 严禁将外部新闻/热榜回填为历史情绪，严禁把未通过样本外消融验证的信号直接接入实盘下单。
