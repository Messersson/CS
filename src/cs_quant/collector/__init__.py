"""全量实时数据采集第一版：SQLite PIT 存储 + 令牌桶预算 + SteamDT 官方源。

用法（不自动随 API 服务启动，需显式运行）::

    python -m cs_quant.collector init
    python -m cs_quant.collector migrate      # 迁入现有 JSON 缓存（幂等）
    python -m cs_quant.collector status
    python -m cs_quant.collector collect-catalog
    python -m cs_quant.collector collect-daily --limit 200
    python -m cs_quant.collector collect-quotes --items "AK-47 | Redline (Field-Tested)" --mode single
    python -m cs_quant.collector assign-tiers           # 按热名单/活跃度重建 A/B/C 分层
    python -m cs_quant.collector run-once               # 一轮分层采集（cron/手动）
    python -m cs_quant.collector serve --interval 30    # 独立常驻循环（不会随 API 服务自动启动）
"""

from .budget import ApiBudget, BudgetDecision, DEFAULT_LIMITS
from .store import (
    DEFAULT_DB_PATH,
    connect,
    latest_quotes,
    migrate_legacy_caches,
    quotes_as_of,
    status,
)

__all__ = [
    "ApiBudget",
    "BudgetDecision",
    "DEFAULT_LIMITS",
    "DEFAULT_DB_PATH",
    "connect",
    "latest_quotes",
    "quotes_as_of",
    "migrate_legacy_caches",
    "status",
]
