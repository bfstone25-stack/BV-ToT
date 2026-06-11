"""
Prometheus metrics definitions / Prometheus 指标定义模块

How Prometheus works / Prometheus 的工作原理：
  Prometheus periodically visits the /metrics endpoint of each service,
  reads the numbers, and stores them in a time-series database.
  Grafana then queries Prometheus and draws the graphs.

  Prometheus 定期访问每个服务的 /metrics 接口，把里面的数字读走并存入
  时序数据库，Grafana 再从中查询数据画成实时图表。

All metrics are defined here in one place to avoid naming conflicts and
to give a clear overview of what the system monitors.
所有指标集中定义在这里，避免在各处重复定义（同名指标会报错），
也方便一眼看清整个系统暴露了哪些监控数据。

Naming convention / 命名规范：bvtot_<subject>_<action/state>_<unit>
  Example / 示例：bvtot_verify_latency_seconds = verifier call duration in seconds
                                               = 验证器调用耗时（秒）
"""
from prometheus_client import Counter, Histogram, Gauge

# ─────────────────────────────────────────────────────────────────────────────
# L1 — Request-level metrics / 请求级指标
# Reflects overall system throughput and health / 反映系统整体吞吐量和健康状态
# ─────────────────────────────────────────────────────────────────────────────

# Counter (monotonically increasing) — total /reason requests received
# Counter（只增不减）：收到的 /reason 请求总数，用来计算 QPS（每秒请求数）
REASONING_REQUESTS = Counter(
    "bvtot_reasoning_requests_total",
    "Total /reason requests received / 收到的 /reason 请求总数",
)

# Counter — total failed requests; used for alerting
# Counter：失败的请求数，触发报警时用来定位问题
REASONING_ERRORS = Counter(
    "bvtot_reasoning_errors_total",
    "Failed /reason requests / 失败的 /reason 请求总数（推理过程异常）",
)

# Histogram — end-to-end latency; used to compute P50 / P95 / P99
# Histogram（直方图）：端到端延迟，可计算 P50/P95/P99 响应时间
# buckets define the time range boundaries in seconds
# buckets 是统计区间边界（单位：秒）
REASONING_LATENCY = Histogram(
    "bvtot_reasoning_latency_seconds",
    "End-to-end latency of one /reason request / 完整推理请求的端到端延迟",
    buckets=[0.5, 1, 2, 5, 10, 20, 30, 60],
)

# ─────────────────────────────────────────────────────────────────────────────
# L2 — Per-iteration metrics / 每步迭代指标
# Reflects the efficiency of each ToT depth level
# 反映思维树每一层的搜索效率
# ─────────────────────────────────────────────────────────────────────────────

# Histogram with label — latency per depth level
# 带标签的直方图：每个深度层的耗时，labels=["depth"] 表示按深度分类
STEP_LATENCY = Histogram(
    "bvtot_step_latency_seconds",
    "Latency of one ToT depth-level iteration / ToT 每一层完整迭代的耗时",
    ["depth"],
    buckets=[0.1, 0.5, 1, 2, 5, 10, 20],
)

# Gauge (can go up and down) — live count of active branches after pruning
# Gauge（可增可减）：剪枝后仍然活跃的推理分支数量，实时反映搜索树的宽度
ACTIVE_BRANCHES = Gauge(
    "bvtot_active_branches",
    "Active ToT branches remaining after pruning / 剪枝后当前活跃的推理分支数",
)

# Counter — total branches discarded (score below threshold)
# Counter：被验证分数淘汰的分支总数，配合 ACTIVE_BRANCHES 可算出"剪枝率"
PRUNED_BRANCHES = Counter(
    "bvtot_pruned_branches_total",
    "Branches pruned due to low score / 因验证分数低于阈值被剪枝的候选分支总数",
)

# ─────────────────────────────────────────────────────────────────────────────
# L3 — Component-level metrics / 组件级指标
# Pinpoints which specific step is the bottleneck
# 精确到每个 Generate / Verify 调用，用于定位性能瓶颈
# ─────────────────────────────────────────────────────────────────────────────

# Histogram — latency of the Generate step (LLaVA inference)
# 直方图：Generate 步骤（调用 LLaVA 生成候选答案）的耗时，通常是最慢的步骤
GENERATE_LATENCY = Histogram(
    "bvtot_generate_latency_seconds",
    "Generate step latency (LLaVA inference) / Generate 步骤的耗时（运行 LLaVA 生成候选）",
    buckets=[0.1, 0.5, 1, 2, 5, 10, 30],
)

# Histogram with label — latency of each verifier call
# labels=["verifier"]: "visual" | "textvision" | "logical"
# Use this to compare which verifier is slowest
# 带标签的直方图：三个验证器各自的调用耗时，用来对比谁最慢
# 注意：缓存命中时会非常快（毫秒级），未命中时才是 GPU 的秒级延迟
VERIFY_LATENCY = Histogram(
    "bvtot_verify_latency_seconds",
    "Verifier call latency (fast when cached) / 验证器调用耗时（缓存命中时极快）",
    ["verifier"],
    buckets=[0.01, 0.05, 0.1, 0.5, 1, 2, 5],
)

# ─────────────────────────────────────────────────────────────────────────────
# Redis cache metrics / Redis 缓存指标
# Cache hit rate = hits / (hits + misses)
# Higher hit rate → fewer GPU calls → faster system
# 缓存命中率 = 命中次数 / (命中 + 未命中)，命中率越高说明缓存越有效
# ─────────────────────────────────────────────────────────────────────────────

# Counter with label — cache hits per verifier type
# 带标签的计数器：各验证器的缓存命中次数（直接从 Redis 返回，不需要 GPU）
CACHE_HITS = Counter(
    "bvtot_cache_hits_total",
    "Redis cache hits — result returned from memory / 缓存命中（从 Redis 直接返回，无需 GPU）",
    ["verifier"],
)

# Counter with label — cache misses per verifier type
# 带标签的计数器：各验证器的缓存未命中次数（需要真正调用 GPU worker）
CACHE_MISSES = Counter(
    "bvtot_cache_misses_total",
    "Redis cache misses — GPU call required / 缓存未命中（需要发起 gRPC 调用 GPU worker）",
    ["verifier"],
)
