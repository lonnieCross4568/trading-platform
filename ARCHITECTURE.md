# AlgoTrade AI — Production Architecture Document

## 1. Executive Summary

AlgoTrade AI is a production-grade algorithmic trading platform combining event-driven backtesting, live WebSocket market data streaming, Level 2 order book analysis, AI-assisted strategy development, and news/sentiment integration. It targets both equities and crypto markets, starting with conservative, small-account logic and automatically scaling position sizing, risk parameters, and strategy deployment as capital grows.

**Primary broker/data provider**: Alpaca (Algo Trader Plus) — covers US equities, crypto, paper trading, SIP-feed Level 2 data, and bundled Benzinga news. Polygon.io is recommended as the secondary/supplemental data layer for deeper historical archives, options flow, and more granular Level 2 snapshots. Binance is the primary crypto exchange for assets not supported by Alpaca.

**Core design principles**:
- AI assists, never blindly controls (recommendation mode default; auto-execute opt-in with safeguards)
- Backtesting is first-class: event-driven, tick-accurate, realistic cost modeling
- Level 2 / order book data is a first-class signal source, not an afterthought
- Paper trading by default; live trading requires explicit enablement per account
- Small-account-first: fee-sensitive, minimum-notional-aware, overtrading-resistant
- Growth-aware auto-scaling of position sizing, strategy count, and capital allocation
- Azure-native deployment; modular microservices in Python; Angular SPA frontend

---

## 2. Recommended System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          Angular SPA (Azure Static Web Apps)                │
│  Dashboard | Strategy Builder | Backtest | Order Book | AI Panel | Risk     │
└─────────────────────────┬───────────────────────────────────────────────────┘
                          │ HTTPS / WSS
┌─────────────────────────▼───────────────────────────────────────────────────┐
│                    API Gateway (FastAPI — Azure Container Apps)             │
│         REST endpoints + WebSocket relay + Auth (JWT / AAD)                │
└──┬──────────────┬──────────────┬──────────────┬──────────────┬─────────────┘
   │              │              │              │              │
   ▼              ▼              ▼              ▼              ▼
Market Data   Strategy       Backtest       AI Service    Risk Engine
Service       Engine         Engine         (Claude API)  Service
(Container    (Container     (Container     (Container    (Container
Apps)         Apps)          Apps — Jobs)   Apps)         Apps)
   │              │              │              │              │
   ▼              ▼              ▼              ▼              ▼
Portfolio     News/Sentiment  Broker         Notification   Config
Service       Service         Connector      Service        Service
   │
   ▼
Azure Service Bus (Event Bus — async decoupling)
   │
   ├── Azure Cache for Redis (hot data, order book state, session state)
   ├── Azure Database for PostgreSQL (trade history, config, strategies)
   ├── Azure Cosmos DB (time-series: OHLCV, tick data, order book snapshots)
   ├── Azure Blob Storage / Data Lake (backtest artifacts, model weights)
   └── Azure Key Vault (broker credentials, API keys, secrets)
```

### Service Boundary Summary

| Service | Responsibility | Scaling |
|---|---|---|
| Market Data Service | WebSocket ingestion, normalization, broadcasting | Horizontal (per provider) |
| Strategy Engine | Signal generation, order signal emission | Horizontal (per strategy) |
| Backtest Engine | Historical simulation, metrics, walk-forward | Azure Container Apps Jobs |
| AI Service | Claude API calls, recommendation generation, regime analysis | On-demand |
| Risk Engine | Pre-trade checks, position limits, drawdown guards | Sidecar per trading session |
| Portfolio Service | Position state, P&L, account snapshots | Single-writer with Redis cache |
| News/Sentiment Service | News ingestion, NLP scoring, entity tagging | Event-driven |
| Broker Connector | Alpaca / Binance order routing, fill tracking | Per broker instance |
| Gateway | Auth, routing, WebSocket relay, rate limiting | Horizontal |

---

## 3. Azure Architecture

### MVP Architecture (Low-Cost, ~$150–$300/month)

```
┌─────────────────────────────────────────────────────────┐
│  Azure Static Web Apps (Free tier — Angular SPA)        │
└─────────────────────────────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────┐
│  Azure Container Apps (Consumption plan)                │
│  - api-gateway (FastAPI)          0.5 vCPU, 1GB         │
│  - market-data-service             0.5 vCPU, 1GB        │
│  - strategy-engine                 0.5 vCPU, 512MB      │
│  - backtest-engine (Jobs)          2 vCPU, 4GB          │
│  - ai-service                      0.25 vCPU, 512MB     │
│  - risk-engine                     0.25 vCPU, 512MB     │
│  - news-service                    0.25 vCPU, 512MB     │
└─────────────────────────────────────────────────────────┘
                          │
┌──────────────┬──────────┴──────────┬────────────────────┐
│              │                     │                    │
▼              ▼                     ▼                    ▼
Azure DB for  Azure Cache          Azure Blob           Azure Key Vault
PostgreSQL    for Redis             Storage              (secrets)
(Flexible     (Basic C1 —          (backtest
Server B1ms)  250MB)               artifacts)
```

**MVP Cost Breakdown**:
- Container Apps (Consumption): ~$50–100/month
- PostgreSQL Flexible Server B1ms: ~$25/month
- Redis Cache Basic C1: ~$17/month
- Blob Storage (100GB): ~$2/month
- Static Web Apps: Free
- Key Vault: ~$0.03/10k ops
- Application Insights: Free up to 5GB/month

### Scale-Up Architecture (Production, ~$600–$1,200/month)

```
Azure Container Apps (Dedicated plan):
  - Dedicated workload profiles for compute-heavy services
  - ACA Jobs with concurrency for parallel backtests
  - Custom domains + managed certificates

Azure Database for PostgreSQL (General Purpose D2s_v3):
  - Read replicas for analytics queries
  - Point-in-time recovery

Azure Cosmos DB (NoSQL / Time-series):
  - Tick data, order book snapshots, OHLCV
  - Multi-region read replicas if needed

Azure Cache for Redis (Standard C2):
  - HA with geo-replication

Azure Service Bus (Standard):
  - Topic/subscription for market events, trade signals, risk alerts

Azure Event Hubs:
  - High-throughput market data ingestion (crypto tick firehose)

Azure Data Lake Storage Gen2:
  - Parquet files for historical market data
  - Backtest result datasets

Azure Monitor + Application Insights:
  - Distributed tracing across all services
  - Custom dashboards for trading metrics

Azure Container Registry:
  - Private Docker image registry

Azure DevOps / GitHub Actions:
  - CI/CD pipelines

Azure Key Vault + Managed Identities:
  - Zero-secret-in-code policy
```

### Key Azure Service Decisions and Tradeoffs

| Decision | Choice | Alternative | Reason |
|---|---|---|---|
| App hosting | Container Apps | AKS | Lower ops overhead, auto-scale, no K8s expertise needed for MVP |
| Relational DB | PostgreSQL Flexible | Azure SQL | Cost, open-source, excellent Pydantic/SQLAlchemy support |
| Time-series | Cosmos DB (NoSQL) | TimescaleDB | Native Azure, global scale, no schema migrations for tick data |
| Message bus | Service Bus | Event Hubs | Service Bus is better for command/reply; Event Hubs for pure firehose |
| Caching | Redis | Azure Cache | De facto standard for hot order book state, session data |
| Backtest jobs | ACA Jobs | Azure Batch | Simpler, container-native, no additional orchestrator |

---

## 4. Angular Frontend Architecture

### Module Structure

```
app/
├── core/                          # Singleton services, loaded once
│   ├── auth/                      # JWT handling, AAD MSAL
│   ├── guards/                    # Route guards (AuthGuard, RoleGuard)
│   ├── interceptors/              # HTTP auth, error handling, retry
│   └── services/                  # WebSocket manager, notification service
│
├── shared/                        # Reusable, dumb components
│   ├── components/                # Chart wrapper, order book widget, data grid
│   ├── directives/                # Sparkline, highlight, scroll anchor
│   ├── pipes/                     # Currency format, symbol lookup, time-ago
│   └── models/                    # TypeScript interfaces mirroring backend schemas
│
├── features/                      # Lazy-loaded feature modules
│   ├── dashboard/                 # Overview: P&L, active strategies, alerts
│   ├── strategy-builder/          # Strategy create/edit/version/compare
│   ├── backtest/                  # Configure, run, view results
│   ├── order-book/                # Level 2 depth chart, tape, imbalance
│   ├── ai-panel/                  # AI recommendations, review/approve flow
│   ├── news-sentiment/            # News feed, sentiment timeline, entity map
│   ├── portfolio/                 # Positions, fills, equity curve
│   ├── risk/                      # Risk dashboard, alerts, kill switch
│   ├── live-trading/              # Orders, executions, session control
│   ├── settings/                  # Account, brokers, API keys, scaling rules
│   └── admin/                     # Users, audit log, system health
│
└── store/                         # NgRx global state
    ├── auth/
    ├── market-data/               # Quotes, OHLCV, order book state
    ├── strategy/                  # Strategy configs, versions
    ├── backtest/                  # Job state, results
    ├── portfolio/                 # Positions, P&L
    ├── risk/                      # Risk metrics, alerts
    └── ai/                        # Recommendations, pending/accepted/rejected
```

### State Management (NgRx)

- **Market Data Store**: Normalized symbol → quote, candle, depth map
- **Strategy Store**: Entities keyed by strategy ID; version history
- **Backtest Store**: Job queue, running jobs, completed results
- **Portfolio Store**: Positions, P&L snapshots, equity curve
- **AI Store**: Recommendations queue with status (pending/approved/rejected/applied)

### WebSocket Architecture (Frontend)

The `WebSocketManagerService` maintains a single persistent connection to the gateway's `/ws` endpoint. Messages are multiplexed by channel type:
- `market.quote.{symbol}` → market data store
- `market.depth.{symbol}` → order book component
- `portfolio.update` → portfolio store
- `risk.alert` → risk store + notification overlay
- `ai.recommendation` → AI store
- `execution.fill` → portfolio + live trading components

### Charts

Use **Lightweight Charts** (TradingView) for OHLCV charts — MIT licensed, performant, zero-dependency. For order book depth visualization use a custom D3.js component. For equity curve and metrics use Chart.js or Recharts.

---

## 5. Python Backend Architecture

### Clean Architecture Layers

```
Domain (core/models/)      — Pure Python dataclasses / Pydantic models
    ↓
Application (services/)    — Business logic, use cases, orchestration
    ↓
Infrastructure (adapters/) — DB repos, broker clients, external APIs
    ↓
Transport (gateway/)       — FastAPI routes, WebSocket handlers
```

### Service Architecture

Each service is a FastAPI application (or pure Python process) deployed as a separate container. They communicate via:
- **Synchronous**: Direct HTTP calls for request/response (inter-service REST)
- **Asynchronous**: Azure Service Bus for fire-and-forget events (trade signals, risk alerts, AI triggers)
- **Streaming**: Redis pub/sub for market data fan-out within a service

### Key Service Implementations

**Market Data Service**
- Alpaca WebSocket client for equities (SIP feed) and crypto
- Polygon.io WebSocket as failover / supplemental
- Binance WebSocket for crypto not on Alpaca
- Normalizes all providers to `UnifiedQuote`, `UnifiedCandle`, `UnifiedOrderBook`
- Redis pub/sub for fan-out to strategy engine and gateway
- Stale data detector: heartbeat check every 5s, reconnect with exponential backoff
- Circuit breaker per provider feed

**Backtesting Engine**
- Pure Python event loop — no live dependencies
- Feeds: `HistoricalDataFeed` (Alpaca data API, Polygon.io historical)
- Event types: `BarEvent`, `TickEvent`, `QuoteEvent`, `DepthEvent`, `NewsEvent`
- Execution model: configurable slippage (fixed bps, volume-weighted, ATR-based)
- Portfolio simulator: tracks cash, positions, open orders
- Metric calculator: Sharpe, Sortino, max drawdown, Calmar, win rate, etc.
- Walk-forward: rolling window parameter re-optimization
- Monte Carlo: bootstrap return series N times, report percentile outcomes

**Strategy Engine**
- Loads strategy configs from DB
- Each strategy is a Python class inheriting `BaseStrategy`
- Receives events from market data via Redis subscription
- Emits `OrderSignal` events to broker connector via Service Bus
- Strategy is paused if risk engine emits a block for that strategy

**AI Service**
- Uses Anthropic Claude API (claude-sonnet-4-6 for analysis tasks)
- Context builder assembles: backtest metrics, live performance, current parameters, regime data
- Calls Claude with structured prompts, parses JSON recommendations
- Stores recommendations in DB with status tracking
- Rate-limited: max 5 recommendation requests per 15 minutes per strategy

---

## 6. Backtesting Engine Design

### Event-Driven Architecture

```
HistoricalDataFeed
      │ emit events in time order
      ▼
  EventQueue (heapq by timestamp)
      │
      ▼
 EventProcessor
  ├── BarEvent → Strategy.on_bar()
  ├── TickEvent → Strategy.on_tick()
  ├── QuoteEvent → Strategy.on_quote()
  ├── DepthEvent → Strategy.on_depth()
  ├── NewsEvent → Strategy.on_news()
  ├── OrderEvent → ExecutionModel.process()
  └── FillEvent → Portfolio.update()
```

### Execution Model Realism

| Factor | Implementation |
|---|---|
| Slippage | Fixed bps, ATR-based, or volume-impact model |
| Spread | Half-spread on market orders (bid for sells, ask for buys) |
| Latency | Configurable delay (0–500ms) added to all fills |
| Fees | Maker/taker by exchange; per-share for equities; tiered crypto |
| Partial fills | Probability model based on order size vs. reported volume |
| Liquidity | Reject/reduce fills if order size > configurable % of bar volume |
| Queue position | FIFO assumption for limit orders at price level |
| Short selling | Configurable: allowed/disallowed, borrow cost |

### Metrics Produced

- Total return, annualized return
- Sharpe ratio (daily, annualized)
- Sortino ratio
- Calmar ratio
- Max drawdown (peak-to-trough, duration)
- Win rate, loss rate
- Profit factor
- Average win/loss, expectancy per trade
- Commission drag
- Exposure % (long/short/net/gross)
- Turnover rate
- PnL by symbol, by strategy version, by market regime
- Rolling 30/90-day performance windows
- Benchmark comparison (SPY for equities, BTC for crypto)

### Walk-Forward Testing

1. Define total history window (e.g., 5 years)
2. Define training window (e.g., 252 trading days) and test window (e.g., 63 days)
3. Slide window forward, re-optimize on training set, test on out-of-sample
4. Report aggregated out-of-sample performance across all folds
5. Detect overfitting: compare in-sample vs out-of-sample Sharpe degradation

---

## 7. Level 2 / Order Book Analysis

### Data Sources

- **Alpaca**: SIP feed Level 2 quotes (best bid/ask + depth) — included in Algo Trader Plus
- **Polygon.io**: Full Level 2 snapshots + real-time depth WebSocket
- **Binance**: 20-level order book via `@depth20` stream + diff stream for updates
- **Coinbase Advanced Trade**: Level 2 subscription via WebSocket

### Data Structure

```python
@dataclass
class OrderBookLevel:
    price: Decimal
    size: Decimal
    num_orders: int  # where available

@dataclass
class OrderBook:
    symbol: str
    exchange: str
    timestamp: datetime
    bids: list[OrderBookLevel]  # sorted desc by price
    asks: list[OrderBookLevel]  # sorted asc by price
    sequence: int               # for diff application

@dataclass
class OrderBookSnapshot:
    book: OrderBook
    mid_price: Decimal
    spread: Decimal
    spread_bps: Decimal
    bid_depth_5: Decimal        # total size within 5 levels
    ask_depth_5: Decimal
    imbalance_ratio: float      # (bid_size - ask_size) / (bid_size + ask_size)
    weighted_mid: Decimal       # VWAP-weighted mid price
```

### Computed Features (Real-Time and Backtest)

| Feature | Formula | Signal Use |
|---|---|---|
| Order Book Imbalance (OBI) | (bid_vol - ask_vol) / (bid_vol + ask_vol) | Directional bias |
| Weighted Mid Price | Σ(bid_size*bid_px + ask_size*ask_px) / Σ(sizes) | Fair value |
| Depth Ratio | bid_depth_N / ask_depth_N | Supply/demand balance |
| Quote Stuffing Score | Δ(order count) / Δ(time) — high without fills | Manipulation detection |
| Spread Percentile | Current spread vs. rolling 20-period | Liquidity quality |
| Volume-at-Touch | Size at best bid / best ask | Immediate liquidity |
| Book Pressure | Rate of change of OBI over 1min rolling window | Short-term momentum |
| Micro-Price | Bid*ask_size + ask*bid_size / (bid_size+ask_size) | Tick-accurate fair value |

### Level 2 in Backtesting

For backtesting, historical order book snapshots (where available from Polygon.io) are fed as `DepthEvent` objects. Where snapshots are unavailable, a synthetic depth model reconstructs approximate book state from tick and quote data using volume and spread assumptions.

---

## 8. AI Recommendation Engine

### Architecture

```
Performance Context Builder
  ├── Latest backtest metrics (last 3 versions)
  ├── Live trade performance (last 30 days)
  ├── Current strategy parameters
  ├── Account size + scaling tier
  ├── Market regime classification
  └── Recent order book behavior patterns
          │
          ▼
    Prompt Assembler (structured JSON context)
          │
          ▼
    Claude API (claude-sonnet-4-6)
          │
          ▼
    Response Parser (structured JSON output)
          │
          ▼
    Recommendation Validator
      ├── Parameter bounds check (within allowed ranges)
      ├── Risk limit sanity check
      ├── Anti-overfitting heuristic
      └── Change magnitude limiter (max 20% param shift per recommendation)
          │
          ▼
    Recommendation Store (DB, status: pending)
          │
          ▼
    User Notification → UI Review Panel
          │
    ┌─────┴─────┐
    ▼           ▼
 Approve     Reject
    │           │
    ▼           ▼
Apply to    Mark rejected
strategy    (keep history)
```

### Recommendation Types

1. **Parameter Adjustment**: Suggest changes to specific strategy parameters (e.g., "increase RSI period from 14 to 18 — current setting is overfit to recent volatility regime")
2. **New Signal Addition**: Suggest adding a new signal component (e.g., "add OBI filter to reduce false entries")
3. **Risk Rule Change**: Suggest tightening/relaxing risk constraints
4. **Strategy Pause**: Suggest pausing a strategy due to degraded live performance
5. **Regime Adaptation**: Suggest switching to a different strategy variant for current market regime
6. **Symbol Addition/Removal**: Suggest expanding or contracting the traded universe

### Safety Guardrails

- All recommendations are pending by default (no auto-apply unless explicitly enabled)
- Auto-apply mode requires a secondary confirmation setting + max-change-per-day limit
- Parameter changes are bounded by `min_value` / `max_value` defined in strategy schema
- No single AI recommendation can change more than 3 parameters simultaneously
- Consecutive recommendations rejected by user trigger a cooldown period
- All recommendations stored with full context for audit

### Regime Detection

Market regimes are classified using:
- Rolling 20-day vs. 252-day volatility ratio (VIX proxy)
- Trend strength (ADX)
- Correlation breakdown detection
- Volume regime (expanding vs. contracting)

Regimes: `trending_bull`, `trending_bear`, `ranging_low_vol`, `ranging_high_vol`, `crisis`

---

## 9. News / Sentiment Analysis

### Data Sources

- **Benzinga News**: Bundled with Alpaca Algo Trader Plus — real-time headlines, earnings, analyst ratings
- **Alpaca News WebSocket**: Real-time news stream filtered by symbol
- **Finnhub**: Supplemental sentiment scores, insider transactions, earnings surprises (optional paid tier)
- **Reddit/StockTwits** (optional): Social sentiment signals via their public APIs

### Processing Pipeline

```
News WebSocket Stream (Alpaca/Benzinga)
          │
          ▼
  News Ingestion Handler
    ├── Deduplication (content hash)
    ├── Entity extraction (symbol, company, sector, event type)
    ├── Timestamp normalization
    └── Source credibility weight
          │
          ▼
  Sentiment Scorer (transformer model — finBERT or claude-haiku-4-5)
    ├── Headline sentiment: positive / negative / neutral [-1.0 to 1.0]
    ├── Impact classification: earnings | macro | regulatory | M&A | insider
    ├── Urgency score: breaking | same-day | background
    └── Recency decay: score × exp(-λ × age_hours)
          │
          ▼
  Symbol Association
    ├── Direct mention (ticker in headline)
    ├── Company name NER → ticker lookup
    ├── Sector/industry inference
    └── Competitor / supply chain inference
          │
          ▼
  Composite Sentiment Signal
    ├── Per-symbol rolling sentiment score (EMA of recent items)
    ├── Per-sector sentiment index
    └── Macro sentiment score
          │
          ▼
  News Event → Service Bus → Strategy Engine
```

### Integration with Strategy Scoring

Each strategy config includes a `news_weight` parameter (0.0–1.0) and a `news_filter_mode`:
- `filter`: Block signals if news sentiment is strongly adverse
- `boost`: Add/subtract from entry score based on sentiment alignment
- `disabled`: Ignore news entirely

The UI shows an explainability card per trade: "News contributed +0.23 to entry score: AAPL earnings beat headline (sentiment: +0.82, weight: 0.28)"

---

## 10. Risk and Scaling Framework

### Risk Tiers by Account Size

| Tier | Account Size | Max Risk/Trade | Max Daily Loss | Max Positions | Strategies |
|---|---|---|---|---|---|
| Micro | <$5,000 | 1.0% | 2.0% | 3 | 1 |
| Small | $5K–$25K | 0.75% | 1.5% | 5 | 2 |
| Medium | $25K–$100K | 0.5% | 1.5% | 10 | 4 |
| Growth | $100K–$500K | 0.5% | 1.25% | 20 | 6 |
| Large | >$500K | 0.25% | 1.0% | 40 | 10+ |

### Position Sizing Methods

1. **Fixed Fractional** (default small account): risk = account × risk_per_trade%, size = risk / stop_distance
2. **Volatility-Adjusted**: size = (account × risk%) / (ATR(14) × atr_multiplier)
3. **Kelly Criterion** (capped at 0.5 Kelly): size based on historical win rate and avg win/loss
4. **Equal Weight**: account / num_positions (simple, good for early stage)

### Auto-Scaling Rules

```python
# Triggered on account snapshot update (daily)
def evaluate_scaling_tier(account_equity: float, config: ScalingConfig) -> ScalingTier:
    # Promote tier if equity exceeds threshold for N consecutive days
    # Demote tier if equity drops below demotion threshold
    # Never promote during open drawdown > 10% from peak
    ...
```

Scaling changes are:
- Applied gradually (25% of delta per week) to avoid abrupt position size jumps
- Always reviewed in UI before full application (alert generated)
- Rolled back automatically if account drops below previous tier threshold

### Risk Engine Pre-Trade Checks

Before any order is submitted, the risk engine validates:
1. Daily loss limit not exceeded
2. Strategy drawdown limit not exceeded
3. Max open positions not exceeded
4. Symbol exposure within limits
5. Sector exposure within limits (equities)
6. Correlated exposure check (e.g., BTC+ETH treated as correlated)
7. Minimum liquidity: order size < X% of 20-day avg volume
8. Spread within acceptable bps for current volatility
9. News filter: no adverse breaking news within last 15 minutes
10. Account minimum-notional: order value >= broker minimum

---

## 11. Database Schema Design

### PostgreSQL (Relational — config, trading, audit)

```sql
-- Core entities (abbreviated, see entities.py for full Pydantic models)

users (id, email, name, role, created_at, last_login)
broker_connections (id, user_id, broker, account_id, account_type,
                   paper_trading, credentials_vault_ref, status)
exchanges (id, name, type, region, supported_assets, fee_schedule)
symbols (id, symbol, name, exchange_id, asset_class, sector,
        currency, min_notional, tick_size, lot_size)

strategies (id, user_id, name, type, description, status,
           created_at, current_version_id)
strategy_versions (id, strategy_id, version, config_json,
                  created_at, created_by, change_summary)
strategy_parameters (id, strategy_version_id, name, type, value,
                    min_value, max_value, description, ui_component)

backtest_jobs (id, user_id, strategy_version_id, status,
              start_date, end_date, symbols, config_json,
              created_at, completed_at, error_message)
backtest_results (id, job_id, metrics_json, equity_curve_blob_url,
                 trades_json, summary_json, created_at)
optimization_runs (id, backtest_job_id, parameter_space_json,
                  method, results_json, best_params_json)

live_sessions (id, user_id, strategy_id, broker_connection_id,
              mode, status, started_at, ended_at)
orders (id, session_id, symbol_id, side, type, quantity,
       limit_price, stop_price, status, broker_order_id,
       submitted_at, filled_at, cancel_reason)
fills (id, order_id, quantity, price, commission, exchange_fee,
      fill_time, liquidity_type)
positions (id, session_id, symbol_id, side, quantity, avg_cost,
          unrealized_pnl, realized_pnl, opened_at, closed_at)
portfolio_snapshots (id, session_id, equity, cash, unrealized_pnl,
                    realized_pnl, drawdown, snapshot_at)

risk_events (id, session_id, event_type, severity, message,
            context_json, action_taken, occurred_at)
ai_recommendations (id, user_id, strategy_id, type, status,
                   context_json, recommendation_json, reasoning,
                   created_at, reviewed_at, applied_at)
news_items (id, headline, body, source, url, published_at,
           sentiment_score, impact_type, urgency)
news_symbol_associations (news_id, symbol_id, relevance_score)
audit_log (id, user_id, entity_type, entity_id, action,
          old_value_json, new_value_json, occurred_at, ip_address)
```

### Cosmos DB (NoSQL — time-series market data)

```json
{
  "id": "AAPL_2024-01-15T14:30:00Z_1m",
  "symbol": "AAPL",
  "interval": "1m",
  "timestamp": "2024-01-15T14:30:00Z",
  "open": 185.20,
  "high": 185.45,
  "low": 185.10,
  "close": 185.38,
  "volume": 125430,
  "vwap": 185.29,
  "trade_count": 312,
  "source": "alpaca"
}

{
  "id": "AAPL_depth_2024-01-15T14:30:05.123Z",
  "symbol": "AAPL",
  "type": "depth_snapshot",
  "timestamp": "2024-01-15T14:30:05.123Z",
  "bids": [{"price": 185.37, "size": 200}, ...],
  "asks": [{"price": 185.38, "size": 350}, ...],
  "imbalance_ratio": 0.23,
  "source": "polygon"
}
```

---

## 12. API Design Examples

### REST — Strategy Management

```
POST   /api/v1/strategies                    # Create strategy
GET    /api/v1/strategies                    # List strategies
GET    /api/v1/strategies/{id}               # Get strategy
PUT    /api/v1/strategies/{id}               # Update (creates new version)
DELETE /api/v1/strategies/{id}               # Soft delete

GET    /api/v1/strategies/{id}/versions      # Version history
GET    /api/v1/strategies/{id}/versions/{v}  # Get specific version
POST   /api/v1/strategies/{id}/activate      # Set as current trading version
POST   /api/v1/strategies/{id}/clone         # Clone with new name
```

### REST — Backtest

```
POST  /api/v1/backtests                      # Submit backtest job
GET   /api/v1/backtests                      # List jobs (with status)
GET   /api/v1/backtests/{id}                 # Job status + progress
GET   /api/v1/backtests/{id}/results         # Full results
GET   /api/v1/backtests/{id}/trades          # Trade log (paginated)
GET   /api/v1/backtests/{id}/equity-curve    # Equity curve data points
POST  /api/v1/backtests/{id}/cancel          # Cancel running job
POST  /api/v1/optimizations                  # Submit parameter sweep
GET   /api/v1/optimizations/{id}/results     # Optimization surface
```

### REST — Live Trading

```
POST  /api/v1/sessions                       # Start trading session
GET   /api/v1/sessions/{id}                  # Session state
DELETE /api/v1/sessions/{id}                 # Stop session (graceful)
POST  /api/v1/sessions/{id}/kill             # Kill switch (immediate)
GET   /api/v1/sessions/{id}/positions        # Current positions
GET   /api/v1/sessions/{id}/orders           # Order history
GET   /api/v1/sessions/{id}/fills            # Fill history
```

### REST — AI Recommendations

```
POST  /api/v1/ai/analyze/{strategy_id}        # Trigger analysis
GET   /api/v1/ai/recommendations              # List all recommendations
GET   /api/v1/ai/recommendations/{id}         # Single recommendation
POST  /api/v1/ai/recommendations/{id}/approve # Approve + apply
POST  /api/v1/ai/recommendations/{id}/reject  # Reject with reason
```

### WebSocket — Gateway `/ws`

```
# Client → Server (subscribe)
{"action": "subscribe", "channels": ["market.quote.AAPL", "market.depth.AAPL", "portfolio.update"]}

# Server → Client (market quote)
{"channel": "market.quote.AAPL", "data": {"symbol": "AAPL", "bid": 185.37, "ask": 185.38, "last": 185.38, "timestamp": "..."}}

# Server → Client (depth update)
{"channel": "market.depth.AAPL", "data": {"bids": [...], "asks": [...], "imbalance": 0.23, "timestamp": "..."}}

# Server → Client (risk alert)
{"channel": "risk.alert", "data": {"severity": "warning", "message": "Daily loss limit 80% consumed", "session_id": "..."}}

# Server → Client (AI recommendation ready)
{"channel": "ai.recommendation", "data": {"id": "rec_123", "strategy_id": "...", "type": "parameter_adjustment", "preview": "Increase RSI period..."}}
```

---

## 13. Folder Structure

### Python Backend

```
trading-platform/backend/
├── core/
│   ├── models/
│   │   ├── entities.py          # All Pydantic domain models
│   │   ├── events.py            # Event types for event bus
│   │   └── enums.py             # AssetClass, OrderSide, StrategyType, etc.
│   ├── events/
│   │   ├── bus.py               # In-process async event bus
│   │   └── service_bus.py       # Azure Service Bus client wrapper
│   ├── messaging/
│   │   ├── redis_pubsub.py      # Redis pub/sub for market data fan-out
│   │   └── schemas.py           # Message envelope schemas
│   ├── config.py                # Pydantic settings (env-based)
│   └── utils/
│       ├── time_utils.py        # Timezone handling, market hours
│       ├── decimal_utils.py     # Safe decimal arithmetic
│       └── retry.py             # Exponential backoff, circuit breaker
│
├── services/
│   ├── market_data/
│   │   ├── __init__.py
│   │   ├── main.py              # FastAPI app for this service
│   │   ├── stream_manager.py    # WebSocket connection lifecycle
│   │   ├── normalizer.py        # Provider → unified schema
│   │   ├── stale_detector.py    # Heartbeat + stale data detection
│   │   └── providers/
│   │       ├── base.py          # Abstract provider interface
│   │       ├── alpaca.py        # Alpaca WebSocket + REST client
│   │       ├── polygon.py       # Polygon.io WebSocket + REST client
│   │       └── binance.py       # Binance WebSocket client
│   │
│   ├── backtest/
│   │   ├── __init__.py
│   │   ├── main.py              # FastAPI app (job submission/status)
│   │   ├── engine.py            # Main backtest orchestrator
│   │   ├── event_loop.py        # Event-driven simulation loop
│   │   ├── portfolio.py         # Paper portfolio tracker
│   │   ├── execution_model.py   # Slippage, fees, partial fills
│   │   ├── metrics.py           # Performance metric calculations
│   │   ├── walk_forward.py      # Walk-forward testing
│   │   ├── monte_carlo.py       # Monte Carlo simulation
│   │   ├── optimization.py      # Parameter sweep / grid/Bayesian
│   │   └── data_feeds/
│   │       ├── base.py
│   │       ├── alpaca_feed.py
│   │       └── polygon_feed.py
│   │
│   ├── strategy/
│   │   ├── __init__.py
│   │   ├── main.py              # FastAPI app
│   │   ├── base.py              # BaseStrategy abstract class
│   │   ├── registry.py          # Strategy class registration
│   │   ├── executor.py          # Live strategy execution loop
│   │   ├── loader.py            # Load strategy from DB config
│   │   └── types/
│   │       ├── momentum.py      # RSI, MACD, breakout variants
│   │       ├── mean_reversion.py
│   │       ├── order_book_imbalance.py
│   │       ├── sentiment.py
│   │       └── hybrid.py        # AI-scored multi-signal
│   │
│   ├── risk/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── engine.py            # Pre-trade risk checks
│   │   ├── sizing.py            # Position sizing methods
│   │   ├── limits.py            # Limit configuration + evaluation
│   │   └── scaling.py           # Account growth tier management
│   │
│   ├── ai/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── recommendation_engine.py  # Orchestrates Claude API calls
│   │   ├── context_builder.py        # Assembles analysis context
│   │   ├── prompts.py                # Prompt templates
│   │   ├── response_parser.py        # Parse + validate Claude responses
│   │   └── regime_classifier.py      # Market regime detection
│   │
│   ├── news/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── ingestion.py         # News stream handlers
│   │   ├── scorer.py            # Sentiment scoring (finBERT)
│   │   ├── entity_extractor.py  # NER for symbols/companies
│   │   └── signal_builder.py    # Composite signal + decay
│   │
│   ├── portfolio/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── tracker.py           # Live position + P&L tracking
│   │   └── snapshots.py         # Periodic account snapshots
│   │
│   ├── broker/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── order_manager.py     # Order lifecycle management
│   │   └── connectors/
│   │       ├── base.py
│   │       ├── alpaca.py        # Alpaca trading API
│   │       └── binance.py       # Binance trading API
│   │
│   └── gateway/
│       ├── __init__.py
│       ├── main.py              # Main API gateway
│       ├── websocket_relay.py   # WS multiplexer
│       ├── middleware/
│       │   ├── auth.py
│       │   └── rate_limit.py
│       └── routers/
│           ├── strategies.py
│           ├── backtests.py
│           ├── market_data.py
│           ├── portfolio.py
│           ├── risk.py
│           ├── ai.py
│           └── news.py
│
├── tests/
│   ├── unit/
│   └── integration/
├── pyproject.toml
├── docker-compose.yml
└── Dockerfile.base
```

### Angular Frontend

```
trading-platform/frontend/
├── src/
│   ├── app/
│   │   ├── core/
│   │   │   ├── auth/
│   │   │   │   ├── auth.service.ts
│   │   │   │   ├── token.service.ts
│   │   │   │   └── models/
│   │   │   ├── guards/
│   │   │   │   ├── auth.guard.ts
│   │   │   │   └── role.guard.ts
│   │   │   ├── interceptors/
│   │   │   │   ├── auth.interceptor.ts
│   │   │   │   └── error.interceptor.ts
│   │   │   └── services/
│   │   │       ├── websocket.service.ts  # WebSocket manager
│   │   │       └── notification.service.ts
│   │   │
│   │   ├── shared/
│   │   │   ├── components/
│   │   │   │   ├── tradingview-chart/
│   │   │   │   ├── order-book-depth/
│   │   │   │   ├── metric-card/
│   │   │   │   ├── trade-table/
│   │   │   │   └── strategy-param-editor/
│   │   │   ├── models/
│   │   │   │   ├── strategy.model.ts
│   │   │   │   ├── backtest.model.ts
│   │   │   │   ├── market-data.model.ts
│   │   │   │   └── ai-recommendation.model.ts
│   │   │   └── pipes/
│   │   │       ├── currency-format.pipe.ts
│   │   │       └── time-ago.pipe.ts
│   │   │
│   │   ├── features/
│   │   │   ├── dashboard/
│   │   │   │   ├── dashboard.component.ts
│   │   │   │   ├── dashboard.component.html
│   │   │   │   └── widgets/
│   │   │   ├── strategy-builder/
│   │   │   │   ├── strategy-builder.component.ts
│   │   │   │   ├── strategy-form/
│   │   │   │   ├── parameter-panel/
│   │   │   │   └── version-history/
│   │   │   ├── backtest/
│   │   │   │   ├── backtest-config/
│   │   │   │   ├── backtest-results/
│   │   │   │   ├── equity-curve/
│   │   │   │   └── trade-log/
│   │   │   ├── order-book/
│   │   │   │   ├── depth-chart/
│   │   │   │   └── time-and-sales/
│   │   │   ├── ai-panel/
│   │   │   │   ├── recommendation-list/
│   │   │   │   └── recommendation-detail/
│   │   │   ├── portfolio/
│   │   │   ├── risk/
│   │   │   └── settings/
│   │   │
│   │   └── store/
│   │       ├── market-data/
│   │       │   ├── market-data.actions.ts
│   │       │   ├── market-data.reducer.ts
│   │       │   ├── market-data.effects.ts
│   │       │   └── market-data.selectors.ts
│   │       ├── strategy/
│   │       ├── backtest/
│   │       ├── portfolio/
│   │       ├── risk/
│   │       └── ai/
│   │
│   ├── environments/
│   │   ├── environment.ts
│   │   └── environment.prod.ts
│   ├── main.ts
│   └── styles.scss
├── angular.json
├── package.json
└── tsconfig.json
```

---

## 14. MVP Roadmap (Months 1–3)

### Month 1: Foundation
- [ ] Repository setup, monorepo structure, CI/CD pipeline (GitHub Actions)
- [ ] Docker Compose for local development (all services)
- [ ] PostgreSQL schema + Alembic migrations
- [ ] Core Pydantic models (all entities)
- [ ] FastAPI gateway skeleton with JWT auth
- [ ] Alpaca data provider (REST + WebSocket)
- [ ] Basic Angular app shell (routing, auth, layout)
- [ ] WebSocket relay from gateway to Angular
- [ ] Paper trading only mode enforced

### Month 2: Backtesting + Strategy Foundation
- [ ] Event-driven backtest engine (bar/candle granularity)
- [ ] Execution model with slippage/fees
- [ ] Backtest performance metrics
- [ ] Strategy base class + 2 example strategies (momentum, mean reversion)
- [ ] Strategy configuration UI (Angular)
- [ ] Backtest launch + results view (Angular)
- [ ] Equity curve chart component
- [ ] Risk engine foundation (pre-trade checks, position limits)
- [ ] Basic position sizing (fixed fractional)
- [ ] Deploy MVP to Azure Container Apps

### Month 3: Live Data + AI + Polish
- [ ] Order book (Level 2) streaming via Alpaca + Polygon
- [ ] Order book depth chart component
- [ ] News ingestion from Alpaca/Benzinga
- [ ] Basic sentiment scoring
- [ ] AI recommendation engine (Claude integration)
- [ ] AI panel in Angular (review/approve flow)
- [ ] Paper trading session management
- [ ] Portfolio dashboard (positions, P&L)
- [ ] Risk dashboard with daily loss meter
- [ ] Scaling tier configuration in settings

---

## 15. Phase 2 Roadmap (Months 4–9)

### Month 4–5: Advanced Backtesting
- Walk-forward testing
- Monte Carlo simulation
- Parameter optimization (grid + Bayesian)
- Tick-level backtesting where data available
- Level 2 data in backtesting (Polygon historical depth)

### Month 5–6: Crypto Integration
- Binance WebSocket + REST connector
- Crypto strategy types
- Crypto-specific risk rules (24/7 markets, higher volatility)
- Cross-asset portfolio management

### Month 6–7: Advanced AI Features
- Regime-specific strategy recommendations
- Automated parameter drift detection
- AI-generated strategy blueprints
- Performance degradation alerts

### Month 7–8: Live Trading (Gated)
- Live trading mode with multiple confirmation steps
- Enhanced order management (bracket orders, OCO)
- Real-time P&L streaming
- Full audit trail
- Emergency kill switch

### Month 8–9: Scale + Production Hardening
- Load testing and performance optimization
- Auto-scaling tier promotion/demotion
- Advanced news/sentiment signals
- Multi-user support with RBAC
- Azure Data Lake for cold market data storage
- Full monitoring dashboard (Application Insights)

---

## 16. Key Risks and Mitigation

| Risk | Severity | Mitigation |
|---|---|---|
| Data provider outage (Alpaca) | High | Polygon.io as fallback; circuit breaker + stale data alerts |
| AI recommendation causes bad trade | High | Recommendation mode default; bounded parameter changes; human approval |
| Overfitting in backtesting | High | Walk-forward mandatory for live strategies; in-sample vs OOS Sharpe check |
| Look-ahead bias in backtest | Critical | Strict timestamp discipline; no future data in event handler; unit tests |
| Runaway loss in live trading | Critical | Daily loss hard stop; kill switch; paper-first enforced |
| WebSocket disconnection during live session | High | Automatic reconnect with exponential backoff; heartbeat; position reconciliation on reconnect |
| Azure service cost overrun | Medium | Budget alerts; Consumption plan auto-scales to zero; feature flags for expensive services |
| Broker API key compromise | Critical | Key Vault; managed identities; no secrets in code or env files in git |
| Order duplication on reconnect | High | Idempotency keys on orders; broker order ID deduplication |
| Strategy config drift vs. live behavior | Medium | Strategy versioning; config-in-DB; strategy hash validation on session start |

---

## 17. Example Strategy Configuration JSON

```json
{
  "strategy_id": "strat_01j8k2m",
  "name": "RSI Mean Reversion + OBI Filter",
  "version": 3,
  "type": "mean_reversion",
  "status": "active",
  "description": "Buys oversold conditions confirmed by order book imbalance bias, exits on mean reversion target or stop",

  "universe": {
    "asset_class": "equity",
    "symbols": ["AAPL", "MSFT", "NVDA", "AMD", "TSLA"],
    "max_concurrent_symbols": 3,
    "selection_method": "manual"
  },

  "sessions": {
    "market_hours_only": true,
    "no_trade_window_open_minutes": 15,
    "no_trade_window_close_minutes": 30,
    "timezone": "America/New_York"
  },

  "entry_rules": {
    "primary_signal": {
      "type": "rsi_oversold",
      "period": 14,
      "threshold": 30,
      "confirmation_bars": 1
    },
    "filters": [
      {
        "type": "order_book_imbalance",
        "min_imbalance": 0.15,
        "direction": "positive",
        "lookback_seconds": 30
      },
      {
        "type": "spread_filter",
        "max_spread_bps": 10
      },
      {
        "type": "volume_filter",
        "min_relative_volume": 0.8
      }
    ],
    "news_filter": {
      "enabled": true,
      "weight": 0.25,
      "mode": "filter",
      "block_on_negative_sentiment_below": -0.5,
      "lookback_minutes": 30
    },
    "min_entry_score": 0.65
  },

  "exit_rules": {
    "take_profit": {
      "type": "percent",
      "value": 1.5
    },
    "stop_loss": {
      "type": "atr_based",
      "atr_period": 14,
      "atr_multiplier": 1.5,
      "min_stop_percent": 0.5
    },
    "trailing_stop": {
      "enabled": true,
      "activation_percent": 0.75,
      "trail_percent": 0.5
    },
    "time_exit": {
      "enabled": true,
      "max_hold_minutes": 240
    },
    "rsi_exit": {
      "enabled": true,
      "exit_above": 55
    }
  },

  "risk": {
    "risk_per_trade_percent": 0.75,
    "sizing_method": "volatility_adjusted",
    "atr_period": 14,
    "atr_risk_multiplier": 1.5,
    "max_position_percent_of_account": 10.0,
    "max_open_positions": 3,
    "max_sector_exposure_percent": 30.0
  },

  "data_sources": {
    "use_level2": true,
    "level2_depth_levels": 10,
    "use_news": true,
    "use_candles": true,
    "candle_interval": "5m",
    "use_tick_data": false
  },

  "scaling_overrides": {
    "micro_tier": { "max_open_positions": 1, "risk_per_trade_percent": 1.0 },
    "small_tier": { "max_open_positions": 2, "risk_per_trade_percent": 0.75 },
    "medium_tier": { "max_open_positions": 3, "risk_per_trade_percent": 0.5 }
  },

  "ai_assistance": {
    "auto_apply_recommendations": false,
    "max_auto_change_per_day": 0,
    "recommendation_frequency_hours": 24
  },

  "metadata": {
    "created_at": "2024-03-01T10:00:00Z",
    "updated_at": "2024-03-15T14:22:00Z",
    "created_by": "user_01j8k",
    "tags": ["mean_reversion", "equity", "intraday", "level2"]
  }
}
```

---

## 18. Example AI Recommendation Payload

```json
{
  "recommendation_id": "rec_01j9x4p",
  "strategy_id": "strat_01j8k2m",
  "strategy_version": 3,
  "type": "parameter_adjustment",
  "status": "pending",
  "priority": "medium",

  "title": "Increase RSI period and relax entry threshold",
  "summary": "Current RSI(14) threshold of 30 is generating excessive false entries in the current low-volatility regime. Suggest RSI(18) with threshold 32 to reduce noise.",

  "reasoning": "Analysis of the last 30 days of live performance shows win rate has dropped from 58% (backtest) to 41% (live), which is consistent with RSI overshooting in low-ATR conditions. The current entry threshold is too sensitive. The order book imbalance filter is working as intended (filtering ~28% of signals), but RSI is still triggering on minor dips. Walk-forward analysis on the past 90 days suggests RSI(18) with threshold 32 reduces signal count by 22% while improving win rate by approximately 8% on out-of-sample data.",

  "evidence": {
    "live_performance_30d": {
      "win_rate": 0.41,
      "expectancy_per_trade": -0.0023,
      "sharpe_ratio": -0.18,
      "total_trades": 34
    },
    "backtest_with_proposed_params": {
      "win_rate": 0.61,
      "expectancy_per_trade": 0.0089,
      "sharpe_ratio": 1.42,
      "total_trades_reduction_percent": 22,
      "walk_forward_validation": {
        "in_sample_sharpe": 1.68,
        "out_of_sample_sharpe": 1.31,
        "degradation_ratio": 0.78,
        "verdict": "acceptable"
      }
    },
    "regime_context": {
      "current_regime": "ranging_low_vol",
      "vix_percentile": 22,
      "recommendation_basis": "Low volatility regimes show RSI false positives at threshold 30; validated across 3 of 4 walk-forward folds"
    }
  },

  "proposed_changes": [
    {
      "parameter": "entry_rules.primary_signal.period",
      "current_value": 14,
      "proposed_value": 18,
      "change_percent": 28.6,
      "within_bounds": true,
      "bounds": {"min": 8, "max": 30}
    },
    {
      "parameter": "entry_rules.primary_signal.threshold",
      "current_value": 30,
      "proposed_value": 32,
      "change_percent": 6.7,
      "within_bounds": true,
      "bounds": {"min": 20, "max": 40}
    }
  ],

  "risk_assessment": {
    "overfitting_risk": "low",
    "parameter_change_magnitude": "moderate",
    "backtest_validation_status": "walk_forward_confirmed",
    "auto_apply_eligible": false,
    "reason_not_auto_eligible": "User has auto_apply disabled"
  },

  "explainability": {
    "primary_driver": "live_vs_backtest_win_rate_divergence",
    "supporting_signals": ["low_volatility_regime", "excessive_signal_frequency"],
    "confidence": 0.74,
    "model": "claude-sonnet-4-6",
    "context_tokens_used": 4812
  },

  "created_at": "2024-03-15T16:30:00Z",
  "expires_at": "2024-03-22T16:30:00Z"
}
```

---

## 19. Example Backtest Result Payload

```json
{
  "job_id": "bt_01j9r3k",
  "strategy_id": "strat_01j8k2m",
  "strategy_version": 3,
  "status": "completed",

  "config": {
    "start_date": "2022-01-01",
    "end_date": "2023-12-31",
    "initial_capital": 10000.0,
    "symbols": ["AAPL", "MSFT", "NVDA", "AMD", "TSLA"],
    "data_granularity": "5m",
    "use_level2": false,
    "commission_model": "per_share_0.005",
    "slippage_model": "fixed_2bps"
  },

  "summary_metrics": {
    "total_return_percent": 31.4,
    "annualized_return_percent": 14.8,
    "sharpe_ratio": 1.38,
    "sortino_ratio": 1.91,
    "calmar_ratio": 1.24,
    "max_drawdown_percent": 11.9,
    "max_drawdown_duration_days": 34,
    "win_rate": 0.582,
    "loss_rate": 0.418,
    "profit_factor": 1.74,
    "avg_win_percent": 1.34,
    "avg_loss_percent": -0.76,
    "expectancy_per_trade": 0.0089,
    "total_trades": 312,
    "avg_trades_per_day": 0.63,
    "avg_holding_minutes": 87,
    "gross_profit": 5820.0,
    "gross_loss": -3340.0,
    "net_profit": 3140.0,
    "commission_total": 184.0,
    "commission_drag_percent": 1.84,
    "avg_exposure_percent": 18.3,
    "turnover_annualized": 4.2,
    "benchmark_return_percent": 24.1,
    "alpha": 0.073
  },

  "per_symbol": [
    {"symbol": "AAPL", "trades": 74, "net_pnl": 920.0, "win_rate": 0.61, "sharpe": 1.52},
    {"symbol": "NVDA", "trades": 58, "net_pnl": 1140.0, "win_rate": 0.64, "sharpe": 1.78},
    {"symbol": "TSLA", "trades": 91, "net_pnl": 480.0, "win_rate": 0.53, "sharpe": 0.91},
    {"symbol": "MSFT", "trades": 62, "net_pnl": 720.0, "win_rate": 0.60, "sharpe": 1.44},
    {"symbol": "AMD",  "trades": 27, "net_pnl": -120.0,"win_rate": 0.44, "sharpe": -0.23}
  ],

  "regime_analysis": [
    {"regime": "trending_bull",    "periods": 6, "sharpe": 1.82, "win_rate": 0.64},
    {"regime": "ranging_low_vol",  "periods": 8, "sharpe": 0.94, "win_rate": 0.54},
    {"regime": "ranging_high_vol", "periods": 4, "sharpe": 1.41, "win_rate": 0.61},
    {"regime": "trending_bear",    "periods": 2, "sharpe": 0.31, "win_rate": 0.47}
  ],

  "monthly_returns": [
    {"month": "2022-01", "return_percent": 1.2},
    {"month": "2022-02", "return_percent": -0.8},
    {"month": "2022-03", "return_percent": 2.4}
  ],

  "equity_curve_url": "https://storage.blob.core.windows.net/backtest-artifacts/bt_01j9r3k/equity_curve.json",
  "trades_url": "https://storage.blob.core.windows.net/backtest-artifacts/bt_01j9r3k/trades.parquet",

  "risk_warnings": [
    {
      "type": "regime_sensitivity",
      "message": "Strategy underperforms significantly in trending_bear regime (Sharpe 0.31). Consider adding regime filter or bear-specific exit rules.",
      "severity": "warning"
    },
    {
      "type": "symbol_concentration",
      "message": "AMD shows negative alpha (-0.23 Sharpe). Consider removing from universe.",
      "severity": "info"
    }
  ],

  "completed_at": "2024-03-15T14:22:31Z",
  "duration_seconds": 47.3
}
```

---

## 20. Step-by-Step Implementation Plan

### Sprint 0 (Week 1–2): Infrastructure Setup
1. Create GitHub repo with monorepo structure
2. Set up Azure subscription + resource group + Key Vault
3. Create Azure Container Registry
4. Write Docker Compose for local dev (all services + Redis + PostgreSQL)
5. Set up GitHub Actions CI pipeline (lint, test, build images)
6. Create PostgreSQL schema with Alembic migrations
7. Configure Azure Static Web Apps for Angular
8. Create base Angular app with routing and layout scaffold
9. Set up Application Insights for logging

### Sprint 1 (Week 3–4): Market Data Layer
1. Implement Alpaca WebSocket client (equities + crypto)
2. Implement normalizer (Alpaca → UnifiedQuote, UnifiedCandle, UnifiedOrderBook)
3. Implement Redis pub/sub fan-out for normalized data
4. Implement stale data detector with reconnect logic
5. Implement FastAPI market data service endpoints
6. Implement Angular WebSocket service (connects to gateway)
7. Build live quote display component in Angular dashboard
8. Write unit tests for normalizer + stale detector

### Sprint 2 (Week 5–7): Backtesting Engine
1. Implement event types and event queue
2. Implement historical data feed (Alpaca data API)
3. Implement portfolio simulator (positions, cash, P&L)
4. Implement execution model (slippage, fees, partial fills)
5. Implement base strategy class with event handlers
6. Implement RSI mean reversion strategy (first example)
7. Implement performance metrics calculator
8. Expose backtest job submission via FastAPI
9. Implement Angular backtest config screen
10. Implement equity curve chart component
11. Write comprehensive backtest engine tests (look-ahead bias detection)

### Sprint 3 (Week 8–9): Strategy Engine + Risk
1. Implement strategy registry + loader from DB config
2. Implement strategy executor (live event loop)
3. Implement risk engine (pre-trade checks)
4. Implement position sizing (fixed fractional + volatility-adjusted)
5. Implement scaling tier evaluator
6. Build Angular strategy builder UI (full parameter editing)
7. Implement strategy versioning (save, compare, activate)
8. Build risk dashboard with daily loss meter

### Sprint 4 (Week 10–11): Level 2 + Order Book
1. Implement Polygon.io WebSocket Level 2 client
2. Implement order book state manager (apply diffs to snapshot)
3. Compute OBI, spread, depth ratio features
4. Integrate Level 2 signals into strategy entry filter
5. Build Angular order book depth chart (bids/asks visualization)
6. Implement Level 2 backtest feed from Polygon historical data

### Sprint 5 (Week 12–13): AI + News
1. Integrate Claude API for recommendation engine
2. Implement context builder (backtest metrics + live performance + regime)
3. Implement response parser + validator
4. Build Angular AI panel (pending/approved/rejected recommendations)
5. Implement approve/reject API endpoints
6. Implement Alpaca/Benzinga news WebSocket ingestion
7. Implement finBERT sentiment scoring (or Claude Haiku for simpler pipeline)
8. Implement symbol association and composite sentiment signal
9. Integrate news filter into strategy entry rules
10. Build news/sentiment panel in Angular

### Sprint 6 (Week 14–15): Paper Trading + Portfolio
1. Implement Alpaca paper trading connector
2. Implement order manager (submit, track, cancel)
3. Implement fill handler → portfolio tracker
4. Implement portfolio snapshot scheduler
5. Build Angular live positions view
6. Build portfolio P&L dashboard
7. Implement kill switch API + UI button
8. End-to-end paper trading test with real Alpaca paper account

### Sprint 7 (Week 16): Polish + Production Hardening
1. Add rate limiting to gateway
2. Add comprehensive error handling + structured logging
3. Add Azure Monitor alerts (error rate, latency, cost)
4. Performance testing (WebSocket throughput, backtest speed)
5. Security review (auth, secrets, API key storage)
6. Documentation: README, API docs (auto-generated from FastAPI)
7. Final Azure deployment + smoke testing
8. User acceptance testing (paper trading, full strategy lifecycle)
