-- AlgoTrade AI — Initial Database Schema
-- Runs once on first container start (docker-entrypoint-initdb.d)

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ── Users ──────────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS users (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    email           TEXT NOT NULL UNIQUE,
    name            TEXT NOT NULL,
    role            TEXT NOT NULL DEFAULT 'trader',
    password_hash   TEXT NOT NULL,
    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_login      TIMESTAMPTZ
);

-- ── Broker Connections ─────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS broker_connections (
    id                      UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id                 UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    broker                  TEXT NOT NULL,
    account_id              TEXT NOT NULL,
    account_type            TEXT NOT NULL,
    paper_trading           BOOLEAN NOT NULL DEFAULT TRUE,
    credentials_vault_ref   TEXT NOT NULL,
    status                  TEXT NOT NULL DEFAULT 'connected',
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_verified_at        TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS user_workspace_preferences (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id             UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    default_landing     TEXT NOT NULL DEFAULT 'dashboard',
    density             TEXT NOT NULL DEFAULT 'comfortable',
    chart_preset        TEXT NOT NULL DEFAULT 'execution',
    theme_preference    TEXT NOT NULL DEFAULT 'auto',
    watch_symbols       JSONB NOT NULL DEFAULT '[]',
    notifications       JSONB NOT NULL DEFAULT '{}',
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_user_workspace_preferences_user UNIQUE (user_id)
);

-- ── Strategies ─────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS strategies (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id             UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name                TEXT NOT NULL,
    type                TEXT NOT NULL,
    description         TEXT NOT NULL DEFAULT '',
    status              TEXT NOT NULL DEFAULT 'draft',
    current_version_id  UUID,
    tags                TEXT[] NOT NULL DEFAULT '{}',
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS strategy_versions (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    strategy_id     UUID NOT NULL REFERENCES strategies(id) ON DELETE CASCADE,
    version         INT NOT NULL,
    config          JSONB NOT NULL,
    parameters      JSONB NOT NULL DEFAULT '[]',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_by      UUID NOT NULL REFERENCES users(id),
    change_summary  TEXT NOT NULL DEFAULT '',
    config_hash     TEXT NOT NULL DEFAULT '',
    UNIQUE (strategy_id, version)
);

-- ── Backtest Jobs ──────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS backtest_jobs (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id             UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    strategy_id         UUID NOT NULL REFERENCES strategies(id) ON DELETE CASCADE,
    strategy_version_id UUID NOT NULL REFERENCES strategy_versions(id) ON DELETE CASCADE,
    config              JSONB NOT NULL,
    status              TEXT NOT NULL DEFAULT 'queued',
    progress_percent    FLOAT NOT NULL DEFAULT 0.0,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at          TIMESTAMPTZ,
    completed_at        TIMESTAMPTZ,
    error_message       TEXT
);

CREATE TABLE IF NOT EXISTS backtest_results (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    job_id              UUID NOT NULL UNIQUE REFERENCES backtest_jobs(id) ON DELETE CASCADE,
    strategy_id         UUID NOT NULL,
    strategy_version    INT NOT NULL DEFAULT 0,
    metrics             JSONB NOT NULL DEFAULT '{}',
    equity_curve        JSONB NOT NULL DEFAULT '[]',
    trade_records       JSONB NOT NULL DEFAULT '[]',
    per_symbol_metrics  JSONB NOT NULL DEFAULT '[]',
    monthly_returns     JSONB NOT NULL DEFAULT '[]',
    risk_warnings       JSONB NOT NULL DEFAULT '[]',
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS optimization_runs (
    id                           UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id                      UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    strategy_id                  UUID NOT NULL REFERENCES strategies(id) ON DELETE CASCADE,
    strategy_version_id          UUID REFERENCES strategy_versions(id) ON DELETE SET NULL,
    strategy_version             INT,
    resulting_strategy_version_id UUID REFERENCES strategy_versions(id) ON DELETE SET NULL,
    resulting_strategy_version   INT,
    method                       TEXT NOT NULL,
    status                       TEXT NOT NULL DEFAULT 'running',
    objective                    TEXT,
    start_date                   TEXT,
    end_date                     TEXT,
    symbols                      JSONB NOT NULL DEFAULT '[]',
    data_granularity             TEXT,
    initial_capital              FLOAT,
    n_trials                     INT,
    max_iterations               INT,
    walk_forward_folds           INT,
    apply_best                   BOOLEAN,
    best_metrics                 JSONB NOT NULL DEFAULT '{}',
    validation_metrics           JSONB NOT NULL DEFAULT '{}',
    error_message                TEXT,
    created_at                   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at                   TIMESTAMPTZ,
    completed_at                 TIMESTAMPTZ
);

-- ── Live Sessions / Orders ─────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS live_sessions (
    id                      UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id                 UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    strategy_id             UUID NOT NULL REFERENCES strategies(id) ON DELETE CASCADE,
    strategy_version_id     UUID NOT NULL REFERENCES strategy_versions(id) ON DELETE CASCADE,
    broker_connection_id    UUID NOT NULL REFERENCES broker_connections(id),
    mode                    TEXT NOT NULL DEFAULT 'paper',
    status                  TEXT NOT NULL DEFAULT 'starting',
    started_at              TIMESTAMPTZ,
    ended_at                TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS orders (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id          UUID NOT NULL REFERENCES live_sessions(id) ON DELETE CASCADE,
    symbol              TEXT NOT NULL,
    side                TEXT NOT NULL,
    type                TEXT NOT NULL,
    quantity            NUMERIC NOT NULL,
    limit_price         NUMERIC,
    stop_price          NUMERIC,
    time_in_force       TEXT NOT NULL DEFAULT 'day',
    status              TEXT NOT NULL DEFAULT 'pending',
    broker_order_id     TEXT,
    client_order_id     TEXT NOT NULL,
    submitted_at        TIMESTAMPTZ,
    filled_at           TIMESTAMPTZ,
    filled_quantity     NUMERIC NOT NULL DEFAULT 0,
    avg_fill_price      NUMERIC,
    cancel_reason       TEXT,
    strategy_signal     JSONB NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS live_portfolio_snapshots (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id             UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    session_id          UUID NOT NULL REFERENCES live_sessions(id) ON DELETE CASCADE,
    broker_connection_id UUID NOT NULL REFERENCES broker_connections(id) ON DELETE CASCADE,
    strategy_id         UUID REFERENCES strategies(id) ON DELETE SET NULL,
    strategy_version_id UUID REFERENCES strategy_versions(id) ON DELETE SET NULL,
    account             JSONB NOT NULL DEFAULT '{}',
    positions           JSONB NOT NULL DEFAULT '[]',
    metrics             JSONB NOT NULL DEFAULT '{}',
    equity              NUMERIC NOT NULL DEFAULT 0,
    cash                NUMERIC NOT NULL DEFAULT 0,
    buying_power        NUMERIC NOT NULL DEFAULT 0,
    portfolio_value     NUMERIC NOT NULL DEFAULT 0,
    gross_market_value  NUMERIC NOT NULL DEFAULT 0,
    net_market_value    NUMERIC NOT NULL DEFAULT 0,
    unrealized_pnl      NUMERIC NOT NULL DEFAULT 0,
    open_position_count INT NOT NULL DEFAULT 0,
    open_order_count    INT NOT NULL DEFAULT 0,
    snapshot_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS live_fills (
    id                      UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id                 UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    session_id              UUID NOT NULL REFERENCES live_sessions(id) ON DELETE CASCADE,
    order_id                UUID NOT NULL REFERENCES orders(id) ON DELETE CASCADE,
    broker_connection_id    UUID NOT NULL REFERENCES broker_connections(id) ON DELETE CASCADE,
    strategy_id             UUID REFERENCES strategies(id) ON DELETE SET NULL,
    strategy_version_id     UUID REFERENCES strategy_versions(id) ON DELETE SET NULL,
    broker_order_id         TEXT,
    symbol                  TEXT NOT NULL,
    side                    TEXT NOT NULL,
    quantity                NUMERIC NOT NULL DEFAULT 0,
    price                   NUMERIC NOT NULL DEFAULT 0,
    notional                NUMERIC NOT NULL DEFAULT 0,
    cumulative_quantity     NUMERIC NOT NULL DEFAULT 0,
    cumulative_avg_fill_price NUMERIC,
    liquidity_type          TEXT NOT NULL DEFAULT 'unknown',
    filled_at               TIMESTAMPTZ NOT NULL,
    observed_at             TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS live_rebalance_plans (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id             UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    session_id          UUID NOT NULL REFERENCES live_sessions(id) ON DELETE CASCADE,
    strategy_id         UUID NOT NULL REFERENCES strategies(id) ON DELETE CASCADE,
    strategy_version_id UUID REFERENCES strategy_versions(id) ON DELETE SET NULL,
    status              TEXT NOT NULL DEFAULT 'staged',
    data_granularity    TEXT,
    snapshot_timestamp  TIMESTAMPTZ,
    rebalance_month     TEXT,
    ranked_universe_size INT NOT NULL DEFAULT 0,
    selected_count      INT NOT NULL DEFAULT 0,
    target_position_pct NUMERIC NOT NULL DEFAULT 0,
    configured_symbols  JSONB NOT NULL DEFAULT '[]',
    missing_symbols     JSONB NOT NULL DEFAULT '[]',
    targets             JSONB NOT NULL DEFAULT '[]',
    notes               JSONB NOT NULL DEFAULT '[]',
    staged_at           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    queued_at           TIMESTAMPTZ,
    queued_for_release_at TIMESTAMPTZ,
    approved_at         TIMESTAMPTZ,
    released_at         TIMESTAMPTZ,
    rejected_at         TIMESTAMPTZ,
    rejection_reason    TEXT,
    approval_error      TEXT,
    release_error       TEXT
);

CREATE TABLE IF NOT EXISTS live_rebalance_plan_items (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    plan_id             UUID NOT NULL REFERENCES live_rebalance_plans(id) ON DELETE CASCADE,
    sequence            INT NOT NULL DEFAULT 0,
    symbol              TEXT NOT NULL,
    side                TEXT NOT NULL,
    quantity            NUMERIC NOT NULL DEFAULT 0,
    reason              TEXT NOT NULL DEFAULT '',
    current_quantity    NUMERIC NOT NULL DEFAULT 0,
    target_quantity     NUMERIC NOT NULL DEFAULT 0,
    last_price          NUMERIC,
    status              TEXT NOT NULL DEFAULT 'staged',
    submitted_order_id  UUID REFERENCES orders(id) ON DELETE SET NULL,
    submitted_at        TIMESTAMPTZ,
    result_message      TEXT,
    CONSTRAINT uq_live_rebalance_plan_items_plan_sequence UNIQUE (plan_id, sequence)
);

CREATE TABLE IF NOT EXISTS live_strategy_guardrails (
    id                              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id                         UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    strategy_id                     UUID NOT NULL REFERENCES strategies(id) ON DELETE CASCADE,
    max_daily_loss_pct              NUMERIC,
    max_position_size_pct           NUMERIC,
    max_positions                   INTEGER,
    catastrophe_stop_pct            NUMERIC NOT NULL DEFAULT 12,
    max_strategy_drawdown_pct       NUMERIC NOT NULL DEFAULT 18,
    block_approval_on_broker_error  BOOLEAN NOT NULL DEFAULT TRUE,
    block_approval_with_open_orders BOOLEAN NOT NULL DEFAULT TRUE,
    block_after_hours_equity_rebalance BOOLEAN NOT NULL DEFAULT TRUE,
    require_rebalance_confirmation  BOOLEAN NOT NULL DEFAULT TRUE,
    review_month_open_drift         BOOLEAN NOT NULL DEFAULT TRUE,
    auto_stage_rebalance_plans      BOOLEAN NOT NULL DEFAULT FALSE,
    auto_pause_on_breach            BOOLEAN NOT NULL DEFAULT TRUE,
    kill_switch_active              BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at                      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_live_strategy_guardrails_user_strategy UNIQUE (user_id, strategy_id)
);

CREATE TABLE IF NOT EXISTS alert_deliveries (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id             UUID REFERENCES users(id) ON DELETE SET NULL,
    strategy_id         UUID REFERENCES strategies(id) ON DELETE SET NULL,
    session_id          UUID REFERENCES live_sessions(id) ON DELETE SET NULL,
    dedupe_key          TEXT,
    service             TEXT NOT NULL DEFAULT '',
    title               TEXT NOT NULL DEFAULT '',
    message             TEXT NOT NULL DEFAULT '',
    severity            TEXT NOT NULL DEFAULT 'info',
    channel             TEXT NOT NULL DEFAULT 'unknown',
    status              TEXT NOT NULL DEFAULT 'unknown',
    delivery_status     TEXT,
    reason              TEXT,
    message_id          TEXT,
    provider_status     TEXT,
    http_status_code    INTEGER,
    details             JSONB NOT NULL DEFAULT '{}',
    occurred_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ── AI Recommendations ─────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS ai_recommendations (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id             UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    strategy_id         UUID NOT NULL REFERENCES strategies(id),
    strategy_version    INT NOT NULL,
    type                TEXT NOT NULL,
    status              TEXT NOT NULL DEFAULT 'pending',
    priority            TEXT NOT NULL DEFAULT 'medium',
    title               TEXT NOT NULL,
    summary             TEXT NOT NULL,
    reasoning           TEXT NOT NULL,
    evidence            JSONB NOT NULL DEFAULT '{}',
    proposed_changes    JSONB NOT NULL DEFAULT '[]',
    risk_assessment     JSONB NOT NULL DEFAULT '{}',
    explainability      JSONB NOT NULL DEFAULT '{}',
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    reviewed_at         TIMESTAMPTZ,
    applied_at          TIMESTAMPTZ,
    expires_at          TIMESTAMPTZ,
    rejection_reason    TEXT
);

-- ── Audit Log ──────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS audit_log (
    id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id     UUID REFERENCES users(id),
    entity_type TEXT NOT NULL,
    entity_id   TEXT NOT NULL,
    action      TEXT NOT NULL,
    old_value   JSONB,
    new_value   JSONB,
    occurred_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ip_address  TEXT,
    service     TEXT NOT NULL DEFAULT ''
);

-- ── Indexes ────────────────────────────────────────────────────────────────

CREATE INDEX IF NOT EXISTS idx_strategies_user_id ON strategies(user_id);
CREATE INDEX IF NOT EXISTS idx_user_workspace_preferences_updated ON user_workspace_preferences(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_backtest_jobs_user_id ON backtest_jobs(user_id);
CREATE INDEX IF NOT EXISTS idx_backtest_jobs_status ON backtest_jobs(status);
CREATE INDEX IF NOT EXISTS idx_optimization_runs_user_strategy ON optimization_runs(user_id, strategy_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_orders_session_id ON orders(session_id);
CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status);
CREATE UNIQUE INDEX IF NOT EXISTS idx_orders_session_client_order_id ON orders(session_id, client_order_id);
CREATE INDEX IF NOT EXISTS idx_live_portfolio_snapshots_session_time ON live_portfolio_snapshots(session_id, snapshot_at DESC);
CREATE INDEX IF NOT EXISTS idx_live_fills_session_time ON live_fills(session_id, filled_at DESC);
CREATE UNIQUE INDEX IF NOT EXISTS idx_live_fills_order_cumulative_qty ON live_fills(order_id, cumulative_quantity);
CREATE INDEX IF NOT EXISTS idx_live_rebalance_plans_strategy_time ON live_rebalance_plans(strategy_id, staged_at DESC);
CREATE INDEX IF NOT EXISTS idx_live_rebalance_plans_session_status ON live_rebalance_plans(session_id, status);
CREATE INDEX IF NOT EXISTS idx_live_rebalance_plan_items_plan_status ON live_rebalance_plan_items(plan_id, status);
CREATE INDEX IF NOT EXISTS idx_alert_deliveries_user_time ON alert_deliveries(user_id, occurred_at DESC);
CREATE INDEX IF NOT EXISTS idx_alert_deliveries_strategy_time ON alert_deliveries(strategy_id, occurred_at DESC);
CREATE INDEX IF NOT EXISTS idx_alert_deliveries_session_time ON alert_deliveries(session_id, occurred_at DESC);
CREATE INDEX IF NOT EXISTS idx_ai_recs_user_strategy ON ai_recommendations(user_id, strategy_id);
CREATE INDEX IF NOT EXISTS idx_audit_log_entity ON audit_log(entity_type, entity_id);
