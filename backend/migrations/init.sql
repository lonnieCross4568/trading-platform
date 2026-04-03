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
CREATE INDEX IF NOT EXISTS idx_backtest_jobs_user_id ON backtest_jobs(user_id);
CREATE INDEX IF NOT EXISTS idx_backtest_jobs_status ON backtest_jobs(status);
CREATE INDEX IF NOT EXISTS idx_orders_session_id ON orders(session_id);
CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status);
CREATE INDEX IF NOT EXISTS idx_ai_recs_user_strategy ON ai_recommendations(user_id, strategy_id);
CREATE INDEX IF NOT EXISTS idx_audit_log_entity ON audit_log(entity_type, entity_id);
