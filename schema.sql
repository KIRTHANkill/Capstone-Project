-- Airtel Care Capstone: Part B Relational Schema (SQLite 3)
-- Expects PRAGMA foreign_keys = ON on every connection.

DROP TABLE IF EXISTS monthly_usage;
DROP TABLE IF EXISTS tickets;
DROP TABLE IF EXISTS subscribers;
DROP TABLE IF EXISTS agents;
DROP TABLE IF EXISTS plans;

CREATE TABLE plans (
    plan_id TEXT PRIMARY KEY NOT NULL,
    plan_name TEXT NOT NULL UNIQUE,
    line TEXT NOT NULL CHECK (line IN ('mobile', 'broadband')),
    monthly_price_inr INTEGER NOT NULL CHECK (monthly_price_inr > 0),
    data_cap_gb INTEGER NOT NULL CHECK (data_cap_gb > 0)
);

CREATE TABLE agents (
    agent_id TEXT PRIMARY KEY NOT NULL,
    agent_name TEXT NOT NULL,
    city TEXT NOT NULL,
    hours_before REAL NOT NULL CHECK (hours_before >= 0),
    hours_after REAL NOT NULL CHECK (hours_after >= 0)
);

CREATE TABLE subscribers (
    subscriber_id TEXT PRIMARY KEY NOT NULL,
    name TEXT NOT NULL,
    phone TEXT NOT NULL UNIQUE,
    city TEXT NOT NULL,
    country TEXT NOT NULL DEFAULT 'India',
    plan_id TEXT NOT NULL REFERENCES plans (plan_id),
    contract TEXT NOT NULL CHECK (contract IN ('month-to-month', 'one-year', 'two-year')),
    tenure_months INTEGER NOT NULL CHECK (tenure_months >= 1 AND tenure_months <= 72),
    monthly_charges_inr INTEGER NOT NULL CHECK (monthly_charges_inr > 0),
    total_billed_inr INTEGER NOT NULL CHECK (total_billed_inr >= 0),
    support_calls_30d INTEGER NOT NULL DEFAULT 0 CHECK (support_calls_30d >= 0),
    autopay INTEGER NOT NULL CHECK (autopay IN (0, 1)),
    signup_date TEXT,
    last_updated TEXT NOT NULL,
    cancellation_reason TEXT,
    retention_offer_declined INTEGER NOT NULL CHECK (retention_offer_declined IN (0, 1)),
    churned INTEGER NOT NULL CHECK (churned IN (0, 1))
);

CREATE TABLE tickets (
    ticket_id TEXT PRIMARY KEY NOT NULL,
    subscriber_id TEXT NOT NULL REFERENCES subscribers (subscriber_id),
    created_at TEXT NOT NULL,
    category TEXT NOT NULL CHECK (
        category IN ('billing', 'router', 'roaming', 'sim', 'cancellation', 'other')
    ),
    channel TEXT NOT NULL CHECK (channel IN ('app', 'call', 'store')),
    priority TEXT NOT NULL CHECK (priority IN ('Low', 'Medium', 'High')),
    city TEXT NOT NULL,
    agent_id TEXT NOT NULL REFERENCES agents (agent_id),
    resolution_hours REAL CHECK (resolution_hours IS NULL OR resolution_hours >= 0),
    text TEXT NOT NULL
);

CREATE TABLE monthly_usage (
    subscriber_id TEXT NOT NULL REFERENCES subscribers (subscriber_id),
    month TEXT NOT NULL,
    data_gb REAL NOT NULL CHECK (data_gb >= 0),
    PRIMARY KEY (subscriber_id, month)
);

CREATE INDEX idx_subscribers_plan_id ON subscribers (plan_id);
CREATE INDEX idx_subscribers_city ON subscribers (city);
CREATE INDEX idx_tickets_subscriber_id ON tickets (subscriber_id);
CREATE INDEX idx_tickets_agent_id ON tickets (agent_id);
CREATE INDEX idx_tickets_category ON tickets (category);
CREATE INDEX idx_monthly_usage_month ON monthly_usage (month);
