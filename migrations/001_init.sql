CREATE TABLE callers (
    id UUID PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'locked')),
    status_changed_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE sql_conversations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    caller_id UUID NOT NULL REFERENCES callers (id) ON DELETE CASCADE,
    client_session_id TEXT NOT NULL,
    title TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_activity_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT sql_conversations_caller_session_unique UNIQUE (caller_id, client_session_id)
);

CREATE INDEX sql_conversations_caller_idx ON sql_conversations (caller_id);

CREATE TABLE sql_conversation_turns (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID NOT NULL REFERENCES sql_conversations (id) ON DELETE CASCADE,
    caller_id UUID NOT NULL REFERENCES callers (id) ON DELETE CASCADE,
    request_id UUID NOT NULL,
    question TEXT,
    question_chars INTEGER NOT NULL,
    answer TEXT,
    outcome TEXT NOT NULL,
    signal TEXT NOT NULL,
    stored_truncated BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT sql_conversation_turns_request_id_unique UNIQUE (request_id)
);

CREATE INDEX sql_conversation_turns_caller_signal_created_idx
    ON sql_conversation_turns (caller_id, signal, created_at);

CREATE INDEX sql_conversation_turns_conversation_created_idx
    ON sql_conversation_turns (conversation_id, created_at);

CREATE TABLE sql_conversation_audit (
    id UUID PRIMARY KEY,
    caller_id UUID NOT NULL REFERENCES callers (id) ON DELETE RESTRICT,
    client_session_id TEXT NOT NULL,
    title TEXT,
    created_at TIMESTAMPTZ NOT NULL,
    last_activity_at TIMESTAMPTZ NOT NULL,
    removed_at TIMESTAMPTZ
);

CREATE INDEX sql_conversation_audit_caller_idx ON sql_conversation_audit (caller_id);

CREATE TABLE sql_turn_audit (
    id UUID PRIMARY KEY,
    conversation_id UUID NOT NULL REFERENCES sql_conversation_audit (id) ON DELETE RESTRICT,
    caller_id UUID NOT NULL REFERENCES callers (id) ON DELETE RESTRICT,
    request_id UUID NOT NULL,
    question TEXT,
    question_chars INTEGER NOT NULL,
    answer TEXT,
    outcome TEXT NOT NULL,
    signal TEXT NOT NULL,
    stored_truncated BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL,
    CONSTRAINT sql_turn_audit_request_id_unique UNIQUE (request_id)
);

CREATE INDEX sql_turn_audit_caller_created_idx ON sql_turn_audit (caller_id, created_at);

CREATE INDEX sql_turn_audit_caller_signal_created_idx
    ON sql_turn_audit (caller_id, signal, created_at);
