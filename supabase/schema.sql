-- StudyMate v2 — Supabase schema (Postgres + Storage).
-- Run this once in the Supabase SQL editor. It is the EXACT schema the app's
-- data-access layer (data_store.py) expects; keep the two in sync.
--
-- Isolation model (PRD 8.2/8.3): every row carries owner_id (a SHA-256 hash of
-- the OIDC issuer + subject, NEVER the email). The app always filters by
-- owner_id in code; Row Level Security below is a second line of defence.
--
-- owner_id is TEXT (a 64-char hex hash), not a Supabase auth uid, because login
-- is handled by Streamlit st.login (OIDC) on the server, not by Supabase Auth.

-- ---------------------------------------------------------------------------
-- Tables
-- ---------------------------------------------------------------------------

create table if not exists profiles (
    owner_id        text primary key,
    provider        text not null,
    email           text,
    created_at      timestamptz not null default now(),
    acknowledged_at timestamptz
);

create table if not exists notebooks (
    id          uuid primary key default gen_random_uuid(),
    owner_id    text not null references profiles(owner_id) on delete cascade,
    name        text not null,
    description text,
    created_at  timestamptz not null default now(),
    updated_at  timestamptz not null default now(),
    opened_at   timestamptz
);

create table if not exists sources (
    id          uuid primary key default gen_random_uuid(),
    notebook_id uuid not null references notebooks(id) on delete cascade,
    owner_id    text not null references profiles(owner_id) on delete cascade,
    name        text not null,                 -- original filename (PRD prompt)
    source_type text not null default 'pdf',   -- 'pdf' | 'handwritten'
    file_path   text,                          -- {owner_id}/{notebook_id}/{id}.{ext}
    page_count  int,
    content_hash text,
    status      text not null default 'ready', -- 'ready' | 'processing' | 'error'
    created_at  timestamptz not null default now()
);

create table if not exists messages (
    id          uuid primary key default gen_random_uuid(),
    notebook_id uuid not null references notebooks(id) on delete cascade,
    owner_id    text not null references profiles(owner_id) on delete cascade,
    role        text not null,                 -- 'user' | 'assistant'
    content     text not null,
    citations   jsonb,
    confidence  text,
    created_at  timestamptz not null default now()
);

create table if not exists quiz_attempts (
    id          uuid primary key default gen_random_uuid(),
    notebook_id uuid not null references notebooks(id) on delete cascade,
    owner_id    text not null references profiles(owner_id) on delete cascade,
    question    text not null,
    topic       text,
    correct     boolean,
    created_at  timestamptz not null default now()
);

create table if not exists note_checks (
    id          uuid primary key default gen_random_uuid(),
    source_id   uuid references sources(id) on delete cascade,
    notebook_id uuid not null references notebooks(id) on delete cascade,
    owner_id    text not null references profiles(owner_id) on delete cascade,
    transcript  text,
    edited_text text,
    report      text,
    created_at  timestamptz not null default now()
);

-- Helpful indexes for owner/notebook lookups.
create index if not exists idx_notebooks_owner    on notebooks(owner_id);
create index if not exists idx_sources_notebook   on sources(notebook_id);
create index if not exists idx_sources_owner      on sources(owner_id);
create index if not exists idx_messages_notebook  on messages(notebook_id);
create index if not exists idx_quiz_notebook      on quiz_attempts(notebook_id);
create index if not exists idx_notechecks_notebook on note_checks(notebook_id);

-- ---------------------------------------------------------------------------
-- Row Level Security (second line of defence; app also filters by owner_id).
-- The service key used by the server BYPASSES RLS, so these policies protect
-- against any accidental use of the anon key from the browser.
-- ---------------------------------------------------------------------------
alter table profiles      enable row level security;
alter table notebooks     enable row level security;
alter table sources       enable row level security;
alter table messages      enable row level security;
alter table quiz_attempts enable row level security;
alter table note_checks   enable row level security;

-- Default-deny: with RLS on and no permissive policy for the anon role, the
-- browser (anon key) can read/write nothing. All access is server-side via the
-- service key. If you later add Supabase Auth, replace these with policies that
-- match auth.jwt() to owner_id.

-- ---------------------------------------------------------------------------
-- Storage bucket for original files + page images (private, per-owner folders).
-- Path convention (PRD prompt): {owner_id}/{notebook_id}/{source_id}.{ext}
-- ---------------------------------------------------------------------------
insert into storage.buckets (id, name, public)
values ('uploads', 'uploads', false)
on conflict (id) do nothing;
