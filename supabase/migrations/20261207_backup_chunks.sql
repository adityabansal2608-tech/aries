-- Free-hosting persistence: private backup storage for the SQLite DB and complaint photos.
-- Run once in Supabase > SQL Editor.
create table if not exists public.aeris_backup_chunks (
  name       text        not null,
  part       integer     not null,
  total      integer     not null,
  sha256     text        not null,
  data       text        not null,
  updated_at timestamptz not null default now(),
  primary key (name, part)
);
-- RLS on with NO policies: the public/publishable key can never read this (it holds password hashes and
-- complaint data). Only the server-side SUPABASE_SECRET_KEY (bypasses RLS) can read/write it.
alter table public.aeris_backup_chunks enable row level security;
revoke all on public.aeris_backup_chunks from anon, authenticated;
