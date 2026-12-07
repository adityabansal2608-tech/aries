-- AERIS / VayuCommand Supabase sync migration
-- Run once in Supabase SQL Editor. No public/anon/authenticated write policies are created.
-- The application writes with a server-only SUPABASE_SECRET_KEY.

create table if not exists public.aeris_reports (
  report_code text primary key,
  local_report_id bigint not null,
  kind text not null,
  description text,
  latitude double precision,
  longitude double precision,
  zone_id text,
  photo_storage_path text,
  status text not null,
  created_at timestamptz,
  resolution_note text,
  linked_task_id bigint,
  is_demo boolean not null default false,
  synced_at timestamptz not null default now()
);

create table if not exists public.aeris_report_events (
  local_event_id bigint primary key,
  report_code text not null references public.aeris_reports(report_code) on delete cascade,
  occurred_at timestamptz,
  clock_hour double precision,
  actor text,
  status text,
  note text,
  synced_at timestamptz not null default now()
);

create table if not exists public.aeris_report_assessments (
  report_code text primary key references public.aeris_reports(report_code) on delete cascade,
  assessed_at timestamptz,
  engine_version text,
  assessment jsonb not null default '{}'::jsonb,
  synced_at timestamptz not null default now()
);

create table if not exists public.aeris_verified_source_labels (
  local_label_id bigint primary key,
  report_code text not null references public.aeris_reports(report_code) on delete cascade,
  verified_source text not null,
  notes text,
  actor text,
  verified_at timestamptz,
  photo_sha256 text,
  synced_at timestamptz not null default now()
);

create index if not exists aeris_reports_status_priority_idx
  on public.aeris_reports(status, created_at desc);
create index if not exists aeris_reports_zone_kind_idx
  on public.aeris_reports(zone_id, kind, status);
create index if not exists aeris_report_events_code_idx
  on public.aeris_report_events(report_code, occurred_at);
create index if not exists aeris_verified_labels_code_idx
  on public.aeris_verified_source_labels(report_code, verified_at);

alter table public.aeris_reports enable row level security;
alter table public.aeris_report_events enable row level security;
alter table public.aeris_report_assessments enable row level security;
alter table public.aeris_verified_source_labels enable row level security;

-- Explicit least-privilege baseline. Keep sync writes server-side only.
revoke all on table public.aeris_reports from anon, authenticated;
revoke all on table public.aeris_report_events from anon, authenticated;
revoke all on table public.aeris_report_assessments from anon, authenticated;
revoke all on table public.aeris_verified_source_labels from anon, authenticated;

grant select, insert, update, delete on table public.aeris_reports to service_role;
grant select, insert, update, delete on table public.aeris_report_events to service_role;
grant select, insert, update, delete on table public.aeris_report_assessments to service_role;
grant select, insert, update, delete on table public.aeris_verified_source_labels to service_role;

insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values (
  'aeris-complaint-photos',
  'aeris-complaint-photos',
  false,
  10485760,
  array['image/jpeg','image/png','image/webp','image/heic']
)
on conflict (id) do update
set public = false,
    file_size_limit = excluded.file_size_limit,
    allowed_mime_types = excluded.allowed_mime_types;

-- Private bucket: no anon/authenticated object policies are added.
-- The backend sync worker uses the server-only secret key; never expose it to the browser.
