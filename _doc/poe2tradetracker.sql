-- PoE2 Trade Tracker: run once in the Supabase SQL Editor.
-- The table is closed to the public API. The page can only use the two functions
-- below, and both need an exact session code, so sessions cannot be listed.

create table if not exists public.poe2_sessions (
  code text primary key check (code ~ '^[A-HJ-NP-Z2-9]{6}$'),
  version integer not null default 1,
  data jsonb not null check (
    jsonb_typeof(data) = 'object'
    and data ? 'players'
    and octet_length(data::text) <= 65536
  ),
  updated_at timestamptz not null default now()
);

alter table public.poe2_sessions enable row level security;
revoke all on public.poe2_sessions from anon, authenticated;

create or replace function public.poe2_load(p_code text)
returns jsonb
language sql stable security definer set search_path = ''
as $$
  select jsonb_build_object('version', s.version, 'data', s.data)
  from public.poe2_sessions s
  where s.code = p_code;
$$;

-- p_version 0 creates a session. Otherwise it must match the stored version.
-- Returns false if someone else saved first.
create or replace function public.poe2_save(p_code text, p_version integer, p_data jsonb)
returns boolean
language plpgsql security definer set search_path = ''
as $$
begin
  if p_version = 0 then
    insert into public.poe2_sessions (code, data) values (p_code, p_data)
    on conflict (code) do nothing;
  else
    update public.poe2_sessions
    set data = p_data, version = version + 1, updated_at = now()
    where code = p_code and version = p_version;
  end if;

  if not found then
    return false;
  end if;

  -- Tell everyone in the session to reload.
  perform realtime.send(
    jsonb_build_object('version', p_version + 1), 'changed', 'poe2:' || p_code, false
  );
  return true;
end;
$$;

revoke execute on function public.poe2_load(text) from public;
revoke execute on function public.poe2_save(text, integer, jsonb) from public;
grant execute on function public.poe2_load(text) to anon, authenticated;
grant execute on function public.poe2_save(text, integer, jsonb) to anon, authenticated;
