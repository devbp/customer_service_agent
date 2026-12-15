-- Change app_users.id from a plain number (6) to a text ID (USR-000006), and change
-- session_costs.user_id, which points at it, to match. Run once in Supabase > SQL Editor
-- (or with scratch tooling); everything is in one transaction, so it applies fully or not at all.
--
-- New users get the next ID automatically: USR-000014, USR-000015, ... (more digits after 999999).
-- Any app that writes session_costs.user_id must now send the text ID, not a number.

begin;

-- 1. Unhook session_costs while the types change.
alter table public.session_costs drop constraint session_costs_user_id_fkey;

-- 2. app_users.id: identity number -> text. The numbers are kept inside the new IDs.
alter table public.app_users alter column id drop identity if exists;
alter table public.app_users
    alter column id type text using 'USR-' || lpad(id::text, 6, '0');

-- 3. Numbering for new users continues after the highest existing number.
create sequence public.app_users_id_seq owned by public.app_users.id;
select setval('public.app_users_id_seq',
              coalesce((select max(substring(id from 5)::bigint) from public.app_users), 0) + 1,
              false);

create or replace function public.next_app_user_id() returns text
    language sql
    security invoker
    set search_path = ''
as $$
    select 'USR-' || lpad(n::text, greatest(6, length(n::text)), '0')
    from (select nextval('public.app_users_id_seq') as n) as next_number;
$$;

alter table public.app_users alter column id set default public.next_app_user_id();
alter table public.app_users
    add constraint app_users_id_format check (id ~ '^USR-[0-9]{6,}$');

-- Only the server-side roles create users (auth_api.py uses the secret key = service_role).
revoke execute on function public.next_app_user_id() from public, anon, authenticated;
grant execute on function public.next_app_user_id() to service_role;
revoke all on sequence public.app_users_id_seq from anon, authenticated;
grant usage on sequence public.app_users_id_seq to service_role;

-- 4. session_costs.user_id: same conversion, then hook it back up.
alter table public.session_costs
    alter column user_id type text using 'USR-' || lpad(user_id::text, 6, '0');
alter table public.session_costs
    add constraint session_costs_user_id_fkey
    foreign key (user_id) references public.app_users (id) on delete cascade;

commit;

-- Check:
-- select id, username, role from public.app_users order by id;
-- select user_id, count(*) from public.session_costs group by user_id;
