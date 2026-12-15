-- support_issues: user_id becomes the real user ID from app_users (USR-000012 instead of the
-- username), with a foreign key, and a new title column. Run once, after
-- app_users_text_ids.sql. One transaction: applies fully or not at all.

begin;

-- 1. Issues whose user is not in app_users (test data) can't be linked: remove them.
delete from public.support_issues s
where not exists (select 1 from public.app_users u where u.username = s.user_id);

-- 2. Username -> app_users.id.
update public.support_issues s
set user_id = u.id
from public.app_users u
where u.username = s.user_id;

alter table public.support_issues
    add constraint support_issues_user_id_fkey
    foreign key (user_id) references public.app_users (id) on delete cascade;

-- 3. Title: a short summary. Existing issues get the first line of their description
--    (cut at 80 characters); new issues get a title written by the issue agent.
alter table public.support_issues add column title text;
update public.support_issues
set title = case
    when length(split_part(btrim(issue_description), E'\n', 1)) > 80
        then left(split_part(btrim(issue_description), E'\n', 1), 77) || '...'
    else split_part(btrim(issue_description), E'\n', 1)
end;
alter table public.support_issues alter column title set not null;
alter table public.support_issues
    add constraint support_issues_title_length check (length(title) between 1 and 120);

commit;

-- Check:
-- select bug_id, user_id, title, status from public.support_issues order by id;
