-- Add a role to the login users in Supabase (table public.app_users used by auth_api.py).
-- Run once in Supabase > SQL Editor.

-- 1. Every user is a customer unless made an admin. Only these two values are allowed.
alter table public.app_users
    add column if not exists role text not null default 'customer'
    constraint app_users_role_check check (role in ('customer', 'admin'));

-- 2. Make your admin account(s) admins. Replace the username(s), then run.
--    (Create the account first in the chat app's "Create account" tab, or via POST /auth/users.)
update public.app_users
set role = 'admin'
where username in ('your-admin-username');

-- 3. Check.
select username, role from public.app_users order by role, username;

-- To take admin rights away again:
-- update public.app_users set role = 'customer' where username = 'someone';
