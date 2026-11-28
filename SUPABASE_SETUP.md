# Supabase setup

The app stores single-post and batch predictions in Supabase when credentials are
configured. The shared dashboard displays submitted text and predictions to every
visitor, so users should not submit sensitive information.

## 1. Create the table

In the Supabase project's SQL Editor, run:

```sql
create table if not exists public.analysis_history (
    id bigint generated always as identity primary key,
    created_at timestamptz not null default now(),
    source text not null check (source in ('Single review', 'Batch CSV')),
    text text not null,
    sentimen text not null check (sentimen in ('negatif', 'netral', 'positif')),
    confidence double precision not null check (confidence between 0 and 1),
    mixed_note text not null default '-',
    prob_negatif double precision not null check (prob_negatif between 0 and 1),
    prob_netral double precision not null check (prob_netral between 0 and 1),
    prob_positif double precision not null check (prob_positif between 0 and 1)
);

create index if not exists analysis_history_created_at_idx
    on public.analysis_history (created_at desc);

alter table public.analysis_history enable row level security;

drop policy if exists "Public can read analyses"
    on public.analysis_history;
create policy "Public can read analyses"
    on public.analysis_history for select to anon
    using (true);

drop policy if exists "Public can add analyses"
    on public.analysis_history;
create policy "Public can add analyses"
    on public.analysis_history for insert to anon
    with check (true);

grant usage on schema public to anon;
grant select, insert on public.analysis_history to anon;
grant usage on sequence public.analysis_history_id_seq to anon;
```

These policies let visitors read and add dashboard rows, but do not grant them
update or delete access.

## 2. Configure the app

Use the Supabase project URL and its public anon/publishable key (not the
service-role key). For local development, create `.streamlit/secrets.toml`:

```toml
[supabase]
url = "https://YOUR_PROJECT_ID.supabase.co"
anon_key = "YOUR_SUPABASE_PUBLIC_ANON_KEY"
```

The same values can be added as `[supabase]` secrets in the Streamlit deployment
settings. Alternatively, set the `SUPABASE_URL` and `SUPABASE_ANON_KEY`
environment variables.

After configuration, new single-post and batch analyses are saved. The dashboard
shows up to the 1,000 most recent shared analyses; older rows remain in Supabase.
