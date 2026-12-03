create extension if not exists vector
with schema extensions;

create table if not exists public.knowledge_bases (
    id uuid primary key default gen_random_uuid(),
    owner_id uuid not null references auth.users (id) on delete cascade,
    name text not null,
    message_count integer not null check (message_count > 0),
    source_names text[] not null default '{}',
    status text not null default 'building'
        check (status in ('building', 'ready')),
    created_at timestamptz not null default now(),
    unique (id, owner_id)
);

create table if not exists public.knowledge_base_messages (
    id uuid primary key default gen_random_uuid(),
    knowledge_base_id uuid not null,
    owner_id uuid not null references auth.users (id) on delete cascade,
    source_index integer not null,
    source text not null,
    sent_at timestamp without time zone not null,
    sender text not null,
    message text not null,
    unique (knowledge_base_id, source_index),
    foreign key (knowledge_base_id, owner_id)
        references public.knowledge_bases (id, owner_id)
        on delete cascade
);

create table if not exists public.knowledge_base_chunks (
    id uuid primary key default gen_random_uuid(),
    knowledge_base_id uuid not null,
    owner_id uuid not null references auth.users (id) on delete cascade,
    source_index integer not null,
    chunk_number integer not null,
    content text not null,
    embedding extensions.vector(384) not null,
    unique (knowledge_base_id, source_index, chunk_number),
    foreign key (knowledge_base_id, owner_id)
        references public.knowledge_bases (id, owner_id)
        on delete cascade
);

create index if not exists knowledge_base_messages_owner_idx
    on public.knowledge_base_messages (owner_id, knowledge_base_id, source_index);

create index if not exists knowledge_base_chunks_owner_idx
    on public.knowledge_base_chunks (owner_id, knowledge_base_id);

create index if not exists knowledge_base_chunks_embedding_idx
    on public.knowledge_base_chunks
    using hnsw (embedding extensions.vector_cosine_ops);

alter table public.knowledge_bases enable row level security;
alter table public.knowledge_base_messages enable row level security;
alter table public.knowledge_base_chunks enable row level security;

drop policy if exists "Users manage their own knowledge bases"
    on public.knowledge_bases;
create policy "Users manage their own knowledge bases"
    on public.knowledge_bases
    for all
    to authenticated
    using (auth.uid() = owner_id)
    with check (auth.uid() = owner_id);

drop policy if exists "Users manage their own knowledge base messages"
    on public.knowledge_base_messages;
create policy "Users manage their own knowledge base messages"
    on public.knowledge_base_messages
    for all
    to authenticated
    using (auth.uid() = owner_id)
    with check (auth.uid() = owner_id);

drop policy if exists "Users manage their own knowledge base chunks"
    on public.knowledge_base_chunks;
create policy "Users manage their own knowledge base chunks"
    on public.knowledge_base_chunks
    for all
    to authenticated
    using (auth.uid() = owner_id)
    with check (auth.uid() = owner_id);

grant usage on schema extensions to authenticated;
grant select, insert, update, delete
    on public.knowledge_bases,
       public.knowledge_base_messages,
       public.knowledge_base_chunks
    to authenticated;

create or replace function public.match_knowledge_base_chunks (
    p_query_embedding extensions.vector(384),
    p_knowledge_base_id uuid,
    p_match_count integer
)
returns table (
    source_index integer,
    similarity double precision
)
language sql
stable
security invoker
set search_path = public, extensions
as $$
    select
        chunks.source_index,
        (1 - (chunks.embedding <=> p_query_embedding))::double precision
            as similarity
    from public.knowledge_base_chunks as chunks
    where chunks.knowledge_base_id = p_knowledge_base_id
      and chunks.owner_id = auth.uid()
    order by chunks.embedding <=> p_query_embedding
    limit greatest(1, least(coalesce(p_match_count, 40), 120));
$$;

revoke all on function public.match_knowledge_base_chunks (
    extensions.vector,
    uuid,
    integer
) from public;
grant execute on function public.match_knowledge_base_chunks (
    extensions.vector,
    uuid,
    integer
) to authenticated;
