create extension if not exists pgcrypto;

create table if not exists public.mimic_submissions (
    id uuid primary key default gen_random_uuid(),
    created_at timestamptz not null default now(),
    species_common_name text not null,
    species_scientific_name text not null,
    performer text not null default '',
    notes text not null default '',
    consent_to_research boolean not null default false,
    source text not null default 'streamlit_contribute_app',
    review_status text not null default 'pending',
    mimic_storage_path text not null,
    reference_source text not null default '',
    reference_storage_path text not null default '',
    reference_page_url text not null default '',
    reference_download_url text not null default '',
    reference_xc_id text not null default '',
    reference_recordist text not null default '',
    reference_type text not null default ''
);

create index if not exists mimic_submissions_created_at_idx
    on public.mimic_submissions (created_at desc);

create index if not exists mimic_submissions_species_idx
    on public.mimic_submissions (species_common_name);

alter table public.mimic_submissions enable row level security;
