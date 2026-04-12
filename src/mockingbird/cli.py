from __future__ import annotations

import argparse

from mockingbird.settings import save_supabase_settings, save_xeno_canto_api_key


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mockingbird helper commands.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    set_key = subparsers.add_parser("set-xc-key", help="Save a Xeno-Canto API key locally for this repo.")
    set_key.add_argument("key", type=str, help="The Xeno-Canto API key to store in a gitignored local file.")

    set_supabase = subparsers.add_parser("set-supabase", help="Save Supabase settings locally for this repo.")
    set_supabase.add_argument("url", type=str, help="Supabase project URL.")
    set_supabase.add_argument("secret_key", type=str, help="Supabase secret key (sb_secret_...).")
    set_supabase.add_argument("--bucket", type=str, default="mimic-audio", help="Supabase Storage bucket name.")
    set_supabase.add_argument("--table", type=str, default="mimic_submissions", help="Supabase table name.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "set-xc-key":
        path = save_xeno_canto_api_key(args.key)
        print(f"Saved Xeno-Canto API key to {path}")
    elif args.command == "set-supabase":
        path = save_supabase_settings(
            url=args.url,
            secret_key=args.secret_key,
            bucket=args.bucket,
            table=args.table,
        )
        print(f"Saved Supabase settings to {path}")


if __name__ == "__main__":
    main()
