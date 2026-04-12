from __future__ import annotations

import argparse

from mockingbird.settings import save_xeno_canto_api_key


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mockingbird helper commands.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    set_key = subparsers.add_parser("set-xc-key", help="Save a Xeno-Canto API key locally for this repo.")
    set_key.add_argument("key", type=str, help="The Xeno-Canto API key to store in a gitignored local file.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "set-xc-key":
        path = save_xeno_canto_api_key(args.key)
        print(f"Saved Xeno-Canto API key to {path}")


if __name__ == "__main__":
    main()
