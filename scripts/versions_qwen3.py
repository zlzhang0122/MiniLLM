"""Register, inspect and select local Qwen LoRA versions."""

import argparse
import json

from minillm.registry import DEFAULT_REGISTRY, register, resolve, select, switch, versions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", default=DEFAULT_REGISTRY)
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("register")
    add.add_argument("name")
    add.add_argument("folder")
    commands.add_parser("list")
    commands.add_parser("activate").add_argument("name")
    commands.add_parser("rollback")
    commands.add_parser("compare").add_argument("names", nargs="+")
    commands.add_parser("best").add_argument("names", nargs="*")
    args = parser.parse_args()
    db = args.registry
    try:
        if args.command == "register":
            register(args.name, args.folder, db)
            result = versions(db)[args.name]
        elif args.command == "list":
            result = list(versions(db).values())
        elif args.command == "activate":
            result = dict(active=switch(args.name, db))
        elif args.command == "rollback":
            result = dict(active=switch(registry=db))
        else:
            result = select(args.names, db)
            if args.command == "best":
                result = result[0]
                resolve("@" + result["name"], db)
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
