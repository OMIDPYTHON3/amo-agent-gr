#!/usr/bin/env python3
"""amo-agent-gr entry point.

Run the terminal UI with no arguments, or use the CLI subcommands:

    python main.py                 # TUI
    python main.py chat            # plain terminal chat
    python main.py --help          # all commands
"""

from amo_agent.cli.app import main

if __name__ == "__main__":
    raise SystemExit(main())
