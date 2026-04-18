"""Print ready-to-paste MCP server configs for popular clients.

Usage:
    uv run python scripts/mcp_config.py [--client claude-desktop|claude-code|cursor|vscode|all]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = str(PROJECT_ROOT / ".venv" / "bin" / "python")
RAG_SERVER = str(PROJECT_ROOT / "mcp_servers" / "rag" / "server.py")
DISASTER_SERVER = str(PROJECT_ROOT / "mcp_servers" / "disaster" / "server.py")
PYTHONPATH = str(PROJECT_ROOT)

# Env vars that every MCP subprocess needs.
# Users should replace placeholder values with real keys.
BASE_ENV = {
    "PYTHONPATH": PYTHONPATH,
    "LLM_PROVIDER": "anthropic",
    "ANTHROPIC_API_KEY": "<your-anthropic-key>",
}

MCP_SERVERS = {
    "disaster-rag": {
        "command": PYTHON,
        "args": [RAG_SERVER],
        "env": BASE_ENV,
    },
    "disaster-csv": {
        "command": PYTHON,
        "args": [DISASTER_SERVER],
        "env": {k: v for k, v in BASE_ENV.items() if k != "ANTHROPIC_API_KEY"},
    },
}


# ── Client formatters ─────────────────────────────────────────────────────────


def _claude_desktop() -> str:
    config_path = "~/Library/Application Support/Claude/claude_desktop_config.json"
    if sys.platform == "win32":
        config_path = r"%APPDATA%\Claude\claude_desktop_config.json"
    block = {"mcpServers": MCP_SERVERS}
    return f"""\
# ── Claude Desktop ────────────────────────────────────────────────────────────
# Config file: {config_path}
# Merge the "mcpServers" block below into that file, then restart Claude Desktop.

{json.dumps(block, indent=2)}
"""


def _claude_code() -> str:
    lines = []
    for name, cfg in MCP_SERVERS.items():
        env_flags = " ".join(f'-e {k}="{v}"' for k, v in cfg["env"].items())
        lines.append(
            f"claude mcp add {env_flags} -- {name} {cfg['command']} {' '.join(cfg['args'])}"
        )
    scope_note = (
        "# Add --scope project  to store in .claude/settings.json (project-local)\n"
        "# Add --scope user     to store in ~/.claude/settings.json (global)\n"
        "# Default: project scope\n"
    )
    return (
        "# ── Claude Code (CLI) ────────────────────────────────────────────────────────\n"
        + scope_note
        + "\n".join(lines)
        + "\n"
    )


def _cursor() -> str:
    config_path = ".cursor/mcp.json  (project-local)  OR  ~/.cursor/mcp.json  (global)"
    block = {"mcpServers": MCP_SERVERS}
    return f"""\
# ── Cursor ────────────────────────────────────────────────────────────────────
# Config file: {config_path}
# Create (or merge into) that file, then reload the window.

{json.dumps(block, indent=2)}
"""


def _vscode() -> str:
    # VS Code / GitHub Copilot MCP format differs slightly: uses "type" field.
    servers = {}
    for name, cfg in MCP_SERVERS.items():
        servers[name] = {
            "type": "stdio",
            "command": cfg["command"],
            "args": cfg["args"],
            "env": cfg["env"],
        }
    block = {"servers": servers}
    return f"""\
# ── VS Code + GitHub Copilot (MCP) ───────────────────────────────────────────
# Config file: .vscode/mcp.json  (project-local, commit-friendly)
# Requires VS Code >= 1.99 and GitHub Copilot extension with MCP enabled.
# Enable via: settings → "chat.mcp.enabled": true

{json.dumps(block, indent=2)}
"""


CLIENTS = {
    "claude-desktop": _claude_desktop,
    "claude-code": _claude_code,
    "cursor": _cursor,
    "vscode": _vscode,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--client",
        choices=[*CLIENTS, "all"],
        default="all",
        help="Which client config to print (default: all)",
    )
    args = parser.parse_args()

    targets = list(CLIENTS) if args.client == "all" else [args.client]
    for name in targets:
        print(CLIENTS[name]())


if __name__ == "__main__":
    main()
