"""Multi-account wrapper for google-colab-cli without modifying the installed package or Account 1.

Usage (runs under google-colab-cli's Python environment):
  C:\\Users\\Admin\\AppData\\Roaming\\uv\\tools\\google-colab-cli\\Scripts\\python.exe scripts/colab_multi.py <profile> <colab args...>

Examples:
  ... scripts/colab_multi.py nick2 sessions
  ... scripts/colab_multi.py nick2 usage
  ... scripts/colab_multi.py nick2 exec -s <session_name>

How isolation works:
  - Profile 'default' uses the standard keyring username ('oauth_token') and default sessions.json.
  - Any other profile (e.g. 'nick2', 'nick3', 'nick4') stores its OAuth token under an isolated
    OS keyring username ('oauth_token_<profile>') and isolated session state file
    ('~/.config/colab-cli/sessions_<profile>.json'), leaving Account 1 (g4b) 100% untouched.
"""

from __future__ import annotations

import pathlib
import re
import sys


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: colab_multi.py <profile> <colab-subcommand> [args...]", file=sys.stderr)
        return 2

    profile = sys.argv[1].strip()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,32}", profile):
        print(f"Invalid profile name: {profile!r}", file=sys.stderr)
        return 2

    import colab_cli.auth as colab_auth
    import colab_cli.cli as colab_cli_mod

    rest = sys.argv[2:]
    if profile != "default":
        colab_auth.KEYRING_USERNAME = f"oauth_token_{profile}"
        cfg_dir = pathlib.Path.home() / ".config" / "colab-cli"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        sess_file = cfg_dir / f"sessions_{profile}.json"
        if "--config" not in rest:
            rest = ["--config", str(sess_file), *rest]

    sys.argv = ["colab", *rest]
    colab_cli_mod.app()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
