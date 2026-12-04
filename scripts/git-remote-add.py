#!/usr/bin/env python3

import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root / "src"))
sys.path.insert(0, str(Path.cwd() / "src"))

from epub_fxl_scanner.shared import load_config


def main():
    if not Path("config.py").is_file():
        os.chdir(repo_root)
    config = load_config()
    if not config.github_repo_owner or not config.github_repo_name:
        raise SystemExit("Set github_repo_owner and github_repo_name in config.py.")

    remote_names = {
        host: name for name, host in config.git_repo_onion_hosts.items()
    }
    remotes = subprocess.check_output(["git", "remote"], text=True).splitlines()
    for url in config.git_repo_mirror_urls:
        host = urlparse(url).hostname
        name = remote_names.get(host, host)
        if name in remotes:
            subprocess.run(["git", "remote", "set-url", name, url], check=True)
        else:
            subprocess.run(["git", "remote", "add", name, url], check=True)
            remotes.append(name)

        if host.endswith(".onion"):
            subprocess.run([
                "git", "config", "--local", "--replace-all",
                f"remote.{name}.proxy", "socks5h://127.0.0.1:9050",
            ], check=True)


if __name__ == "__main__":
    main()
