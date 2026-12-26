"""Run the offline acceptance sequence, including its network-denial self-test."""

from pathlib import Path
import argparse
import os
import subprocess
import sys

root = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--html", default="dist/Commons-Lab.html", help="destination for the fixture-only page"
    )
    destination = parser.parse_args().html
    env = dict(
        os.environ,
        PYTHONPATH=str(root / "tools/offline_guard"),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTHONUTF8="1",
    )
    commands = [
        [
            "-c",
            "import os,socket\nassert os.environ['COMMONS_OFFLINE_GUARD']=='on'\n"
            "try: socket.getaddrinfo('localhost',80)\nexcept PermissionError: pass\n"
            "else: raise RuntimeError('network guard inactive')",
        ],
        ["-m", "commons_lab", "doctor"],
        ["-m", "pytest", "-q"],
        ["-m", "commons_lab", "smoke", "--offline", "--out", "runs/smoke"],
        ["-m", "commons_lab", "verify", "--run", "runs/smoke"],
        ["-m", "commons_lab", "workbench", "--run", "runs/smoke", "--out", destination],
    ]
    for args in commands:
        print("python", " ".join(args), flush=True)
        subprocess.run([sys.executable, *args], env=env, cwd=root, check=True)


if __name__ == "__main__":
    main()
