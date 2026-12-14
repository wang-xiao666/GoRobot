#!/usr/bin/env python3
"""Extract missing Ubuntu development packages in a project-local prefix without sudo."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import os
import subprocess
import sys
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
PREFIX = ROOT / ".deps"
CACHE = ROOT / "build/debs"
MIRRORS = ["https://mirrors.tuna.tsinghua.edu.cn/ubuntu/", "https://archive.ubuntu.com/ubuntu/",
           "https://security.ubuntu.com/ubuntu/"]


def fetch(record):
    fields = dict(s.split(": ", 1) for s in record.splitlines() if ": " in s and not s.startswith(" "))
    digest = fields["SHA256"]
    path = CACHE / (fields["Package"] + ".deb")
    if path.exists() and sha256(path.read_bytes()).hexdigest() == digest:
        return path
    for mirror in MIRRORS:
        try:
            with urlopen(mirror + fields["Filename"], timeout=45) as response:
                data = response.read()
            if sha256(data).hexdigest() == digest:
                path.write_bytes(data)
                return path
        except (URLError, TimeoutError) as exc:
            print(exc, file=sys.stderr)
    raise RuntimeError(f"Cannot download and verify {path.name}. Check Ubuntu apt package indexes.")


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    requested = (ROOT / "scripts/ubuntu-packages.txt").read_text().split()
    plan = subprocess.check_output(["apt-get", "-s", "--no-install-recommends", "install", *requested],
                                   text=True, env={**os.environ, "LC_ALL": "C"})
    packages = [row.split()[1] for row in plan.splitlines() if row.startswith("Inst ")]
    if not packages:
        return
    records = subprocess.check_output(["apt-cache", "--no-all-versions", "show", *packages], text=True)
    with ThreadPoolExecutor(8) as pool:
        for path in pool.map(fetch, records.strip().split("\n\n")):
            subprocess.run(["dpkg-deb", "-x", path, PREFIX], check=True)
    # A development package may reference a versioned .so already on the host.
    triplet = subprocess.check_output(["gcc", "-print-multiarch"], text=True).strip()
    libs = PREFIX / "usr/lib" / triplet
    for stub in libs.glob("*.so"):
        if stub.is_symlink() and not stub.exists():
            soname = stub.readlink().name
            system = Path("/usr/lib") / triplet / soname
            if system.is_file() and not (libs / soname).is_symlink():
                (libs / soname).symlink_to(system)


if __name__ == "__main__":
    main()
