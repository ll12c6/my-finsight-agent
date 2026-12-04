"""Fail if a value from local secret environment files appears in Git's index.

This checks staged blobs, not just the working tree, and never prints secret values.
Run before committing or pushing: python scripts/check_secrets.py
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SECRET_NAME = re.compile(r"(?:KEY|TOKEN|SECRET|PASSWORD)", re.IGNORECASE)


def staged_files():
    raw = subprocess.check_output(["git", "ls-files", "--cached", "-z"], cwd=ROOT)
    return [p.decode("utf-8") for p in raw.split(b"\0") if p]


def local_secrets():
    files = [ROOT / ".env", *ROOT.glob(".env.*")]
    secrets = []
    for path in files:
        if not path.is_file() or path.name == ".env.example":
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            value = value.strip().strip('"').strip("'")
            if SECRET_NAME.search(name) and len(value) >= 8:
                secrets.append((name.strip(), value.encode("utf-8")))
    return secrets


def main():
    paths = staged_files()
    sensitive_files = [p for p in paths if (Path(p).name == ".env" or Path(p).name.startswith(".env."))
                       and Path(p).name != ".env.example"]
    secrets = local_secrets()
    findings = []
    for path in paths:
        blob = subprocess.check_output(["git", "show", f":{path}"], cwd=ROOT)
        findings.extend((path, name) for name, value in secrets if value in blob)
    if sensitive_files or findings:
        print("Sensitive files staged:", sensitive_files)
        print("Secret values found in staged files:", findings)
        return 1
    print(f"OK: scanned {len(paths)} staged files; no local secret values found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
