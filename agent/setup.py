import os
import re
import subprocess
from pathlib import Path
from setuptools import setup


def _version(base: str = "0.6.0") -> str:
    for key in ("CI_RELEASE_BUILD", "RELEASE_BUILD", "COMPILERINFRA_RELEASE_BUILD"):
        if os.environ.get(key, "").strip() in ("1", "true", "TRUE", "yes", "ON"):
            return base
    here = Path(__file__).resolve().parent
    pkg_info = here / "PKG-INFO"
    if not (here.parent / ".git").exists() and pkg_info.is_file():
        m = re.search(r"(?m)^Version:\s*(\S+)\s*$", pkg_info.read_text(encoding="utf-8", errors="replace"))
        if m:
            return m.group(1)
        return base
    try:
        branch = subprocess.check_output(
            ["git", "-C", str(here), "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if branch.startswith("release"):
            return base
        sha = subprocess.check_output(
            ["git", "-C", str(here), "rev-parse", "--short=8", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if sha:
            return f"{base}+git{sha}"
    except Exception:
        pass
    return base


setup(
    name="compilerinfra-agent",
    version=_version(),
    py_modules=["compilerinfra_agent"],
    packages=["compilerinfra_dev"],
    package_data={"compilerinfra_dev": ["skills/*.md"]},
    entry_points={
        "console_scripts": [
            "compilerinfra-agent = compilerinfra_agent:main",
            "compilerinfra-dev = compilerinfra_agent:cli",
        ]
    },
)
