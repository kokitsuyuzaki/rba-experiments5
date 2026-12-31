#!/usr/bin/env python3
"""Write config/versions.yaml from the environments actually installed.

Hand-written version files go stale silently, so this one is generated and
the file says so.  Anything the script cannot query is recorded as
unavailable rather than guessed.
"""
from __future__ import annotations

import datetime
import pathlib
import subprocess

ENVS = ["rba5-py", "rba5-mxfold2", "rba5-ufold", "rba4-doc"]
TOOLS = [
    ("python", "rba5-py", ["python", "--version"]),
    ("RNAfold", "rba5-py", ["RNAfold", "--version"]),
    ("mmseqs", "rba5-py", ["mmseqs", "version"]),
    ("cmscan", "rba5-py", ["cmscan", "-h"]),
    ("blastn", "rba5-py", ["blastn", "-version"]),
    ("contrafold", "rba5-py", ["contrafold", "--version"]),
    ("mxfold2", "rba5-mxfold2", ["mxfold2", "--version"]),
]
PKGS = ["numpy", "pandas", "parasail", "Bio", "matplotlib", "scipy"]
PKG_NAMES = ["numpy", "pandas", "parasail", "biopython", "matplotlib", "scipy"]


def first_line(env: str, cmd: list[str]) -> str:
    try:
        r = subprocess.run([f"/data/conda/envs/{env}/bin/{cmd[0]}"] + cmd[1:],
                           capture_output=True, text=True, timeout=30)
        return (r.stdout + r.stderr).strip().split("\n")[0][:90]
    except Exception as exc:  # noqa: BLE001 - any failure is "unavailable"
        return f"unavailable ({type(exc).__name__})"


def main() -> None:
    out = [
        "# Tool and data versions, as recorded on the machine the results were "
        "produced on.",
        "# Regenerate with scripts/record_versions.py; do not edit by hand.",
        f"recorded: {datetime.date.today().isoformat()}",
        "",
        "environments:",
    ]
    for env in ENVS:
        here = pathlib.Path("/data/conda/envs") / env
        out.append(f"  {env}: {'present' if here.exists() else 'absent'}")
    out += ["", "tools:"]
    out += [f'  {n}: "{first_line(e, c)}"' for n, e, c in TOOLS]

    out += ["", "python_packages:"]
    expr = ("import " + ",".join(PKGS) + ";print(" +
            ",".join(f"{p}.__version__" for p in PKGS) + ")")
    r = subprocess.run(["/data/conda/envs/rba5-py/bin/python", "-c", expr],
                       capture_output=True, text=True)
    if r.returncode == 0:
        out += [f'  {k}: "{v}"' for k, v in zip(PKG_NAMES, r.stdout.split())]
    else:
        out.append("  # rba5-py could not be queried")
    r = subprocess.run(["/data/conda/envs/rba5-mxfold2/bin/python", "-c",
                        "import torch;print(torch.__version__)"],
                       capture_output=True, text=True)
    out.append(f'  torch_mxfold2_env: "{r.stdout.strip() or "unavailable"}"')

    out += ["", "data:", '  rfam: "15.2"',
            "  checksums: see docs/data_dictionary.md",
            '  root: "$RBA5_DATA_ROOT (default /data/rba5), not in git"']
    p = pathlib.Path("config/versions.yaml")
    p.parent.mkdir(exist_ok=True)
    p.write_text("\n".join(out) + "\n")
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
