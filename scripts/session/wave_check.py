"""Post-wave check for the acceptance-loop repair stems.

Per stem: edge audit (weak-point count + min gradient), line-straightness of the delivered
sheet, and sheet-vs-mirror freshness. Usage: python scripts/session/wave_check.py [stem ...]
(default: the nine wave stems).
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = "/home/asdf/pagedewarp/work"
PY = os.path.join(os.path.dirname(REPO), ".venv", "bin", "python")

WAVE = [
    "IMG_20251229_122456",
    "IMG_20260129_202756",
    "IMG_20260506_224412",
    "IMG_20260506_224625",
    "IMG_20260506_224633",
    "IMG_20260506_224649",
    "IMG_20260506_224658",
    "IMG_20260506_224716",
    "IMG_20260506_225339",
]


def audit_stem(stem: str, env) -> tuple[str, str]:
    d = tempfile.mkdtemp(prefix="wc_")
    try:
        os.symlink(f"{WORK}/loop_{stem}.json", f"{d}/loop_{stem}.json")
        r = subprocess.run([PY, f"{REPO}/scripts/session/check_loop_edges.py", d],
                           capture_output=True, text=True, env=env, cwd=REPO)
        for line in r.stdout.splitlines():
            if line.startswith(stem):
                p = line.split()
                return p[2], p[3]  # weak count, min grad
        return "?", "?"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def straightness(sheet: str, env) -> tuple[str, str]:
    r = subprocess.run([PY, f"{REPO}/scripts/session/line_straightness.py", sheet],
                       capture_output=True, text=True, env=env, cwd=REPO)
    for line in r.stdout.splitlines():
        p = line.split()
        if "lines" in p and "median" in p:
            return p[p.index("lines") + 1], p[p.index("median") + 1]
    return "?", "?"


def main() -> None:
    stems = sys.argv[1:] or WAVE
    env = dict(os.environ, TMPDIR="/home/asdf/pagedewarp/tmp3")
    print(f"{'stem':26s} {'weak':>4s} {'min_grad':>8s} {'lines':>5s} {'wobble_px':>9s}  sheet")
    for stem in stems:
        loop = f"{WORK}/loop_{stem}.json"
        sheet = f"{WORK}/loop_out/{stem}_sheet.jpg"
        if not os.path.exists(loop):
            print(f"{stem:26s}  NO LOOP")
            continue
        weak, mg = audit_stem(stem, env)
        if os.path.exists(sheet):
            nl, med = straightness(sheet, env)
            tag = "STALE" if os.path.getmtime(sheet) < os.path.getmtime(loop) else "fresh"
        else:
            nl = med = "?"
            tag = "MISSING"
        print(f"{stem:26s} {weak:>4s} {mg:>8s} {nl:>5s} {med:>9s}  {tag}")


if __name__ == "__main__":
    main()
