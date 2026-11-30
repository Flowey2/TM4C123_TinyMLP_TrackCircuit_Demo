# -*- coding: utf-8 -*-
"""Add model_inference.c to an IAR .ewp file (idempotent)."""
from __future__ import annotations

import argparse
import re
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ewp")
    args = ap.parse_args()
    p = Path(args.ewp)
    t = p.read_text(encoding="utf-8", errors="replace")

    # Fix a previously bad insertion, if any.
    t = t.replace(r"<name>$\model_inference.c</name>",
                  r"<name>$PROJ_DIR$\model_inference.c</name>")

    if "model_inference.c" not in t:
        lines = t.splitlines(keepends=True)
        out = []
        inserted = False
        i = 0
        while i < len(lines):
            out.append(lines[i])
            if (r"$PROJ_DIR$\main.c</name>" in lines[i]) and not inserted:
                while "</file>" not in lines[i]:
                    i += 1
                    out.append(lines[i])
                out.append("    <file>\n")
                out.append(r"        <name>$PROJ_DIR$\model_inference.c</name>" + "\n")
                out.append("    </file>\n")
                inserted = True
            i += 1
        if not inserted:
            raise SystemExit("main.c <file> entry not found")
        t = "".join(out)
        p.write_text(t, encoding="utf-8")
        print("inserted model_inference.c")
    else:
        p.write_text(t, encoding="utf-8")
        print("model_inference.c already present (or fixed)")

    for m in re.finditer(r"<file>\s*<name>(.*?)</name>\s*</file>", t, re.S):
        print(" ", m.group(1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())