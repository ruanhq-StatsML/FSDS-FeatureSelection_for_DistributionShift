"""Minimal karpathy-style configurator: exec a config file and/or --key=value overrides.

Usage from train.py:
  exec(open('configurator.py').read())
"""
import sys
from pathlib import Path

for arg in sys.argv[1:]:
    if arg.startswith("--"):
        arg = arg[2:]
    if "=" in arg:
        key, val = arg.split("=", 1)
        if key.endswith(".py") or "/" in key or key.startswith("config"):
            # treat as config file path if it looks like one and exists
            pass
        try:
            # bool / int / float / str
            if val.lower() in ("true", "false"):
                globals()[key] = val.lower() == "true"
            elif val.isdigit() or (val.startswith("-") and val[1:].isdigit()):
                globals()[key] = int(val)
            else:
                try:
                    globals()[key] = float(val)
                except ValueError:
                    globals()[key] = val
        except Exception:
            pass
    else:
        cfg = Path(arg)
        if cfg.suffix == ".py" and cfg.exists():
            print(f"overriding config with {cfg}")
            exec(compile(cfg.read_text(), str(cfg), "exec"), globals())
        elif Path("config") / f"{arg}.py" if not arg.endswith(".py") else Path(arg):
            p = Path(arg) if arg.endswith(".py") else Path("config") / f"{arg}.py"
            if p.exists():
                print(f"overriding config with {p}")
                exec(compile(p.read_text(), str(p), "exec"), globals())
