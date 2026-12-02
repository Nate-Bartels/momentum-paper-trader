"""Freeze the research-selected parameters into config/strategy.toml (the file the live engine reads).

Any later change to config/strategy.toml changes the strategy fingerprint; the engine records the
fingerprint on every trade and the dashboard shows it, so modified strategies are always distinguishable.
Log every intentional change in CHANGES.md.
"""
import json, sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtrader.params import Params  # noqa: E402

s = json.loads(Path("results/backtest_summary.json").read_text())
p = Params(**s["params"])
lines = ["# FROZEN strategy parameters for the 6-month paper-trading test. Do not edit during the test;",
         "# if you must, record the change in CHANGES.md (the fingerprint below will no longer match).",
         "[meta]", f'selected_variant = "{s["chosen"]}"', f'frozen_at = "{datetime.now(timezone.utc).isoformat(timespec="seconds")}"',
         f'fingerprint = "{p.fingerprint()}"', "", "[strategy]"]
for k, v in p.to_dict().items():
    lines.append(f"{k} = " + (("true" if v else "false") if isinstance(v, bool) else f'"{v}"' if isinstance(v, str) else repr(v)))
Path("config/strategy.toml").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
