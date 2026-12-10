#!/home/liuzh/penguin-frontier-eval/.venv/bin/python
"""Display live progress of the Codex CLI FrontierHarness Eval v1.1 run on /srv/data/home/liuzh/12.8."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

ROOT = Path(os.environ.get("FHE_ROOT", "/srv/data/home/liuzh/12.8"))


def main():
    for name in ("01_run1_full62", "02_run2_full62", "03_run3_full62", "04_run4_full62"):
        prog_path = ROOT / "reports" / f"{name}-progress.json"
        if not prog_path.exists():
            print(f"[{name}] Not started yet.")
            continue
        p = json.loads(prog_path.read_text())
        print(
            f"=== {name} (updated {p.get('updated_at')}, elapsed {p.get('elapsed_wall_seconds')}s) ===\n"
            f"  Progress : {p.get('finished_tasks')}/{p.get('planned_tasks')} finished "
            f"(running={p.get('running_count')}, queued={p.get('queued_count')}, valid={p.get('valid_tasks')})\n"
            f"  Passes   : {p['passes']['total']}/{p.get('finished_tasks')} ({p.get('pass_rate', 0)*100:.2f}%) "
            f"[TB2.1: {p['passes']['tb21']}/{p['passes']['tb21_finished']}, "
            f"TB4.0: {p['passes']['tb40']}/{p['passes']['tb40_finished']}]\n"
            f"  Cost USD : ${p.get('estimated_cost_usd', 0):.4f} "
            f"(in={p['tokens']['total_input_tokens']:,}, cache={p['tokens']['cached_input_tokens']:,}, out={p['tokens']['output_tokens']:,})\n"
            f"  Running  : {p.get('running')}"
        )

    df_out = subprocess.run(["df", "-h", "/", "/srv/data"], capture_output=True, text=True).stdout
    print("\n=== Disk Usage ===")
    print(df_out.strip())


if __name__ == "__main__":
    main()
