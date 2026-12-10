#!/home/liuzh/penguin-frontier-eval/.venv/bin/python
"""
Autonomous multi-round supervisor for Codex CLI 0.175.0 + DeepSeek-V4.1-Flash-1017 (max)
on FrontierHarness Eval v1.1 (Rounds 1..4).
All files, logs, and temp directories strictly reside on /srv/data/home/liuzh/12.8 (zero SSD writes).
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(os.environ.get("FHE_ROOT", "/srv/data/home/liuzh/12.8"))
TMP_DIR = ROOT / "tmp"
TMP_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
os.umask(0o077)

os.environ["TMPDIR"] = str(TMP_DIR)
os.environ["TMP"] = str(TMP_DIR)
os.environ["TEMP"] = str(TMP_DIR)
os.environ["HARBOR_TELEMETRY"] = "0"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
os.environ["PATH"] = str(ROOT / "tools") + ":" + os.environ.get("PATH", "/usr/bin:/bin")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_single_trial import cleanup_trial_docker

SMOKE_TASKS = [
    "adaptive-rejection-sampler",
    "wal-recovery-ordering",
]

READY_LPT_ORDER = [
    "sam-cell-seg",
    "install-windows-3.11",
    "mteb-leaderboard",
    "fix-ocaml-gc",
    "hf-model-inference",
    "pytorch-model-cli",
    "pytorch-model-recovery",
    "wal-recovery-ordering",
    "session-window-debug",
    "gcode-to-text",
    "constraints-scheduling",
    "nginx-request-logging",
    "kv-store-grpc",
    "fix-code-vulnerability",
]

FRONT_TASKS = [
    "sam-cell-seg",
    "vpp-loss-divergence",
    "batched-eval-parity",
    "install-windows-3.11",
    "video-processing",
    "mteb-leaderboard",
    "caffe-cifar-10",
    "freecad-impeller",
    "schemelike-metacircular-eval",
    "music-harmony",
    "embedding-drift-monitor",
    "filter-js-from-html",
    "rstan-to-pystan",
    "gsea-proteomics",
    "fix-ocaml-gc",
    "dna-assembly",
    "intrastat-meldung",
    "portfolio-optimization",
    "make-doom-for-mips",
    "glycan-ms2-elucidation",
]

ROUND_BATCHES = [
    "01_run1_full62",
    "02_run2_full62",
    "03_run3_full62",
    "04_run4_full62",
]


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get_ordered_62_tasks() -> list[str]:
    frozen = read_json(ROOT / "cache/frozen.json")
    tasks = sorted(frozen["tasks"].keys())
    assert len(tasks) == 62, f"Expected 62 tasks, got {len(tasks)}"
    ordered = []
    for t in READY_LPT_ORDER + FRONT_TASKS + tasks:
        if t in tasks and t not in ordered:
            ordered.append(t)
    assert len(ordered) == 62 and set(ordered) == set(tasks)
    return ordered


def score_trial(jobs_dir: Path, task_name: str, trial_id: str) -> dict:
    frozen = read_json(ROOT / "cache/frozen.json")
    task_meta = frozen["tasks"][task_name]
    subset = task_meta["subset"]

    results = list((jobs_dir / trial_id).glob("*__*/result.json"))
    if len(results) != 1:
        return {
            "task": task_name,
            "subset": subset,
            "trial": trial_id,
            "state": "not_finished",
            "measured": False,
            "category": "unscored",
        }
    res_file = results[0]
    try:
        z = read_json(res_file)
    except Exception as exc:
        return {
            "task": task_name,
            "subset": subset,
            "trial": trial_id,
            "state": "not_finished",
            "measured": False,
            "category": "unscored",
            "audit_error": str(exc)[:200],
        }

    tr_dir = res_file.parent
    agent_res = z.get("agent_result") or {}
    meta = agent_res.get("metadata") or {}
    ver_res = z.get("verifier_result") or {}
    rewards = ver_res.get("rewards") or {}
    reward = rewards.get("reward")
    exc_info = z.get("exception_info") or {}
    exc_type = exc_info.get("exception_type")

    started_at = z.get("started_at")
    finished_at = z.get("finished_at")
    wall_sec = None
    ag_exec = z.get("agent_execution") or {}
    if ag_exec.get("started_at") and ag_exec.get("finished_at"):
        try:
            t0 = datetime.datetime.fromisoformat(ag_exec["started_at"].replace("Z", "+00:00"))
            t1 = datetime.datetime.fromisoformat(ag_exec["finished_at"].replace("Z", "+00:00"))
            wall_sec = round((t1 - t0).total_seconds(), 2)
        except Exception:
            pass

    n_in = int(agent_res.get("n_input_tokens") or 0)
    n_out = int(agent_res.get("n_output_tokens") or 0)
    n_cache = int(agent_res.get("n_cache_tokens") or 0)
    cost = agent_res.get("cost_usd")
    requests = meta.get("requests")
    reasoning_tokens = meta.get("reasoning_output_tokens")

    session_files = sorted((tr_dir / "agent/sessions").rglob("rollout-*.jsonl")) if (tr_dir / "agent/sessions").exists() else []
    models_seen = set()
    efforts_seen = set()
    providers_seen = set()
    error_events = []
    for sf in session_files:
        for line in sf.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            rtype = rec.get("type")
            payload = rec.get("payload") or {}
            if rtype == "session_meta" and isinstance(payload, dict):
                if payload.get("model_provider"):
                    providers_seen.add(payload["model_provider"])
            elif rtype == "turn_context" and isinstance(payload, dict):
                if payload.get("model"):
                    models_seen.add(payload["model"])
                if payload.get("effort"):
                    efforts_seen.add(payload["effort"])
            elif rtype == "event_msg" and isinstance(payload, dict):
                if payload.get("type") == "error":
                    error_events.append(str(payload.get("message") or "error")[:200])

    install_ok = False
    install_path = tr_dir / "agent/codex-install.json"
    if install_path.exists():
        try:
            inst = read_json(install_path)
            install_ok = "codex-cli 0.175.0" in inst.get("codex_version", "")
        except Exception:
            pass

    secret_scrubbed = not (tr_dir / "agent/.codex-home/auth.json").exists()

    verifier_ok = False
    tests_summary = None
    failed_tests = []
    ctrf_file = tr_dir / "verifier/ctrf.json"
    rd_file = tr_dir / "verifier/reward_details.json"
    if ctrf_file.exists():
        try:
            ctrf_data = read_json(ctrf_file)
            summary = (ctrf_data.get("results") or {}).get("summary") or {}
            tests_summary = {k: summary.get(k) for k in ("tests", "passed", "failed", "other")}
            failed_tests = [
                item.get("name")
                for item in (ctrf_data.get("results") or {}).get("tests", [])
                if item.get("status") == "failed"
            ]
            verifier_ok = summary.get("tests", 0) > 0 and (
                summary.get("passed") == summary.get("tests") if reward == 1 else summary.get("failed", 0) > 0
            )
        except Exception:
            pass
    if not verifier_ok and rd_file.exists() and reward in (0, 1, 0.0, 1.0):
        try:
            rd = read_json(rd_file)
            checks_list = rd.get("checks", [])
            if checks_list:
                passed_c = sum(1 for c in checks_list if c.get("passed"))
                failed_c = len(checks_list) - passed_c
                if (reward == 1 and failed_c == 0) or (reward == 0 and failed_c > 0):
                    tests_summary = {"tests": len(checks_list), "passed": passed_c, "failed": failed_c, "other": 0}
                    failed_tests = [c.get("name") for c in checks_list if not c.get("passed")]
                    verifier_ok = True
        except Exception:
            pass
    if not verifier_ok and task_name in frozen.get("custom_verifiers", []):
        verifier_ok = reward in (0, 1, 0.0, 1.0) and (tr_dir / "verifier/test-stdout.txt").exists()

    checks = {
        "model": models_seen == {"deepseek-flash"} and providers_seen == {"penguin_go"},
        "thinking": efforts_seen == {"max"},
        "install": install_ok,
        "secret_scrubbed": secret_scrubbed,
        "task_checksum": z.get("task_checksum") == task_meta["checksum"],
        "tokens_recorded": n_in > 0 and n_out > 0 and cost is not None and cost > 0,
        "verifier": verifier_ok,
    }
    failed_checks = [k for k, v in checks.items() if not v]

    timed_out = exc_type == "AgentTimeoutError"
    non_fatal_exc = exc_type in (None, "AgentTimeoutError", "ApiRateLimitError")
    measured = (
        checks["install"]
        and checks["secret_scrubbed"]
        and checks["task_checksum"]
        and checks["verifier"]
        and (checks["tokens_recorded"] or timed_out)
        and non_fatal_exc
        and reward in (0, 1, 0.0, 1.0)
    )

    # RFC & Harbor rule: Once Codex ran (or timed out solving the task) and Verifier graded it, it is directly scored (0 or 1).
    # Only a pure 0-token startup failure before any model call is treated as transport_or_startup_error.
    if not session_files or (n_in == 0 and n_out == 0 and not timed_out):
        category = "transport_or_startup_error"
    elif not checks["verifier"]:
        category = "verifier_error"
    else:
        category = "scored"

    return {
        "task": task_name,
        "subset": subset,
        "trial": trial_id,
        "state": "ended",
        "measured": measured,
        "category": category,
        "reward": int(reward) if reward in (0, 1, 0.0, 1.0) else reward,
        "requests": requests,
        "cost": cost,
        "input_tokens": n_in,
        "cached_input_tokens": n_cache,
        "uncached_input_tokens": max(0, n_in - n_cache),
        "output_tokens": n_out,
        "reasoning_output_tokens": reasoning_tokens,
        "agent_wall_seconds": wall_sec,
        "timed_out": timed_out,
        "exception": exc_type,
        "audits": checks,
        "failed_checks": failed_checks,
        "tests": tests_summary,
        "failed_tests": failed_tests,
        "error_events": error_events,
        "started_at": started_at,
        "finished_at": finished_at,
        "source": str(res_file),
    }


class ExistingTrialProcess:
    def __init__(self, pid: int, trial: str):
        self.pid = pid
        self.trial = trial.encode()
        self.returncode = 0

    def poll(self):
        cmdline_path = Path(f"/proc/{self.pid}/cmdline")
        try:
            argv = cmdline_path.read_bytes().rstrip(b"\x00").split(b"\x00")
            if self.trial in argv:
                return None
        except OSError:
            pass
        return 0


def find_running_trials() -> dict[str, int]:
    running = {}
    target_script = os.fsencode(ROOT / "scripts/run_single_trial.py")
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = path.read_bytes().rstrip(b"\x00").split(b"\x00")
        except OSError:
            continue
        if target_script in argv and b"--trial" in argv:
            idx = argv.index(b"--trial")
            if idx + 1 < len(argv):
                trial_str = argv[idx + 1].decode("utf-8", errors="replace")
                running[trial_str] = int(path.parent.name)
    return running


def run_batch(
    batch_name: str,
    tasks: list[str],
    concurrency: int,
    max_attempts: int = 2,
) -> dict:
    jobs_dir = ROOT / "jobs" / batch_name
    logs_dir = jobs_dir / "_logs"
    audit_dir = jobs_dir / "_audit"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    progress_path = ROOT / "reports" / f"{batch_name}-progress.json"
    reviewed_path = ROOT / "reports" / f"{batch_name}-summary.json"

    if reviewed_path.exists():
        try:
            existing_rev = read_json(reviewed_path)
            if (
                existing_rev.get("valid_tasks") == len(tasks)
                and existing_rev.get("scored_tasks") == len(tasks)
                and existing_rev.get("finished_tasks") == len(tasks)
            ):
                print(
                    f"=== [{batch_name}] Already completed {len(tasks)}/{len(tasks)} valid & scored tasks "
                    f"(passes={existing_rev['passes']['total']}/{len(tasks)}, "
                    f"cost=${existing_rev['estimated_cost_usd']:.4f}), reusing summary ===",
                    flush=True,
                )
                return existing_rev
        except Exception:
            pass

    pending = [(t, 1) for t in tasks]
    active: dict[str, tuple[str, int, object]] = {}
    recorded: dict[str, dict] = {}
    all_attempts: list[dict] = []
    admitted_at = 0.0

    live_procs = find_running_trials()
    still_pending = []
    for task, _ in pending:
        adopted_or_done = False
        for att in range(max_attempts, 0, -1):
            trial = f"{batch_name}-{task}-a{att}"
            if trial in live_procs:
                pid = live_procs[trial]
                active[trial] = (task, att, ExistingTrialProcess(pid, trial))
                adopted_or_done = True
                print(f"[{batch_name}] [adopted running] {task} ({trial}) pid={pid}", flush=True)
                break
            if (jobs_dir / trial).exists():
                row = score_trial(jobs_dir, task, trial)
                row["attempt"] = att
                write_json(audit_dir / f"{trial}.json", row)
                all_attempts.append(row)
                cleanup_trial_docker(jobs_dir, trial)
                if row.get("measured") and row.get("category") == "scored":
                    recorded[task] = row
                    adopted_or_done = True
                    print(
                        f"[{batch_name}] [scored existing] {task} ({trial}): "
                        f"reward={row.get('reward')}, cost=${row.get('cost')}",
                        flush=True,
                    )
                    break
        if not adopted_or_done:
            next_att = 1
            for att in range(max_attempts, 0, -1):
                if (jobs_dir / f"{batch_name}-{task}-a{att}").exists():
                    next_att = att + 1
                    break
            still_pending.append((task, next_att))
    pending = still_pending

    started_wall = time.time()
    print(
        f"=== [{batch_name}] Starting: {len(active)} active, {len(pending)} pending, "
        f"{len(recorded)} scored (total={len(tasks)}, concurrency={concurrency}) at {utc_now()} ===",
        flush=True,
    )

    while True:
        for trial, (task, attempt, proc) in list(active.items()):
            if proc.poll() is None:
                continue
            row = score_trial(jobs_dir, task, trial)
            row["worker_exit"] = proc.returncode
            row["attempt"] = attempt
            write_json(audit_dir / f"{trial}.json", row)
            all_attempts.append(row)
            del active[trial]
            cleanup_trial_docker(jobs_dir, trial)

            ms = row.get("measured")
            cat = row.get("category")
            rw = row.get("reward")
            rq = row.get("requests")
            cs = row.get("cost")
            fc = row.get("failed_checks")
            print(
                f"[{batch_name}] [finished] {task} ({trial}): measured={ms}, category={cat}, "
                f"reward={rw}, requests={rq}, cost={cs}, failed_checks={fc}",
                flush=True,
            )

            if (not ms or cat != "scored") and attempt < max_attempts and cat in ("transport_or_startup_error", "verifier_error"):
                next_att = attempt + 1
                print(
                    f"[{batch_name}] [retrying] {task} on attempt {next_att} (reason: category={cat})",
                    flush=True,
                )
                pending.insert(0, (task, next_att))
            else:
                recorded[task] = row

        while pending and len(active) < concurrency and time.monotonic() >= admitted_at:
            task, attempt = pending.pop(0)
            trial = f"{batch_name}-{task}-a{attempt}"
            while (jobs_dir / trial).exists():
                attempt += 1
                trial = f"{batch_name}-{task}-a{attempt}"
            log_path = logs_dir / f"{trial}.log"
            cmd = [
                sys.executable,
                str(ROOT / "scripts/run_single_trial.py"),
                "--task",
                task,
                "--trial",
                trial,
                "--jobs-dir",
                str(jobs_dir),
            ]
            with log_path.open("w") as log_file:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(ROOT),
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    env=os.environ.copy(),
                )
            active[trial] = (task, attempt, proc)
            admitted_at = time.monotonic() + 2.5
            print(
                f"[{batch_name}] [launched] {task} ({trial}) pid={proc.pid} "
                f"[active={len(active)}/{concurrency}, queued={len(pending)}]",
                flush=True,
            )

        rows_list = [recorded[t] for t in tasks if t in recorded]
        valid_count = sum(1 for r in rows_list if r.get("measured"))
        scored_count = sum(1 for r in rows_list if r.get("measured") and r.get("category") == "scored")
        pass_count = sum(1 for r in rows_list if r.get("measured") and r.get("reward") == 1)
        tb21_total = sum(1 for r in rows_list if r.get("subset") == "tb21")
        tb40_total = sum(1 for r in rows_list if r.get("subset") != "tb21")
        tb21_passes = sum(1 for r in rows_list if r.get("measured") and r.get("reward") == 1 and r.get("subset") == "tb21")
        tb40_passes = sum(1 for r in rows_list if r.get("measured") and r.get("reward") == 1 and r.get("subset") != "tb21")
        total_cost = round(sum(r.get("cost") or 0.0 for r in rows_list), 6)
        total_in = sum(r.get("input_tokens") or 0 for r in rows_list)
        total_cache = sum(r.get("cached_input_tokens") or 0 for r in rows_list)
        total_out = sum(r.get("output_tokens") or 0 for r in rows_list)

        progress = {
            "batch_name": batch_name,
            "harness": "codex-cli",
            "harness_version": "0.175.0",
            "model": "penguin-go/deepseek-flash",
            "Canonical_model": "DeepSeek-V4.1-Flash-1017",
            "reasoning_effort": "max",
            "updated_at": utc_now(),
            "elapsed_wall_seconds": round(time.time() - started_wall, 1),
            "concurrency": concurrency,
            "running": list(active.keys()),
            "running_count": len(active),
            "queued_count": len(pending),
            "planned_tasks": len(tasks),
            "finished_tasks": len(rows_list),
            "valid_tasks": valid_count,
            "scored_tasks": scored_count,
            "passes": {
                "total": pass_count,
                "tb21": tb21_passes,
                "tb40": tb40_passes,
                "tb21_finished": tb21_total,
                "tb40_finished": tb40_total,
            },
            "pass_rate": round(pass_count / len(tasks), 6) if tasks else 0.0,
            "categories": dict(Counter(r.get("category", "unknown") for r in rows_list)),
            "tokens": {
                "total_input_tokens": total_in,
                "cached_input_tokens": total_cache,
                "uncached_input_tokens": max(0, total_in - total_cache),
                "output_tokens": total_out,
            },
            "estimated_cost_usd": total_cost,
            "rows": rows_list,
        }
        write_json(progress_path, progress)
        if not pending and not active:
            break
        time.sleep(3)

    write_json(reviewed_path, progress)
    print(
        f"=== [{batch_name}] Completed at {utc_now()}: valid={progress['valid_tasks']}/{len(tasks)}, "
        f"passes={progress['passes']['total']}/{len(tasks)} ({progress['pass_rate']*100:.2f}%), "
        f"tb21={progress['passes']['tb21']}/{progress['passes']['tb21_finished']}, "
        f"tb40={progress['passes']['tb40']}/{progress['passes']['tb40_finished']}, "
        f"cost=${progress['estimated_cost_usd']:.4f} ===",
        flush=True,
    )
    export_script = ROOT / "scripts/export_benchmark.py"
    if export_script.exists():
        subprocess.run([sys.executable, str(export_script)], check=False)
    return progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["smoke", "full62", "round2", "round3", "round4", "rounds1to4", "auto"],
        default="rounds1to4",
    )
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()

    lock_path = ROOT / "jobs/supervisor.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)

        if args.mode in ("smoke", "auto"):
            smoke_summary = run_batch(
                batch_name="00_smoke_2tasks",
                tasks=SMOKE_TASKS,
                concurrency=min(2, args.concurrency),
                max_attempts=2,
            )
            if smoke_summary["valid_tasks"] != len(SMOKE_TASKS):
                raise SystemExit(
                    f"Smoke validation did not pass all integrity checks: "
                    f"valid={smoke_summary['valid_tasks']}/{len(SMOKE_TASKS)}. Stopping before full62."
                )
            print("[supervisor] 2-task smoke validation passed all checks!", flush=True)

        full_tasks = get_ordered_62_tasks()
        if args.mode in ("full62", "auto"):
            run_batch("01_run1_full62", full_tasks, args.concurrency, max_attempts=2)
        elif args.mode == "round2":
            run_batch("02_run2_full62", full_tasks, args.concurrency, max_attempts=2)
        elif args.mode == "round3":
            run_batch("03_run3_full62", full_tasks, args.concurrency, max_attempts=2)
        elif args.mode == "round4":
            run_batch("04_run4_full62", full_tasks, args.concurrency, max_attempts=2)
        elif args.mode == "rounds1to4":
            for b_name in ROUND_BATCHES:
                summary = run_batch(b_name, full_tasks, args.concurrency, max_attempts=2)
                if summary.get("valid_tasks") != len(full_tasks):
                    print(
                        f"[supervisor] WARNING: {b_name} finished with valid={summary.get('valid_tasks')}/{len(full_tasks)}",
                        flush=True,
                    )
            print(f"[supervisor] All 4 rounds (01..04) completed at {utc_now()}!", flush=True)


if __name__ == "__main__":
    main()
