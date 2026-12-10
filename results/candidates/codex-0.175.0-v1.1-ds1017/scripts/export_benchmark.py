#!/home/liuzh/penguin-frontier-eval/.venv/bin/python
"""
Export multi-round (Rounds 1..4) Codex CLI 0.175.0 + DeepSeek-V4.1-Flash-1017 (max) results
on FrontierHarness Eval v1.1 into Prism-Shadow/penguin-harness-benchmark & Harbor RFC format,
and compute full multi-round statistics (Mean, Sample Variance, StdDev, SE, 95% CI, Subset stats,
and per-task k/4 head-to-head comparison against PenguinHarness 0.2.18).
"""
from __future__ import annotations

from collections import Counter
import datetime
import json
import math
from pathlib import Path
import shutil
import yaml

ROOT = Path(os.environ.get("FHE_ROOT", "/srv/data/home/liuzh/12.8"))
ROUND_BATCHES = [
    (1, "01_run1_full62"),
    (2, "02_run2_full62"),
    (3, "03_run3_full62"),
    (4, "04_run4_full62"),
]
PENGUIN_RUN_DIRS = [
    (1, Path("/home/liuzh/penguin-frontier-eval/runs/prompt-v8-full62-r1-20261124/reviewed.json")),
    (2, Path("/home/liuzh/penguin-frontier-eval/runs/prompt-v8-full62-r2-20261124/reviewed.json")),
    (3, Path("/home/liuzh/penguin-frontier-eval/runs/prompt-v8-full62-r3-20261124/reviewed.json")),
    (4, Path("/home/liuzh/penguin-frontier-eval/runs/prompt-v8-full62-r4-20261124/reviewed.json")),
]

EXPORT_DIR = ROOT / "benchmark-export/submissions/frontier-harness-eval/1.1.0/codex-0-175-0-deepseek-flash-1017"
EXP_DIR = ROOT / "benchmark-export/experiments/frontier-harness-eval/codex-0-175-0-deepseek-flash-1017"
LEADERBOARD_DIR = ROOT / "benchmark-export/leaderboards/frontier-harness-eval"
REPORT_MD = ROOT / "reports/codex-vs-penguin-report.md"
REPORT_JSON = ROOT / "reports/codex-vs-penguin-summary.json"
MULTI_ROUND_JSON = ROOT / "reports/multi_round_summary.json"

# t-critical values (two-sided 95% CI) for df = 1, 2, 3
T_CRIT_95 = {1: 12.7062, 2: 4.3027, 3: 3.1824}


def compute_series_stats(values: list[float]) -> dict:
    n = len(values)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "sample_variance": None,
            "population_variance": None,
            "sample_std": None,
            "population_std": None,
            "standard_error": None,
            "ci95_normal_half_width": None,
            "ci95_t_half_width": None,
            "min": None,
            "max": None,
            "sum": 0.0,
            "values": [],
        }
    mean_val = sum(values) / n
    pop_var = sum((x - mean_val) ** 2 for x in values) / n
    pop_std = math.sqrt(pop_var)
    if n >= 2:
        samp_var = sum((x - mean_val) ** 2 for x in values) / (n - 1)
        samp_std = math.sqrt(samp_var)
        se = samp_std / math.sqrt(n)
        ci_norm = 1.959964 * se
        t_val = T_CRIT_95.get(n - 1, 1.959964)
        ci_t = t_val * se
    else:
        samp_var = 0.0
        samp_std = 0.0
        se = 0.0
        ci_norm = 0.0
        ci_t = 0.0

    return {
        "n": n,
        "mean": round(mean_val, 6),
        "sample_variance": round(samp_var, 6),
        "population_variance": round(pop_var, 6),
        "sample_std": round(samp_std, 6),
        "population_std": round(pop_std, 6),
        "standard_error": round(se, 6),
        "ci95_normal_half_width": round(ci_norm, 6),
        "ci95_t_half_width": round(ci_t, 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
        "sum": round(sum(values), 6),
        "values": [round(v, 6) for v in values],
    }


def load_frozen_subsets() -> dict[str, str]:
    frozen = json.loads((ROOT / "cache/frozen.json").read_text())
    return {k: v["subset"] for k, v in frozen["tasks"].items()}


def load_penguin_rounds(subsets: dict[str, str]) -> dict:
    rounds_info = []
    per_task: dict[str, dict[int, dict]] = {t: {} for t in subsets}
    for r_idx, path in PENGUIN_RUN_DIRS:
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        rows = d.get("rows", [])
        total_pass = sum(1 for r in rows if r.get("reward") == 1)
        tb21_pass = sum(1 for r in rows if r.get("reward") == 1 and subsets.get(r["task"]) == "tb21")
        tb40_pass = sum(1 for r in rows if r.get("reward") == 1 and subsets.get(r["task"]) != "tb21")
        cost = round(sum(float(r.get("cost") or 0.0) for r in rows), 6)
        in_tok = sum(int(r.get("input") or 0) for r in rows)
        cache_tok = sum(int(r.get("cache_read") or 0) for r in rows)
        out_tok = sum(int(r.get("output") or 0) for r in rows)
        rounds_info.append({
            "round": r_idx,
            "valid_tasks": len(rows),
            "passes_total": total_pass,
            "passes_tb21": tb21_pass,
            "passes_tb40": tb40_pass,
            "pass_rate_pct": round(total_pass / 62 * 100.0, 4),
            "tb21_rate_pct": round(tb21_pass / 45 * 100.0, 4),
            "tb40_rate_pct": round(tb40_pass / 17 * 100.0, 4),
            "cost_usd": cost,
            "input_tokens": in_tok,
            "cached_input_tokens": cache_tok,
            "output_tokens": out_tok,
        })
        for r in rows:
            t = r["task"]
            if t in per_task:
                per_task[t][r_idx] = {
                    "reward": int(r.get("reward") or 0),
                    "cost": float(r.get("cost") or 0.0),
                    "requests": r.get("requests"),
                    "seconds": r.get("seconds"),
                    "timed_out": bool(r.get("timed_out")),
                }

    return {
        "submission_id": "penguinharness-0-2-18-deepseek-flash-1017",
        "agent_name": "PenguinHarness",
        "agent_version": "0.2.18",
        "model": "DeepSeek-V4.1-Flash-1017 (penguin-go/deepseek-flash, max)",
        "completed_rounds": len(rounds_info),
        "rounds": rounds_info,
        "stats": {
            "passes_total": compute_series_stats([r["passes_total"] for r in rounds_info]),
            "pass_rate_pct": compute_series_stats([r["pass_rate_pct"] for r in rounds_info]),
            "passes_tb21": compute_series_stats([r["passes_tb21"] for r in rounds_info]),
            "tb21_rate_pct": compute_series_stats([r["tb21_rate_pct"] for r in rounds_info]),
            "passes_tb40": compute_series_stats([r["passes_tb40"] for r in rounds_info]),
            "tb40_rate_pct": compute_series_stats([r["tb40_rate_pct"] for r in rounds_info]),
            "cost_usd": compute_series_stats([r["cost_usd"] for r in rounds_info]),
        },
        "per_task": per_task,
    }


def main():
    subsets = load_frozen_subsets()
    penguin = load_penguin_rounds(subsets)

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    LEADERBOARD_DIR.mkdir(parents=True, exist_ok=True)
    results_dir = EXPORT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    codex_completed_rounds = []
    codex_in_progress = []
    codex_per_task: dict[str, dict[int, dict]] = {t: {} for t in subsets}

    for r_idx, batch_name in ROUND_BATCHES:
        summary_path = ROOT / "reports" / f"{batch_name}-summary.json"
        progress_path = ROOT / "reports" / f"{batch_name}-progress.json"
        src_path = summary_path if summary_path.exists() else (progress_path if progress_path.exists() else None)
        if not src_path:
            continue

        data = json.loads(src_path.read_text())
        rows = data.get("rows", [])
        if not rows:
            continue

        is_complete = (
            summary_path.exists()
            and data.get("valid_tasks") == 62
            and data.get("scored_tasks") == 62
            and len(rows) == 62
        )

        attempt_tasks = {}
        for r in sorted(rows, key=lambda x: x["task"]):
            task_name = r["task"]
            attempt_tasks[task_name] = {
                "trial_name": r["trial"],
                "subset": r["subset"],
                "reward": r["reward"],
                "measured": r["measured"],
                "category": r["category"],
                "attempt": r.get("attempt", 1),
                "requests": r["requests"],
                "input_tokens": r["input_tokens"],
                "cached_input_tokens": r["cached_input_tokens"],
                "uncached_input_tokens": r["uncached_input_tokens"],
                "output_tokens": r["output_tokens"],
                "reasoning_output_tokens": r["reasoning_output_tokens"],
                "cost_usd": r["cost"],
                "agent_wall_seconds": r["agent_wall_seconds"],
                "timed_out": r["timed_out"],
                "exception": r["exception"],
            }
            codex_per_task[task_name][r_idx] = r
            src_res = Path(r["source"]) if r.get("source") else None
            if src_res and src_res.exists():
                t_out_dir = results_dir / task_name / f"attempt-{r_idx}"
                t_out_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_res, t_out_dir / "result.json")

        attempt_yaml = {
            "schema_version": 1,
            "submission_id": "codex-0-175-0-deepseek-flash-1017",
            "attempt": r_idx,
            "batch_name": batch_name,
            "complete": is_complete,
            "dataset": {
                "name": "frontier-harness-eval",
                "version": "1.1.0",
                "digest": "sha256:9236400fc1a6619eb72a663445c580417be9bbbab32f816c7dff76d0a96ab24a",
                "total_tasks": 62,
            },
            "agent": {
                "name": "Codex CLI",
                "org": "OpenAI",
                "version": "0.175.0",
                "adapter": "OfflineCodexAgent",
            },
            "model": {
                "name": "DeepSeek-V4.1-Flash-1017",
                "org": "DeepSeek",
                "provider": "penguin-go",
                "model_id": "deepseek-flash",
                "wire_api": "responses",
                "reasoning_effort": "max",
            },
            "summary": {
                "finished_tasks": data["finished_tasks"],
                "valid_tasks": data["valid_tasks"],
                "scored_tasks": data.get("scored_tasks", data["valid_tasks"]),
                "passes": data["passes"],
                "pass_rate": data["pass_rate"],
                "tokens": data["tokens"],
                "estimated_cost_usd": data["estimated_cost_usd"],
            },
            "tasks": attempt_tasks,
        }
        (EXPORT_DIR / f"attempt-{r_idx}.yaml").write_text(
            yaml.safe_dump(attempt_yaml, sort_keys=False, allow_unicode=True)
        )

        phase_dir = EXP_DIR / f"test-round-{r_idx}"
        phase_dir.mkdir(parents=True, exist_ok=True)
        (phase_dir / "summary.json").write_text(json.dumps(attempt_yaml["summary"], indent=2, ensure_ascii=False) + "\n")

        round_rec = {
            "round": r_idx,
            "batch_name": batch_name,
            "complete": is_complete,
            "finished_tasks": data["finished_tasks"],
            "valid_tasks": data["valid_tasks"],
            "scored_tasks": data.get("scored_tasks", data["valid_tasks"]),
            "single_attempt_tasks": sum(1 for r in rows if r.get("attempt", 1) == 1),
            "retried_startup_tasks": sum(1 for r in rows if r.get("attempt", 1) > 1),
            "passes_total": data["passes"]["total"],
            "passes_tb21": data["passes"]["tb21"],
            "passes_tb40": data["passes"]["tb40"],
            "tb21_finished": data["passes"]["tb21_finished"],
            "tb40_finished": data["passes"]["tb40_finished"],
            "pass_rate_pct": round(data["passes"]["total"] / 62 * 100.0, 4),
            "tb21_rate_pct": round(data["passes"]["tb21"] / 45 * 100.0, 4),
            "tb40_rate_pct": round(data["passes"]["tb40"] / 17 * 100.0, 4),
            "cost_usd": round(float(data["estimated_cost_usd"]), 6),
            "tokens": data["tokens"],
            "timed_out_tasks": [r["task"] for r in rows if r.get("timed_out")],
        }
        if is_complete:
            codex_completed_rounds.append(round_rec)
        else:
            codex_in_progress.append(round_rec)

    codex_stats = {
        "passes_total": compute_series_stats([r["passes_total"] for r in codex_completed_rounds]),
        "pass_rate_pct": compute_series_stats([r["pass_rate_pct"] for r in codex_completed_rounds]),
        "passes_tb21": compute_series_stats([r["passes_tb21"] for r in codex_completed_rounds]),
        "tb21_rate_pct": compute_series_stats([r["tb21_rate_pct"] for r in codex_completed_rounds]),
        "passes_tb40": compute_series_stats([r["passes_tb40"] for r in codex_completed_rounds]),
        "tb40_rate_pct": compute_series_stats([r["tb40_rate_pct"] for r in codex_completed_rounds]),
        "cost_usd": compute_series_stats([r["cost_usd"] for r in codex_completed_rounds]),
    }

    k_done = len(codex_completed_rounds)
    done_round_indices = [r["round"] for r in codex_completed_rounds]

    codex_k_dist = Counter()
    penguin_k_dist = Counter()
    task_comparison_rows = []
    for task_name in sorted(subsets.keys()):
        sub = subsets[task_name]
        c_rewards = [
            int(codex_per_task[task_name][r_idx]["reward"])
            for r_idx in done_round_indices
            if r_idx in codex_per_task[task_name]
        ]
        p_rewards = [
            int(penguin["per_task"][task_name][r_idx]["reward"])
            for r_idx in (1, 2, 3, 4)
            if r_idx in penguin["per_task"][task_name]
        ]
        c_pass_k = sum(c_rewards)
        p_pass_k = sum(p_rewards)
        codex_k_dist[f"{c_pass_k}/{len(c_rewards)}"] += 1
        penguin_k_dist[f"{p_pass_k}/{len(p_rewards)}"] += 1

        c_mean = (c_pass_k / len(c_rewards)) if c_rewards else 0.0
        p_mean = (p_pass_k / len(p_rewards)) if p_rewards else 0.0
        c_var = (
            sum((x - c_mean) ** 2 for x in c_rewards) / (len(c_rewards) - 1)
            if len(c_rewards) >= 2
            else 0.0
        )
        p_var = (
            sum((x - p_mean) ** 2 for x in p_rewards) / (len(p_rewards) - 1)
            if len(p_rewards) >= 2
            else 0.0
        )
        c_costs = [
            float(codex_per_task[task_name][r_idx].get("cost") or 0.0)
            for r_idx in done_round_indices
            if r_idx in codex_per_task[task_name]
        ]
        p_costs = [
            float(penguin["per_task"][task_name][r_idx].get("cost") or 0.0)
            for r_idx in (1, 2, 3, 4)
            if r_idx in penguin["per_task"][task_name]
        ]
        task_comparison_rows.append({
            "task": task_name,
            "subset": sub,
            "codex_passes": c_pass_k,
            "codex_rounds": len(c_rewards),
            "codex_rewards_by_round": {f"r{r_idx}": int(codex_per_task[task_name][r_idx]["reward"]) for r_idx in done_round_indices if r_idx in codex_per_task[task_name]},
            "codex_pass_rate": round(c_mean, 4),
            "codex_sample_variance": round(c_var, 4),
            "codex_mean_cost_usd": round(sum(c_costs) / len(c_costs), 4) if c_costs else 0.0,
            "penguin_passes": p_pass_k,
            "penguin_rounds": len(p_rewards),
            "penguin_rewards_by_round": {f"r{r_idx}": int(penguin["per_task"][task_name][r_idx]["reward"]) for r_idx in (1, 2, 3, 4) if r_idx in penguin["per_task"][task_name]},
            "penguin_pass_rate": round(p_mean, 4),
            "penguin_sample_variance": round(p_var, 4),
            "penguin_mean_cost_usd": round(sum(p_costs) / len(p_costs), 4) if p_costs else 0.0,
            "rate_diff_codex_minus_penguin": round(c_mean - p_mean, 4),
        })

    codex_any_pass = sum(1 for row in task_comparison_rows if row["codex_passes"] > 0)
    codex_all_pass = sum(1 for row in task_comparison_rows if row["codex_rounds"] > 0 and row["codex_passes"] == row["codex_rounds"])
    penguin_any_pass = sum(1 for row in task_comparison_rows if row["penguin_passes"] > 0)
    penguin_all_pass = sum(1 for row in task_comparison_rows if row["penguin_rounds"] > 0 and row["penguin_passes"] == row["penguin_rounds"])

    submission_yaml = {
        "schema_version": 1,
        "id": "codex-0-175-0-deepseek-flash-1017",
        "dataset": {
            "name": "frontier-harness-eval",
            "version": "1.1.0",
            "digest": "sha256:9236400fc1a6619eb72a663445c580417be9bbbab32f816c7dff76d0a96ab24a",
            "total_tasks": 62,
        },
        "agent": {
            "name": "Codex CLI",
            "org": "OpenAI",
            "version": "0.175.0",
            "ripgrep_version": "16.0.0",
            "url": "https://github.com/openai/codex",
        },
        "models": [
            {
                "name": "DeepSeek-V4.1-Flash-1017",
                "org": "DeepSeek",
                "provider": "Penguin Go",
                "model_id": "deepseek-flash",
                "reasoning_effort": "max",
            }
        ],
        "completed_attempts": k_done,
        "planned_attempts": 4,
        "metrics": {
            "overall_pass_rate_mean": round((codex_stats["pass_rate_pct"]["mean"] or 0.0) / 100.0, 6),
            "overall_pass_rate_pct_stats": codex_stats["pass_rate_pct"],
            "overall_passes_stats": codex_stats["passes_total"],
            "tb21_passes_stats": codex_stats["passes_tb21"],
            "tb21_rate_pct_stats": codex_stats["tb21_rate_pct"],
            "tb40_passes_stats": codex_stats["passes_tb40"],
            "tb40_rate_pct_stats": codex_stats["tb40_rate_pct"],
            "cost_usd_stats": codex_stats["cost_usd"],
            "pass_at_k_empirical": f"{codex_any_pass}/62",
            "all_k_pass": f"{codex_all_pass}/62",
            "rounds": codex_completed_rounds,
        },
    }
    (EXPORT_DIR / "submission.yaml").write_text(
        yaml.safe_dump(submission_yaml, sort_keys=False, allow_unicode=True)
    )

    meta_info_yaml = {
        "experiment_id": "codex-0-175-0-deepseek-flash-1017",
        "leaderboard_id": "frontier-harness-eval",
        "benchmark": "frontier-harness-eval@1.1.0",
        "agent": {
            "name": "Codex CLI",
            "version": "0.175.0",
            "org": "OpenAI",
        },
        "model": {
            "name": "DeepSeek-V4.1-Flash-1017",
            "provider": "penguin-go",
            "model_id": "deepseek-flash",
            "thinking": "max",
        },
        "completed_rounds": k_done,
        "planned_rounds": 4,
        "metrics": submission_yaml["metrics"],
    }
    (EXP_DIR / "meta_info.yaml").write_text(
        yaml.safe_dump(meta_info_yaml, sort_keys=False, allow_unicode=True)
    )

    leaderboard_yaml = {
        "leaderboard_id": "frontier-harness-eval",
        "title": "FrontierHarness Eval v1.1 (62 Tasks: 45 TB2.1 + 17 TB4.0)",
        "dataset_version": "1.1.0",
        "entries": [
            {
                "experiment_id": "penguinharness-0-2-18-deepseek-flash-1017",
                "agent": "PenguinHarness 0.2.18",
                "model": "DeepSeek-V4.1-Flash-1017 (max)",
                "rounds": penguin["completed_rounds"],
                "mean_pass_rate_pct": penguin["stats"]["pass_rate_pct"]["mean"],
                "sample_std_pct": penguin["stats"]["pass_rate_pct"]["sample_std"],
                "standard_error_pct": penguin["stats"]["pass_rate_pct"]["standard_error"],
                "mean_passes": penguin["stats"]["passes_total"]["mean"],
                "tb21_mean_passes": penguin["stats"]["passes_tb21"]["mean"],
                "tb40_mean_passes": penguin["stats"]["passes_tb40"]["mean"],
                "mean_cost_usd": penguin["stats"]["cost_usd"]["mean"],
            },
            {
                "experiment_id": "codex-0-175-0-deepseek-flash-1017",
                "agent": "Codex CLI 0.175.0",
                "model": "DeepSeek-V4.1-Flash-1017 (max)",
                "rounds": k_done,
                "mean_pass_rate_pct": codex_stats["pass_rate_pct"]["mean"],
                "sample_std_pct": codex_stats["pass_rate_pct"]["sample_std"],
                "standard_error_pct": codex_stats["pass_rate_pct"]["standard_error"],
                "mean_passes": codex_stats["passes_total"]["mean"],
                "tb21_mean_passes": codex_stats["passes_tb21"]["mean"],
                "tb40_mean_passes": codex_stats["passes_tb40"]["mean"],
                "mean_cost_usd": codex_stats["cost_usd"]["mean"],
            },
        ],
    }
    (LEADERBOARD_DIR / "leaderboard.yaml").write_text(
        yaml.safe_dump(leaderboard_yaml, sort_keys=False, allow_unicode=True)
    )

    summary_payload = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "codex": {
            "submission_id": "codex-0-175-0-deepseek-flash-1017",
            "harness": "Codex CLI 0.175.0 (ripgrep 16.0.0)",
            "model": "DeepSeek-V4.1-Flash-1017 (penguin-go/deepseek-flash, max)",
            "completed_rounds": k_done,
            "planned_rounds": 4,
            "rounds": codex_completed_rounds,
            "in_progress_rounds": codex_in_progress,
            "stats": codex_stats,
            "task_consistency_distribution": dict(sorted(codex_k_dist.items())),
            "pass_at_k_tasks": codex_any_pass,
            "all_rounds_pass_tasks": codex_all_pass,
        },
        "penguin_baseline": {
            "submission_id": penguin["submission_id"],
            "harness": "PenguinHarness 0.2.18",
            "model": penguin["model"],
            "completed_rounds": penguin["completed_rounds"],
            "rounds": penguin["rounds"],
            "stats": penguin["stats"],
            "task_consistency_distribution": dict(sorted(penguin_k_dist.items())),
            "pass_at_k_tasks": penguin_any_pass,
            "all_rounds_pass_tasks": penguin_all_pass,
        },
        "per_task_comparison": task_comparison_rows,
    }
    REPORT_JSON.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n")
    MULTI_ROUND_JSON.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n")

    # Build Markdown Report
    c_pr = codex_stats["pass_rate_pct"]
    c_pt = codex_stats["passes_total"]
    c_tb21 = codex_stats["passes_tb21"]
    c_tb21_r = codex_stats["tb21_rate_pct"]
    c_tb40 = codex_stats["passes_tb40"]
    c_tb40_r = codex_stats["tb40_rate_pct"]
    c_cost = codex_stats["cost_usd"]

    p_pr = penguin["stats"]["pass_rate_pct"]
    p_pt = penguin["stats"]["passes_total"]
    p_tb21 = penguin["stats"]["passes_tb21"]
    p_tb21_r = penguin["stats"]["tb21_rate_pct"]
    p_tb40 = penguin["stats"]["passes_tb40"]
    p_tb40_r = penguin["stats"]["tb40_rate_pct"]
    p_cost = penguin["stats"]["cost_usd"]

    md = [
        "# FrontierHarness Eval v1.1 4 次独立重复实验统计与对比评测报告：Codex CLI 0.175.0 vs PenguinHarness 0.2.18",
        "",
        f"- **更新时间 (UTC)**：`{summary_payload['generated_at']}`",
        f"- **Codex CLI 已完成实验次数**：**{k_done} / 4 次**（每轮 62 题，总计 {k_done * 62} 次正式评测 Trial）",
        f"- **PenguinHarness 基线实验次数**：**4 / 4 次**（每轮 62 题，总计 248 次正式评测 Trial）",
        "",
        "## 1. 严格受控实验配置（固定对照变量）",
        "",
        "| 维度 | PenguinHarness 基线 (`penguinharness-0-2-18-deepseek-flash-1017`) | Codex CLI 对照组 (`codex-0-175-0-deepseek-flash-1017`) |",
        "| :--- | :--- | :--- |",
        "| **Agent Harness** | PenguinHarness `0.2.18` | OpenAI Codex CLI `0.175.0` (`ripgrep 16.0.0`) |",
        "| **模型 (Canonical)** | `DeepSeek-V4.1-Flash-1017` | `DeepSeek-V4.1-Flash-1017` |",
        "| **服务商与模型 ID** | `penguin-go/deepseek-flash` | `penguin-go/deepseek-flash` (`https://go.penguin.ooo/api/openai`) |",
        "| **思考强度 (Reasoning)** | `thinking = max` | `model_reasoning_effort = max` |",
        "| **数据集版本** | `frontier-harness-eval@v1.1.0` (62 题: 45 TB2.1 + 17 TB4.0) | `frontier-harness-eval@v1.1.0` (62 题: 45 TB2.1 + 17 TB4.0) |",
        "| **判分与重试准则** | Harbor RFC 标准（启动即判分，超时记 0 分不重跑） | Harbor RFC 标准（启动即判分，超时记 0 分不重跑） |",
        "| **并发度 (Concurrency)** | 16 | 16 |",
        "| **费率口径** | `$0.15 / $0.003 / $0.60 per MTok` | `$0.15 / $0.003 / $0.60 per MTok` |",
        "",
        "## 2. 多轮聚合统计对比（均值、样本方差、标准差、标准误、95% CI）",
        "",
        "| 统计指标 | PenguinHarness 0.2.18 (4 次) | Codex CLI 0.175.0 (" + f"{k_done} 次已完成" + ") | 差值 (Codex - Penguin) |",
        "| :--- | :---: | :---: | :---: |",
    ]

    if k_done > 0:
        diff_rate = round((c_pr["mean"] or 0.0) - (p_pr["mean"] or 0.0), 2)
        diff_passes = round((c_pt["mean"] or 0.0) - (p_pt["mean"] or 0.0), 2)
        diff_tb21 = round((c_tb21_r["mean"] or 0.0) - (p_tb21_r["mean"] or 0.0), 2)
        diff_tb40 = round((c_tb40_r["mean"] or 0.0) - (p_tb40_r["mean"] or 0.0), 2)
        diff_cost = round((c_cost["mean"] or 0.0) - (p_cost["mean"] or 0.0), 4)

        md.extend([
            f"| **总通过题数均值 (Mean Passes)** | **{p_pt['mean']:.2f} / 62** (总 {int(p_pt['sum'])}/248) | **{c_pt['mean']:.2f} / 62** (总 {int(c_pt['sum'])}/{k_done*62}) | `{diff_passes:+.2f}` 题 |",
            f"| **总通过率均值 (Mean Pass Rate)** | **{p_pr['mean']:.2f}%** | **{c_pr['mean']:.2f}%** | `{diff_rate:+.2f}%` |",
            f"| **总通过题数样本方差 ($s^2$) / 标准差 ($s$)** | $s^2 = {p_pt['sample_variance']:.4f}$, $s = {p_pt['sample_std']:.4f}$ 题 | $s^2 = {c_pt['sample_variance']:.4f}$, $s = {c_pt['sample_std']:.4f}$ 题 | - |",
            f"| **总通过率样本方差 ($s_p^2$) / 标准差 ($s_p$)** | $s_p^2 = {p_pr['sample_variance']:.4f}$, $s_p = {p_pr['sample_std']:.2f}\\%$ | $s_p^2 = {c_pr['sample_variance']:.4f}$, $s_p = {c_pr['sample_std']:.2f}\\%$ | - |",
            f"| **总通过率标准误 (SE = $s_p / \\sqrt{{K}}$)** | $\\pm {p_pr['standard_error']:.2f}\\%$ | $\\pm {c_pr['standard_error']:.2f}\\%$ | - |",
            f"| **总通过率 95% CI (正态 $\\pm 1.96\\,\\text{{SE}}$)** | `{p_pr['mean']:.2f}% ± {p_pr['ci95_normal_half_width']:.2f}%` | `{c_pr['mean']:.2f}% ± {c_pr['ci95_normal_half_width']:.2f}%` | - |",
            f"| **总通过率极值区间 [Min, Max]** | `[{p_pr['min']:.2f}%, {p_pr['max']:.2f}%]` ({int(p_pt['min'])}~{int(p_pt['max'])} 题) | `[{c_pr['min']:.2f}%, {c_pr['max']:.2f}%]` ({int(c_pt['min'])}~{int(c_pt['max'])} 题) | - |",
            f"| **TB2.1 子集均值 ± 标准差 (45 题)** | {p_tb21['mean']:.2f}/45 (**{p_tb21_r['mean']:.2f}%** ± {p_tb21_r['sample_std']:.2f}%) | **{c_tb21['mean']:.2f}/45 ({c_tb21_r['mean']:.2f}% ± {c_tb21_r['sample_std']:.2f}%)** | `{diff_tb21:+.2f}%` |",
            f"| **TB4.0 子集均值 ± 标准差 (17 题)** | **{p_tb40['mean']:.2f}/17 ({p_tb40_r['mean']:.2f}% ± {p_tb40_r['sample_std']:.2f}%)** | {c_tb40['mean']:.2f}/17 (**{c_tb40_r['mean']:.2f}%** ± {c_tb40_r['sample_std']:.2f}%) | `{diff_tb40:+.2f}%` |",
            f"| **Pass@K (至少 1 次通过题数)** | {penguin_any_pass} / 62 ({penguin_any_pass/62*100:.2f}%) | {codex_any_pass} / 62 ({codex_any_pass/62*100:.2f}%) | `{codex_any_pass - penguin_any_pass:+d}` 题 |",
            f"| **All-K Pass (全部 4 次稳定通过题数)** | {penguin_all_pass} / 62 ({penguin_all_pass/62*100:.2f}%) | {codex_all_pass} / 62 ({codex_all_pass/62*100:.2f}%) | `{codex_all_pass - penguin_all_pass:+d}` 题 |",
            f"| **单次实验平均成本 (Mean ± SD USD)** | ${p_cost['mean']:.4f} ± ${p_cost['sample_std']:.4f} | **${c_cost['mean']:.4f} ± ${c_cost['sample_std']:.4f}** | `${diff_cost:+.4f}` / 轮 |",
        ])

    md.extend([
        "",
        "## 3. 4 次独立实验明细表（Run 1 ~ Run 4）",
        "",
        "| Harness | 实验批次 (Run) | 状态 | 有效判分题数 | 总通过 (62) | 总通过率 | TB2.1 通过 (45) | TB4.0 通过 (17) | 单次成本 (USD) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in penguin["rounds"]:
        md.append(
            f"| **PenguinHarness 0.2.18** | Run {r['round']} | Completed | {r['valid_tasks']}/62 | "
            f"**{r['passes_total']}/62** | {r['pass_rate_pct']:.2f}% | {r['passes_tb21']}/45 ({r['tb21_rate_pct']:.2f}%) | "
            f"{r['passes_tb40']}/17 ({r['tb40_rate_pct']:.2f}%) | ${r['cost_usd']:.4f} |"
        )
    for r in codex_completed_rounds + codex_in_progress:
        st = "Completed" if r["complete"] else f"In Progress ({r['finished_tasks']}/62)"
        md.append(
            f"| **Codex CLI 0.175.0** | Run {r['round']} (`{r['batch_name']}`) | {st} | {r['valid_tasks']}/62 | "
            f"**{r['passes_total']}/{r['finished_tasks']}** | {r['pass_rate_pct']:.2f}% | "
            f"{r['passes_tb21']}/{r['tb21_finished']} ({r['tb21_rate_pct']:.2f}%) | "
            f"{r['passes_tb40']}/{r['tb40_finished']} ({r['tb40_rate_pct']:.2f}%) | ${r['cost_usd']:.4f} |"
        )

    md.extend([
        "",
        "## 4. 逐题通过率与稳定性对比（62 题全量 $k/K$ 对照表）",
        "",
        "| 题目 (Task) | 子集 | Codex 通过次数 | Codex 逐次结果 | Codex 通过率 | Penguin 通过次数 | Penguin 逐次结果 | Penguin 通过率 | 差值 (Codex - Penguin) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for row in task_comparison_rows:
        c_vec = "".join(str(row["codex_rewards_by_round"].get(f"r{i}", "-")) for i in (1, 2, 3, 4))
        p_vec = "".join(str(row["penguin_rewards_by_round"].get(f"r{i}", "-")) for i in (1, 2, 3, 4))
        md.append(
            f"| `{row['task']}` | {row['subset']} | {row['codex_passes']}/{row['codex_rounds']} | `{c_vec}` | "
            f"{row['codex_pass_rate']*100:.1f}% | {row['penguin_passes']}/{row['penguin_rounds']} | `{p_vec}` | "
            f"{row['penguin_pass_rate']*100:.1f}% | `{row['rate_diff_codex_minus_penguin']*100:+.1f}%` |"
        )

    REPORT_MD.write_text("\n".join(md) + "\n")
    print(
        f"[export_benchmark] Completed export: codex_completed_rounds={k_done}/4, "
        f"report={REPORT_MD}, summary={MULTI_ROUND_JSON}",
        flush=True,
    )


if __name__ == "__main__":
    main()
