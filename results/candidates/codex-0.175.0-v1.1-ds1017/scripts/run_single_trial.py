#!/home/liuzh/penguin-frontier-eval/.venv/bin/python
"""Execute a single FrontierHarness Eval v1.1 trial with OfflineCodexAgent on /srv/data/home/liuzh/12.8."""
from __future__ import annotations

import argparse
import asyncio
import datetime
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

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

from harbor.environments.docker.docker import _sanitize_docker_compose_project_name
from harbor.job import Job
from harbor.models.job.config import JobConfig
from adapters.recovery_verifier import ContainerOps, docker_exec

HF_PACKAGES = [
    "pytest==8.4.1",
    "psutil==7.0.0",
    "requests==2.32.4",
    "pytest-json-ctrf==0.3.5",
]


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cleanup_trial_docker(jobs_dir: Path, trial_id: str) -> None:
    docker_bin = str(ROOT / "tools/docker")
    trial_dir = jobs_dir / trial_id
    if not trial_dir.exists():
        return
    override_dir = ROOT / "tmp/network-overrides"
    for sub in trial_dir.glob("*__*"):
        if not sub.is_dir():
            continue
        for suffix in ("__env", "__verifier__trial"):
            proj = _sanitize_docker_compose_project_name(sub.name + suffix)
            flt = f"label=com.docker.compose.project={proj}"
            try:
                running = subprocess.run(
                    [docker_bin, "ps", "-q", "--filter", flt],
                    capture_output=True,
                    text=True,
                    timeout=30,
                ).stdout.split()
                for cid in running:
                    subprocess.run([docker_bin, "stop", "--time", "3", cid], capture_output=True, timeout=30)
                all_cids = subprocess.run(
                    [docker_bin, "ps", "-aq", "--filter", flt],
                    capture_output=True,
                    text=True,
                    timeout=30,
                ).stdout.split()
                if all_cids:
                    subprocess.run([docker_bin, "container", "rm", "-f", *all_cids], capture_output=True, timeout=30)
                net_ids = subprocess.run(
                    [docker_bin, "network", "ls", "-q", "--filter", flt],
                    capture_output=True,
                    text=True,
                    timeout=30,
                ).stdout.split()
                if net_ids:
                    subprocess.run([docker_bin, "network", "rm", *net_ids], capture_output=True, timeout=30)
                ov_file = override_dir / f"{proj}.json"
                if ov_file.exists():
                    ov_file.unlink(missing_ok=True)
            except Exception as exc:
                print(f"[cleanup] warning on {proj}: {exc}", flush=True)


async def run_trial(task_name: str, trial_id: str, jobs_dir: Path, keep_containers: bool = False) -> None:
    frozen = read_json(ROOT / "cache/frozen.json")
    assert task_name in frozen["tasks"], f"Unknown task: {task_name}"
    assert (ROOT / "cache/images" / f"{task_name}.json").exists(), f"Missing image pin for {task_name}"

    cfg = read_json(ROOT / "configs/base-job.json")
    cfg.update(
        job_name=trial_id,
        jobs_dir=str(jobs_dir),
        n_attempts=1,
        n_concurrent_trials=1,
        artifacts=[],
    )
    cfg["datasets"][0]["task_names"] = [task_name]
    cfg["retry"]["max_retries"] = 0
    cfg["environment"]["delete"] = False
    cfg["environment"]["kwargs"]["keep_containers"] = True

    bundle_name = "sam-verifier-deps.tar.gz" if task_name == "sam-cell-seg" else "verifier-deps.tar.gz"
    bundle = (ROOT / "cache" / bundle_name).resolve(strict=True)
    checksum = frozen["sam_cache_sha256"] if task_name == "sam-cell-seg" else frozen["verifier_sha256"]
    cached = frozen["tasks"][task_name]["subset"] == "tb21" and frozen["tasks"][task_name]["cache"]

    if cached:
        cfg["verifier"]["import_path"] = "adapters.recovery_verifier:RecoveryVerifier"
        cfg["verifier"]["kwargs"] = {
            "recovery_bundle": str(bundle),
            "recovery_bundle_sha256": checksum,
        }
    else:
        cfg["verifier"].pop("import_path", None)
        cfg["verifier"].pop("kwargs", None)

    c = JobConfig.model_validate(cfg)
    assert c.retry.max_retries == 0 and c.n_attempts == 1 and c.n_concurrent_trials == 1
    assert not (jobs_dir / trial_id).exists(), f"Trial directory already exists: {jobs_dir / trial_id}"

    j = await Job.create(c)
    assert len(j) == 1

    if cached:
        async def cached_hook(ev):
            task = ev.task_name.rsplit("/", 1)[-1]
            assert task == task_name
            proj = _sanitize_docker_compose_project_name(ev.trial_name + "__env")
            ids = (
                await docker_exec(
                    [
                        "ps",
                        "--filter",
                        f"label=com.docker.compose.project={proj}",
                        "--filter",
                        "label=com.docker.compose.service=main",
                        "--format",
                        "{{.ID}}",
                    ]
                )
            ).stdout.split()
            assert len(ids) == 1, f"Expected 1 main container for {proj}, found {ids}"
            env = ContainerOps(ids[0])
            d = Path(ev.config.trials_dir) / ev.trial_name / "recovery"
            d.mkdir(parents=True, exist_ok=True)
            write_json(d / "judge-container.json", {"id": ids[0], "project": proj})

            if task_name in ("pytorch-model-cli", "sam-cell-seg"):
                deb_dir = ROOT / ("cache/apt-debs-pytorch" if task_name == "pytorch-model-cli" else "cache/apt-debs-sam")
                copied_debs = await docker_exec(["cp", str(deb_dir), ids[0] + ":/tmp/apt-debs"], timeout=120)
                assert copied_debs.return_code == 0, copied_debs.stderr[-1000:]
                apt_cmd = (
                    "DEBIAN_FRONTEND=noninteractive dpkg -i /tmp/apt-debs/*.deb && "
                    "ldconfig && ldconfig -p | grep -F libGL.so.1 && "
                    "find /tmp/apt-debs -delete && "
                    "sed -i 's|deb.debian.org|mirrors.tuna.tsinghua.edu.cn|g' /etc/apt/sources.list /etc/apt/sources.list.d/* 2>/dev/null || true"
                )
                apt_res = await env.exec(apt_cmd, timeout_sec=180)
                (d / "pytorch-apt.log").write_text(apt_res.stdout + "\n" + apt_res.stderr)
                assert apt_res.return_code == 0, f"{task_name} offline libGL pre-install failed"

            copied = await docker_exec(["cp", str(bundle), ids[0] + ":/tmp/verified-eval-deps.tar.gz"], timeout=900)
            assert copied.return_code == 0, copied.stderr[-1500:]
            bootstrap_cmd = (
                "set -eu; mkdir -p /opt/verifier-recovery; "
                "tar -xzf /tmp/verified-eval-deps.tar.gz -C /opt/verifier-recovery; "
                "find /tmp/verified-eval-deps.tar.gz -delete; "
                "bash /opt/verifier-recovery/bootstrap.sh; "
                "touch /opt/verifier-recovery/.ready"
            )
            result = await env.exec(bootstrap_cmd, timeout_sec=900)
            (d / "cache-bootstrap.log").write_text(result.stdout + "\n" + result.stderr)
            assert result.return_code == 0, "verifier cache setup failed; see cache-bootstrap.log"

            if task_name == "fix-ocaml-gc":
                repo = "/opt/verifier-recovery/repos/ocaml.git"
                trusted = await env.exec(
                    f"test -d {repo} && git config --system --add safe.directory {repo} && "
                    f"git -C {repo} rev-parse --is-bare-repository",
                    timeout_sec=30,
                )
                (d / "ocaml-cache-ownership.log").write_text(trusted.stdout + "\n" + trusted.stderr)
                assert trusted.return_code == 0, "OCaml verifier cache checkout is not readable"

            write_json(
                d / "recovery-setup.json",
                {
                    "task_name": task_name,
                    "bundle_sha256": checksum,
                    "prepared_after_agent": True,
                    "utc": utc_now(),
                    "test_script_modified": False,
                },
            )

        j.on_verification_started(cached_hook)

    if task_name in ("hf-model-inference", "fix-code-vulnerability"):
        async def install_hf_verifier_deps(ev):
            proj = _sanitize_docker_compose_project_name(ev.trial_name + "__env")
            ids = (
                await docker_exec(
                    [
                        "ps",
                        "--filter",
                        f"label=com.docker.compose.project={proj}",
                        "--filter",
                        "label=com.docker.compose.service=main",
                        "--format",
                        "{{.ID}}",
                    ]
                )
            ).stdout.split()
            assert len(ids) == 1, f"Expected 1 main container for {proj}, found {ids}"
            container = ids[0]
            wheels_src = (ROOT / "cache/hf-wheels").resolve(strict=True)
            send = await docker_exec(["cp", str(wheels_src), container + ":/tmp/v4-verifier-wheels"], timeout=120)
            assert send.return_code == 0, send.stderr[-320:]
            pkgs = HF_PACKAGES if task_name == "hf-model-inference" else ["pytest==8.4.1", "pytest-json-ctrf==0.3.5"]
            command = (
                "printf '[global]\\nfind-links = /tmp/v4-verifier-wheels\\nno-index = true\\n' > /etc/pip.conf && "
                "python -m pip install --no-index --find-links /tmp/v4-verifier-wheels "
                + " ".join(pkgs)
                + " && python -m pytest --version"
            )
            installed = await ContainerOps(container).exec(command, timeout_sec=120)
            d = Path(ev.config.trials_dir) / ev.trial_name
            (d / "hf-dependency-install.log").write_text(installed.stdout + "\n" + installed.stderr)
            assert installed.return_code == 0, "Offline pytest setup failed before verification"

        j.on_verification_started(install_hf_verifier_deps)

    try:
        z = await j.run()
        write_json(jobs_dir / trial_id / "harbor-job-summary.json", z.model_dump(mode="json"))
    finally:
        if not keep_containers:
            cleanup_trial_docker(jobs_dir, trial_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--trial", required=True)
    parser.add_argument("--jobs-dir", type=Path, default=ROOT / "jobs")
    parser.add_argument("--keep-containers", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_trial(args.task, args.trial, args.jobs_dir.resolve(), args.keep_containers))


if __name__ == "__main__":
    main()
