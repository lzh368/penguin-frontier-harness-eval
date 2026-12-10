"""Prepare or rerun a single archived Codex CLI 0.175.0 FrontierHarness trial with Harbor 0.26.0."""

import argparse
import asyncio
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from harbor.models.trial.config import TrialConfig
from harbor.trial.hooks import TrialEvent
from harbor.trial.trial import Trial


INSTALL_SHA256 = "e1e7d78bf4f4ec11a226f0ae94c8483374c0c2918e174d57cbe817da12a3c446"
VERIFIER_SHA256 = "aa1e29e6429d8b0a71e54b5ecc0c39efb089f56ef1ff24f689495fcf11404030"
SAM_SHA256 = "0ead84cd842945579f9e936e91ed9af39f04bb5a1da755e94f2ff1e7c8eb5de4"
ADAPTERS = {"adapters.offline_codex_agent:OfflineCodexAgent", "offline_codex_agent:OfflineCodexAgent"}
VERIFIERS = {"adapters.recovery_verifier:RecoveryVerifier", "recovery_verifier:RecoveryVerifier"}
HF_PACKAGES = "pytest==8.4.1 psutil==7.0.0 requests==2.32.4 pytest-json-ctrf==0.3.5"


def verified_file(path, expected_sha256, label):
    if path is None:
        raise ValueError(f"{label} is required (SHA-256 {expected_sha256})")
    path = path.resolve(strict=True)
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"{label} checksum mismatch: expected {expected_sha256}, got {digest}")
    return path


def trial_config(args):
    recorded = TrialConfig.model_validate_json(args.trial_config.read_text())
    task_name = recorded.task.path.name
    task_path = args.dataset.resolve() / task_name
    if not (task_path / "task.toml").is_file():
        raise ValueError(f"Prepared dataset is missing {task_path / 'task.toml'}")
    agent_ref = recorded.agent.import_path or recorded.agent.name
    if agent_ref not in ADAPTERS or recorded.agent.model_name != "openai/deepseek-flash":
        raise ValueError("Expected an archived Codex CLI 0.175.0 trial configuration")
    if recorded.agent.kwargs.get("bundle_sha256") != INSTALL_SHA256:
        raise ValueError("Archived Codex bundle checksum differs from this experiment")

    recorded.agent.import_path = "offline_codex_agent:OfflineCodexAgent"
    recorded.agent.kwargs["bundle_path"] = str(
        verified_file(args.install_bundle, INSTALL_SHA256, "Codex CLI 0.175.0 install bundle")
    )
    recorded.task.path = task_path
    recorded.trials_dir = args.output.resolve()
    recorded.trial_name = f"{task_name}__{uuid4().hex[:7]}"
    recorded.job_id = None
    recorded.environment.delete = True
    recorded.environment.kwargs.pop("keep_containers", None)
    recorded.environment.extra_docker_compose = (
        [(args.adapter / "bun-entrypoint.json").resolve(strict=True)]
        if recorded.environment.extra_docker_compose or task_name == "bun-sourcemap-leak"
        else []
    )

    if recorded.verifier.import_path:
        if recorded.verifier.import_path not in VERIFIERS:
            raise ValueError("Unexpected verifier in the archived configuration")
        checksum = SAM_SHA256 if task_name == "sam-cell-seg" else VERIFIER_SHA256
        if recorded.verifier.kwargs.get("recovery_bundle_sha256") != checksum:
            raise ValueError("Archived verifier bundle checksum differs from this experiment")
        recorded.verifier.import_path = "recovery_verifier:RecoveryVerifier"
        recorded.verifier.kwargs["recovery_bundle"] = str(
            verified_file(args.verifier_bundle, checksum, "Verifier bundle")
        )
    return recorded


def verify_hf_wheels(directory):
    if directory is None:
        raise ValueError("--hf-wheels is required for hf-model-inference")
    directory = directory.resolve(strict=True)
    expected = {}
    for row in Path(__file__).with_name("hf-wheels.sha256").read_text().splitlines():
        checksum, name = row.split()
        expected[name] = checksum
    if {file.name for file in directory.iterdir()} != expected.keys():
        raise ValueError("The HF wheel directory must contain exactly the locked wheels")
    for name, checksum in expected.items():
        verified_file(directory / name, checksum, name)
    return directory


async def require_success(environment, command, timeout_sec):
    result = await environment.exec(command, user="root", timeout_sec=timeout_sec)
    if result.return_code != 0:
        raise RuntimeError(f"Verifier dependency setup failed:\n{result.stdout}\n{result.stderr}")


async def prepare_verifier(trial, wheels):
    config = trial.config
    task_name = trial.task.short_name
    environment = trial.agent_environment
    kwargs = config.verifier.kwargs

    if task_name == "pytorch-model-cli" and kwargs.get("recovery_bundle"):
        await require_success(
            environment,
            "apt-get -o Acquire::Retries=3 update && "
            "DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=3 install -y "
            "--no-install-recommends curl ffmpeg libsm6 libxext6 libgl1 && "
            "ldconfig -p | grep -F libGL.so.1",
            420,
        )
    if kwargs.get("recovery_bundle"):
        await environment.upload_file(Path(kwargs["recovery_bundle"]), "/tmp/verified-eval-deps.tar.gz")
        await require_success(
            environment,
            "set -eu; mkdir -p /opt/verifier-recovery; "
            "tar -xzf /tmp/verified-eval-deps.tar.gz -C /opt/verifier-recovery; "
            "rm /tmp/verified-eval-deps.tar.gz; "
            "bash /opt/verifier-recovery/bootstrap.sh; touch /opt/verifier-recovery/.ready",
            900,
        )
        if task_name == "fix-ocaml-gc":
            repo = "/opt/verifier-recovery/repos/ocaml.git"
            await require_success(
                environment,
                f"test -d {repo} && git config --system --add safe.directory {repo} && "
                f"git -C {repo} rev-parse --is-bare-repository",
                30,
            )
        proof = trial.paths.trial_dir / "recovery" / "recovery-setup.json"
        proof.parent.mkdir(exist_ok=True)
        proof.write_text(json.dumps({
            "task_name": task_name,
            "bundle_sha256": kwargs["recovery_bundle_sha256"],
            "prepared_after_agent": True,
            "utc": datetime.now(timezone.utc).isoformat(),
            "test_script_modified": False,
        }, indent=2) + "\n")
    if wheels is not None:
        await environment.upload_dir(wheels, "/tmp/v4-verifier-wheels")
        await require_success(
            environment,
            f"python -m pip install --no-index --find-links /tmp/v4-verifier-wheels {HF_PACKAGES}",
            120,
        )


async def rerun(config, wheels):
    trial = await Trial.create(config)

    async def before_verifier(_event):
        await prepare_verifier(trial, wheels)

    if config.verifier.import_path or wheels is not None:
        trial.add_hook(TrialEvent.VERIFICATION_START, before_verifier)
    result = await trial.run()
    print(trial.paths.trial_dir / "result.json")
    return result.exception_info is None and result.verifier_result is not None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial-config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--install-bundle", type=Path, required=True)
    parser.add_argument("--verifier-bundle", type=Path)
    parser.add_argument("--hf-wheels", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="Start the new trial after validation")
    args = parser.parse_args()
    config = trial_config(args)
    adapter = args.adapter.resolve(strict=True)
    if not (adapter / "offline_codex_agent.py").is_file():
        parser.error("--adapter must point to the pinned archived Codex adapter directory")
    wheels = verify_hf_wheels(args.hf_wheels) if config.task.path.name == "hf-model-inference" else None
    if not args.execute:
        print(config.model_dump_json(indent=2, exclude_none=True))
        return
    sys.path.insert(0, str(adapter))
    if not asyncio.run(rerun(config, wheels)):
        raise SystemExit("Trial did not complete scoring. See the trial result for details.")


if __name__ == "__main__":
    main()
