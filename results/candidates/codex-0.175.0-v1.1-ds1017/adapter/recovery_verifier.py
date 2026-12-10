from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from harbor.verifier.verifier import Verifier

DOCKER_BIN = Path("/srv/data/home/liuzh/12.8/tools/docker")


class RecoverySetupError(RuntimeError):
    pass


async def docker_exec(args: list[str], timeout: int = 300) -> SimpleNamespace:
    process = await asyncio.create_subprocess_exec(
        str(DOCKER_BIN),
        *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(process.communicate(), timeout)
    return SimpleNamespace(
        return_code=process.returncode,
        stdout=stdout.decode(errors="replace"),
        stderr=stderr.decode(errors="replace"),
    )


class ContainerOps:
    def __init__(self, container: str):
        self.container = container

    async def exec(self, command: str, user: str = "root", timeout_sec: int = 300) -> SimpleNamespace:
        return await docker_exec(
            ["exec", "--user", str(user), self.container, "/bin/bash", "-lc", command],
            timeout=timeout_sec,
        )


class RecoveryVerifier(Verifier):
    def __init__(self, *args, recovery_bundle: str, recovery_bundle_sha256: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.recovery_bundle = recovery_bundle
        self.recovery_bundle_sha256 = recovery_bundle_sha256

    async def verify(self):
        name = self.task.short_name
        proof_path = self.trial_paths.verifier_dir.parent / "recovery/recovery-setup.json"
        if not proof_path.exists():
            raise RecoverySetupError("After-agent preparation proof is absent; refusing unprepared verification")
        proof = json.loads(proof_path.read_text())
        if proof.get("bundle_sha256") != self.recovery_bundle_sha256 or proof.get("task_name") != name:
            raise RecoverySetupError("After-agent preparation proof does not match this trial")
        marker = await self.environment.exec("test -f /opt/verifier-recovery/.ready", user="root")
        if marker.return_code != 0:
            raise RecoverySetupError("Verifier dependency preparation marker is absent")
        self.trial_paths.verifier_dir.mkdir(parents=True, exist_ok=True)
        (self.trial_paths.verifier_dir / "recovery-setup.json").write_text(proof_path.read_text())
        path = await self.environment.exec("printf \"%s\" \"$PATH\"", user="root")
        if path.return_code != 0:
            raise RecoverySetupError("Could not resolve verifier PATH")
        self.override_env = {
            **(self.override_env or {}),
            "PATH": "/opt/verifier-recovery/shims:/root/.local/bin:" + path.stdout.strip(),
            "UV_CACHE_DIR": "/opt/verifier-recovery/cache",
            "UV_PYTHON_INSTALL_DIR": "/opt/verifier-recovery/python",
            "UV_PYTHON_PREFERENCE": "only-managed",
            "UV_OFFLINE": "1",
        }
        result = await super().verify()
        ctrf = self.trial_paths.verifier_dir / "ctrf.json"
        diagnostics = {
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "ctrf_present": ctrf.exists(),
            "raw_rewards": result.rewards,
            "recovery_setup_error": False,
        }
        if ctrf.exists():
            try:
                diagnostics["pytest_summary"] = json.loads(ctrf.read_text()).get("results", {}).get("summary")
            except (OSError, ValueError):
                diagnostics["ctrf_parse_error"] = True
        else:
            diagnostics["requires_review"] = (
                "No CTRF; do not assume this zero is model failure or infrastructure failure without reviewing the log"
            )
        (self.trial_paths.verifier_dir / "recovery-diagnostics.json").write_text(
            json.dumps(diagnostics, indent=2) + "\n"
        )
        return result
