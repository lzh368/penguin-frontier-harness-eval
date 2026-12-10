from __future__ import annotations

import json
import os
import shlex
import shutil
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

UPSTREAM_AGENTS = Path("/home/liuzh/penguin-frontier-eval/upstream/penguin-harness-benchmark/agents")
if str(UPSTREAM_AGENTS) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_AGENTS))

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.agents.installed.codex import Codex, CodexOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.agent.name import AgentName
from harbor.models.trial.paths import EnvironmentPaths
from penguin_agent.host_config import read_model_entry


class OfflineCodexOptions(CodexOptions):
    base_url: str = "https://go.penguin.ooo/api/openai"
    wire_api: str = "responses"
    supports_websockets: bool = False
    bundle_path: str | None = "/srv/data/home/liuzh/12.8/cache/codex-bundle.tar.gz"
    bundle_sha256: str | None = "e1e7d78bf4f4ec11a226f0ae94c8483374c0c2918e174d57cbe817da12a3c446"
    codex_version: str = "0.175.0"
    rg_version: str = "16.0.0"
    input_cost_per_mtok: float = 0.15
    cache_read_cost_per_mtok: float = 0.003
    output_cost_per_mtok: float = 0.60


class OfflineCodexAgent(Codex):
    """
    Codex CLI adapter for FrontierHarness Eval v1.1 on Penguin Go:
    1. Installs codex + codex-code-mode-host + rg + CA bundle from read-only mounted /opt/codex-bench
       (or fallback uploaded /tmp/codex-bundle.tar.gz) with zero network access during setup.
    2. Configures Penguin Go OpenAI Responses-compatible endpoint with supports_websockets = false.
    3. Places CODEX_HOME at /tmp/codex-home in container with /tmp/codex-home/sessions symlinked directly
       to /logs/agent/sessions so rollouts stream to host disk in real time (even on AgentTimeoutError)
       while auth.json never touches host /logs/agent.
    4. Never embeds API key in command strings (uses ${OPENAI_API_KEY} from env, which Harbor redacts).
    5. Implements Codex._compute_cost_from_pricing using exact signature and reference pricing ($0.15 / $0.003 / $0.60 per MTok).
    """

    SUPPORTS_ATIF: bool = True
    options_model = OfflineCodexOptions

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = "openai/deepseek-flash",
        reasoning_effort: str = "max",
        base_url: str = "https://go.penguin.ooo/api/openai",
        wire_api: str = "responses",
        supports_websockets: bool = False,
        bundle_path: str | None = "/srv/data/home/liuzh/12.8/cache/codex-bundle.tar.gz",
        bundle_sha256: str | None = "e1e7d78bf4f4ec11a226f0ae94c8483374c0c2918e174d57cbe817da12a3c446",
        codex_version: str = "0.175.0",
        rg_version: str = "16.0.0",
        input_cost_per_mtok: float = 0.15,
        cache_read_cost_per_mtok: float = 0.003,
        output_cost_per_mtok: float = 0.60,
        *args: Any,
        **kwargs: Any,
    ):
        kwargs.setdefault("version", codex_version)
        super().__init__(
            logs_dir=logs_dir,
            model_name=model_name,
            reasoning_effort=reasoning_effort,
            base_url=base_url,
            wire_api=wire_api,
            supports_websockets=supports_websockets,
            bundle_path=bundle_path,
            bundle_sha256=bundle_sha256,
            codex_version=codex_version,
            rg_version=rg_version,
            input_cost_per_mtok=input_cost_per_mtok,
            cache_read_cost_per_mtok=cache_read_cost_per_mtok,
            output_cost_per_mtok=output_cost_per_mtok,
            *args,
            **kwargs,
        )
        opts: OfflineCodexOptions | None = self.options if isinstance(self.options, OfflineCodexOptions) else None
        self._reasoning_effort = (opts.reasoning_effort if opts and opts.reasoning_effort else reasoning_effort) or "max"
        self._base_url = opts.base_url if opts else base_url
        self._wire_api = opts.wire_api if opts else wire_api
        self._supports_websockets = bool(opts.supports_websockets if opts is not None else supports_websockets)
        raw_bundle = opts.bundle_path if opts else bundle_path
        self._bundle_path = Path(raw_bundle).expanduser().resolve() if raw_bundle else None
        self._bundle_sha256 = opts.bundle_sha256 if opts else bundle_sha256
        self._codex_version = opts.codex_version if opts else codex_version
        self._rg_version = opts.rg_version if opts else rg_version
        self._input_cost_per_mtok = float(opts.input_cost_per_mtok if opts else input_cost_per_mtok)
        self._cache_read_cost_per_mtok = float(opts.cache_read_cost_per_mtok if opts else cache_read_cost_per_mtok)
        self._output_cost_per_mtok = float(opts.output_cost_per_mtok if opts else output_cost_per_mtok)

    @staticmethod
    def name() -> str:
        return AgentName.CODEX.value

    def version(self) -> str | None:
        return self._codex_version

    @staticmethod
    def _resolve_api_key(model_id: str = "deepseek-flash") -> str:
        env_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if env_key:
            return env_key
        entry = read_model_entry("penguin-go", model_id, require_key=True)
        return entry["api_key"]

    async def setup(self, environment: BaseEnvironment) -> None:
        await environment.exec(
            command="[ -d /installed-agent ] || mkdir -p /installed-agent",
            user="root",
        )

        check_mount = await environment.exec(command="test -x /opt/codex-bench/bin/codex", user="root")
        has_mount = check_mount.return_code == 0

        if not has_mount:
            if not self._bundle_path or not self._bundle_path.exists():
                raise FileNotFoundError(
                    f"Neither /opt/codex-bench/bin/codex exists in container nor bundle found at {self._bundle_path}"
                )
            await environment.upload_file(
                source_path=self._bundle_path,
                target_path="/tmp/codex-bundle.tar.gz",
            )

        install_script = """
set -euo pipefail
mkdir -p /usr/local/bin /logs/agent /etc/ssl/certs /var/lib/codex-home && chmod 1777 /var/lib/codex-home
if [ -x /opt/codex-bench/bin/codex ]; then
    ln -sf /opt/codex-bench/bin/codex /usr/local/bin/codex
    ln -sf /opt/codex-bench/bin/codex-code-mode-host /usr/local/bin/codex-code-mode-host
    if ! command -v rg >/dev/null 2>&1; then
        ln -sf /opt/codex-bench/bin/rg /usr/local/bin/rg
    fi
    if [ ! -s /etc/ssl/certs/ca-certificates.crt ] && [ -f /opt/codex-bench/ca-certificates.crt ]; then
        cp -f /opt/codex-bench/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
        chmod 0644 /etc/ssl/certs/ca-certificates.crt
    fi
    INSTALL_MODE="ro-mount"
else
    mkdir -p /tmp/codex-bench
    tar -xzf /tmp/codex-bundle.tar.gz -C /tmp/codex-bench
    cp -f /tmp/codex-bench/bin/codex /usr/local/bin/codex
    cp -f /tmp/codex-bench/bin/codex-code-mode-host /usr/local/bin/codex-code-mode-host
    chmod 0755 /usr/local/bin/codex /usr/local/bin/codex-code-mode-host
    if ! command -v rg >/dev/null 2>&1; then
        cp -f /tmp/codex-bench/bin/rg /usr/local/bin/rg
        chmod 0755 /usr/local/bin/rg
    fi
    if [ ! -s /etc/ssl/certs/ca-certificates.crt ] && [ -f /tmp/codex-bench/ca-certificates.crt ]; then
        cp -f /tmp/codex-bench/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
        chmod 0644 /etc/ssl/certs/ca-certificates.crt
    fi
    find /tmp/codex-bundle.tar.gz /tmp/codex-bench -delete 2>/dev/null || true
    INSTALL_MODE="uploaded-bundle"
fi

CODEX_VER="$(/usr/local/bin/codex --version | tr -d "\\r")"
RG_VER="$(rg --version | head -n 1 | tr -d "\\r")"
CA_OK="false"
if [ -s /etc/ssl/certs/ca-certificates.crt ]; then
    CA_OK="true"
fi
cat > /logs/agent/codex-install.json <<JSONEOF
{
  "install_mode": "${INSTALL_MODE}",
  "codex_version": "${CODEX_VER}",
  "rg_version": "${RG_VER}",
  "ca_certificates_present": ${CA_OK}
}
JSONEOF
"""
        res = await environment.exec(command=f"bash -c {shlex.quote(install_script)}", user="root")
        setup_dir = self.logs_dir / "setup"
        setup_dir.mkdir(parents=True, exist_ok=True)
        (setup_dir / "return-code.txt").write_text(str(res.return_code))
        if res.stdout:
            (setup_dir / "stdout.txt").write_text(res.stdout)
        if res.stderr:
            (setup_dir / "stderr.txt").write_text(res.stderr)
        if res.return_code != 0:
            raise RuntimeError(
                f"Codex offline setup failed (exit {res.return_code}): {res.stderr or res.stdout}"
            )

    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        escaped_instruction = shlex.quote(instruction)

        if not self.model_name:
            raise ValueError("Model name is required")

        model = self.model_name.split("/")[-1]
        api_key = self._resolve_api_key(model)

        base_url = os.environ.get("OPENAI_BASE_URL") or self._base_url
        reasoning_effort = self._reasoning_effort or "max"
        supports_ws_str = "true" if self._supports_websockets else "false"

        codex_home = "/var/lib/codex-home"
        agent_dir = EnvironmentPaths.agent_dir.as_posix()

        setup_and_run_script = f"""
set -uo pipefail
export CODEX_HOME="{codex_home}"
export PATH="/usr/local/bin:$PATH"
if [ -s /opt/codex-bench/ca-certificates.crt ]; then
    export CODEX_CA_CERTIFICATE="/opt/codex-bench/ca-certificates.crt"
elif [ -s /etc/ssl/certs/ca-certificates.crt ]; then
    export CODEX_CA_CERTIFICATE="/etc/ssl/certs/ca-certificates.crt"
fi
if [ -z "${{SSL_CERT_FILE:-}}" ] && [ -s /etc/ssl/certs/ca-certificates.crt ]; then
    export SSL_CERT_FILE="/etc/ssl/certs/ca-certificates.crt"
fi
mkdir -p "$CODEX_HOME" "{agent_dir}/sessions"
ln -sfn "{agent_dir}/sessions" "$CODEX_HOME/sessions"

cat > "$CODEX_HOME/auth.json" <<AUTHEOF
{{
  "OPENAI_API_KEY": "${{OPENAI_API_KEY}}"
}}
AUTHEOF

cat > "$CODEX_HOME/config.toml" <<CFGEOF
model = "{model}"
model_provider = "penguin_go"
model_reasoning_effort = "{reasoning_effort}"

[model_providers.penguin_go]
name = "Penguin Go"
base_url = "{base_url}"
env_key = "OPENAI_API_KEY"
wire_api = "{self._wire_api}"
supports_websockets = {supports_ws_str}
request_max_retries = 8
stream_max_retries = 10
stream_idle_timeout_ms = 300000
CFGEOF

/usr/local/bin/codex exec \\
    --dangerously-bypass-approvals-and-sandbox \\
    --skip-git-repo-check \\
    --model "{model}" \\
    --json \\
    --enable unified_exec \\
    -c model_reasoning_effort={reasoning_effort} \\
    -- {escaped_instruction} \\
    2>&1 </dev/null | tee "{agent_dir}/{self._OUTPUT_FILENAME}"
rc=${{PIPESTATUS[0]}}

rm -f "$CODEX_HOME/auth.json" "$CODEX_HOME/config.toml" 2>/dev/null || true

cat > "{agent_dir}/codex-outcome.json" <<OUTEOF
{{
  "exit_code": ${{rc}},
  "model": "{model}",
  "model_provider": "penguin_go",
  "reasoning_effort": "{reasoning_effort}",
  "base_url": "{base_url}",
  "wire_api": "{self._wire_api}",
  "supports_websockets": {supports_ws_str}
}}
OUTEOF

# If at least one token_count event was recorded in sessions, allow Harbor to proceed to Verifier
# rather than aborting the trial on a late-turn stream disconnect.
if [ "$rc" -ne 0 ]; then
    if grep -rq "\"token_count\"" "{agent_dir}/sessions" 2>/dev/null; then
        exit 0
    fi
fi
exit $rc
"""

        env_vars = {
            "OPENAI_API_KEY": api_key,
            "OPENAI_BASE_URL": base_url,
            "CODEX_HOME": codex_home,
        }

        await self.exec_as_agent(
            environment,
            command=setup_and_run_script,
            env=env_vars,
        )

    def _compute_cost_from_pricing(
        self,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        cached_tokens: int | None,
        cache_write_tokens: int | None = None,
        model_name: str | None = None,
    ) -> float | None:
        total_input_tokens = max(0, int(prompt_tokens or 0))
        cached_input_tokens = max(0, int(cached_tokens or 0))
        uncached_input_tokens = max(0, total_input_tokens - cached_input_tokens)
        output_tokens = max(0, int(completion_tokens or 0))
        return (
            (uncached_input_tokens / 1_000_000.0) * self._input_cost_per_mtok
            + (cached_input_tokens / 1_000_000.0) * self._cache_read_cost_per_mtok
            + (output_tokens / 1_000_000.0) * self._output_cost_per_mtok
        )

    def _migrate_and_scrub_legacy_codex_home(self) -> None:
        legacy_home = self.logs_dir / ".codex-home"
        if not legacy_home.exists():
            return
        legacy_sessions = legacy_home / "sessions"
        target_sessions = self.logs_dir / "sessions"
        if legacy_sessions.exists() and not legacy_sessions.is_symlink():
            for src in legacy_sessions.rglob("*.jsonl"):
                rel = src.relative_to(legacy_sessions)
                dst = target_sessions / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        shutil.rmtree(legacy_home, ignore_errors=True)

    def populate_context_post_run(self, context: AgentContext) -> None:
        self._migrate_and_scrub_legacy_codex_home()
        super().populate_context_post_run(context)

        session_files = sorted((self.logs_dir / "sessions").rglob("rollout-*.jsonl")) if (self.logs_dir / "sessions").exists() else []
        reasoning_tokens = 0
        request_count = 0
        max_in = 0
        max_cache = 0
        max_out = 0
        for sf in session_files:
            try:
                for line in sf.read_text(errors="replace").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if rec.get("type") == "event_msg" and isinstance(rec.get("payload"), dict):
                        payload = rec["payload"]
                        if payload.get("type") == "token_count":
                            request_count += 1
                            info = payload.get("info") or {}
                            total_usage = info.get("total_token_usage") or {}
                            reasoning_tokens = max(reasoning_tokens, int(total_usage.get("reasoning_output_tokens") or 0))
                            max_in = max(max_in, int(total_usage.get("input_tokens") or 0))
                            max_cache = max(max_cache, int(total_usage.get("cached_input_tokens") or 0))
                            max_out = max(max_out, int(total_usage.get("output_tokens") or 0))
            except Exception:
                pass

        if not context.n_input_tokens and max_in > 0:
            context.n_input_tokens = max_in
        if not context.n_cache_tokens and max_cache > 0:
            context.n_cache_tokens = max_cache
        if not context.n_output_tokens and max_out > 0:
            context.n_output_tokens = max_out

        n_in = int(context.n_input_tokens or 0)
        n_cache = int(context.n_cache_tokens or 0)
        n_out = int(context.n_output_tokens or 0)
        if n_in > 0 or n_out > 0 or n_cache > 0:
            computed_cost = self._compute_cost_from_pricing(
                prompt_tokens=n_in,
                completion_tokens=n_out,
                cached_tokens=n_cache,
            )
            if computed_cost is not None:
                context.cost_usd = round(computed_cost, 8)

        meta = dict(context.metadata or {})
        meta["harness"] = "codex-cli"
        meta["harness_version"] = self._codex_version
        meta["rg_version"] = self._rg_version
        meta["model_provider"] = "penguin_go"
        meta["base_url"] = self._base_url
        meta["wire_api"] = self._wire_api
        meta["supports_websockets"] = self._supports_websockets
        meta["reasoning_effort"] = self._reasoning_effort
        meta["requests"] = request_count
        meta["reasoning_output_tokens"] = reasoning_tokens
        meta["uncached_input_tokens"] = max(0, n_in - n_cache)
        meta["pricing_per_mtok_usd"] = {
            "uncached_input": self._input_cost_per_mtok,
            "cache_read": self._cache_read_cost_per_mtok,
            "output": self._output_cost_per_mtok,
        }

        outcome_path = self.logs_dir / "codex-outcome.json"
        if outcome_path.exists():
            try:
                meta["codex_outcome"] = json.loads(outcome_path.read_text())
            except Exception:
                pass

        install_path = self.logs_dir / "codex-install.json"
        if install_path.exists():
            try:
                meta["codex_install"] = json.loads(install_path.read_text())
            except Exception:
                pass

        context.metadata = meta

        traj_path = self.logs_dir / "trajectory.json"
        if traj_path.exists() and context.cost_usd is not None:
            try:
                traj_data = json.loads(traj_path.read_text())
                if isinstance(traj_data.get("final_metrics"), dict):
                    traj_data["final_metrics"]["total_cost_usd"] = context.cost_usd
                    traj_data["final_metrics"]["extra"] = {
                        **(traj_data["final_metrics"].get("extra") or {}),
                        "requests": request_count,
                        "reasoning_output_tokens": reasoning_tokens,
                        "uncached_input_tokens": max(0, n_in - n_cache),
                    }
                    traj_path.write_text(json.dumps(traj_data, indent=2, ensure_ascii=False))
            except Exception:
                pass
