# Replay an archived Codex CLI 0.175.0 trial on FrontierHarness v1.1

The [Trace release](https://github.com/lzh368/penguin-frontier-harness-eval/releases/tag/codex-0.175.0-v1.1-ds1017-evidence) contains the `config.json`, verifier reward (`result.json`), ATIF `trajectory.json`, and Codex rollout JSONL trace (`agent/sessions/.../rollout-*.jsonl`) for each of the 248 archived trials across four rounds of 62 tasks. Verify the archive and manifest using the SHA-256 checksums in the release before extracting the trial records. A trial's `config.json` records the exact adapter wrapper (`adapters.offline_codex_agent:OfflineCodexAgent`), model settings (`model_name: openai/deepseek-flash`, `base_url: https://go.penguin.ooo/api/openai`, `wire_api: responses`, `reasoning_effort: max`), and verifier settings (`adapters.recovery_verifier:RecoveryVerifier`) for that attempt. Inside each trial's rollout JSONL trace, `session_meta` records `model_provider: penguin_go` and `turn_context` records `model: deepseek-flash`, `effort: max`.

## Prepare the runtime

Use Linux x86-64, Docker Compose v2, Python 3.13, and Harbor `0.26.0`. Fetch the pinned data and adapter repository and materialize the locked 62-task dataset:

```bash
git clone https://github.com/lzh368/penguin-frontier-harness-eval.git frontier-source
SOURCE="$PWD/frontier-source"
git -C "$SOURCE" checkout --detach c65c2ae61165ed2db6b5c163b16d9eac058b1fd6
(
  cd "$SOURCE"
  python3 datasets/frontierharness-eval/v1.1.0/materialize.py --output .frontier-data/frontier-harness-eval
)
```

Export `PENGUIN_GO_API_KEY` (or `OPENAI_API_KEY`) in the host environment before executing a live replay. The evaluation host retains the original runtime archives under `/srv/data/home/liuzh/12.8` (configurable via `FHE_ROOT`):

| Input | Path on the evaluation host | SHA-256 |
| --- | --- | --- |
| Codex CLI `0.175.0` + `ripgrep 16.0.0` (`codex-bundle.tar.gz`) | `cache/codex-bundle.tar.gz` | `e1e7d78bf4f4ec11a226f0ae94c8483374c0c2918e174d57cbe817da12a3c446` |
| Main verifier cache (`verifier-deps.tar.gz`) | `cache/verifier-deps.tar.gz` | `aa1e29e6429d8b0a71e54b5ecc0c39efb089f56ef1ff24f689495fcf11404030` |
| MobileSAM verifier cache (`sam-verifier-deps.tar.gz`) | `cache/sam-verifier-deps.tar.gz` | `0ead84cd842945579f9e936e91ed9af39f04bb5a1da755e94f2ff1e7c8eb5de4` |
| HF verifier wheels | `cache/hf-wheels` | [Per-wheel hashes](hf-wheels.sha256) |

## Validate and replay one trial

From this replay directory, use a verified archived `config.json`. The command below validates the inputs and prints a relocated Harbor `TrialConfig`. Add `--execute` to launch that new trial after validation. Use a fresh output directory for the replay.

```bash
uvx --from harbor==0.26.0 python replay_trial.py \
  --trial-config "$TRIAL_CONFIG" \
  --dataset "$SOURCE/.frontier-data/frontier-harness-eval" \
  --adapter "$SOURCE/results/candidates/codex-0.175.0-v1.1-ds1017/adapter" \
  --install-bundle "$CODEX_BUNDLE" \
  --output "$REPLAY_OUTPUT"
```

For configs with `verifier.import_path: adapters.recovery_verifier:RecoveryVerifier`, add `--verifier-bundle` with the archive that matches `verifier.kwargs.recovery_bundle_sha256` (41 TB2.1 tasks per round use the main verifier cache, and `sam-cell-seg` uses the MobileSAM verifier cache). For `hf-model-inference`, add `--hf-wheels` with the directory of locked wheels.

Alternatively, on the evaluation host (or with `FHE_ROOT` pointing to a workspace containing `cache/` and `configs/base-job.json`), run a single task trial via the candidate runner script:

```bash
FHE_ROOT=/srv/data/home/liuzh/12.8 python3 \
  results/candidates/codex-0.175.0-v1.1-ds1017/scripts/run_single_trial.py \
  --task <task-slug> \
  --trial <replay-trial-id> \
  --jobs-dir <output-jobs-dir>
```
