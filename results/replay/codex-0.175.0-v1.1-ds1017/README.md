# Replay an archived Codex CLI 0.175.0 trial on FrontierHarness v1.1

The [Trace release](https://github.com/lzh368/penguin-frontier-harness-eval/releases/tag/codex-0.175.0-v1.1-ds1017-evidence) contains the `config.json`, verifier reward (`result.json`), ATIF `trajectory.json`, and Codex rollout JSONL trace (`agent/sessions/.../rollout-*.jsonl`) for each of the 248 archived trials across four rounds of 62 tasks.

## Checksums

| Asset | SHA-256 |
| --- | --- |
| `fhe-codex-0.175.0-v1.1-ds1017-evidence.tar.gz` | `e398db3942f523e587553ede335894200a9f0d0a415f95b9d080c726a268f80e` |
| `MANIFEST.json` | `638e9463bfbc630390b165eb112cac6fa1b136d39cd7b07e0d22ebc0381e415d` |
| `codex-bundle.tar.gz` (Codex CLI `0.175.0` + `ripgrep 16.0.0`) | `e1e7d78bf4f4ec11a226f0ae94c8483374c0c2918e174d57cbe817da12a3c446` |
| Main verifier cache (`verifier-deps.tar.gz`) | `aa1e29e6429d8b0a71e54b5ecc0c39efb089f56ef1ff24f689495fcf11404030` |
| MobileSAM verifier cache (`verifier-deps.tar.gz`) | `0ead84cd842945579f9e936e91ed9af39f04bb5a1da755e94f2ff1e7c8eb5de4` |

## Run or replay a trial

Use Linux x86-64, Docker Compose v2, Python 3.13, and Harbor `0.26.0`:

```bash
python3 results/candidates/codex-0.175.0-v1.1-ds1017/scripts/run_single_trial.py \
  --task <task-slug> \
  --job-name <replay-job-name> \
  --jobs-dir <output-jobs-dir>
```
