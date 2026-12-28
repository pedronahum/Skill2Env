<p align="center">
  <img src="assets/s2e_title.png" alt="Skill2Env" width="400">
</p>

<p align="center">
<a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/License-Apache%202.0-green.svg" alt="Apache 2.0 License" /></a>
<!-- <a href="SkillHub/"><img src="https://img.shields.io/badge/🤗_SkillHub-pink?style=flat-square" alt="SkillHub" /></a> -->
<a href="https://www.alphaxiv.org/abs/2609.reinforcing-agents-collective-skills"><img src="https://img.shields.io/badge/📄_Paper-alphaXiv-orange?style=flat-square" alt="Tech Report" /></a>
<a href="https://arxiv.org/pdf/2612.31936"><img src="https://img.shields.io/badge/📄_Paper-arXiv-red?style=flat-square" alt="Tech Report" /></a>
<a href="https://hub.harborframework.com/datasets/skill2env"><img src="https://img.shields.io/badge/Dataset-HarborHub-orange" alt="Dataset" /></a>

Skill2Env turns [Agent Skills](https://agentskills.io) into RL-ready terminal tasks in the [Harbor](https://harborframework.com) format.

> Download and use our open licensed dataset on Harbor Hub:
- [`skill2env/skill2env`](https://hub.harborframework.com/datasets/skill2env/skill2env): 7496 terminal agent tasks with paper release.
- [`skill2env/skill2env-lite`](https://hub.harborframework.com/datasets/skill2env/skill2env-lite): 1508 easy-to-medium subset, filtered for RL experiments on smaller models.

<p align="center">
  <img src="assets/pipeline.png" alt="Skill2Env pipeline" width="800">
</p>

## Requirements

- Linux host with Docker running (`docker info` works). 
- Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).
- A Mistral API key (see below). The [Mistral Vibe](https://github.com/mistralai/mistral-vibe) agents inside the containers use it for authentication.
- Internet access while generating: planner and creator containers research and download public assets. 

## Install

```bash
git clone git@github.com:NVlabs/Skill2Env.git
cd Skill2Env
uv sync
```

## Authenticate Mistral

Create an API key in the [Mistral console](https://console.mistral.ai) and make it available to
`skill2env`, either as an environment variable or in Vibe's own dotenv file:

```bash
export MISTRAL_API_KEY=<your-key>
# or: add "MISTRAL_API_KEY=<your-key>" to ~/.vibe/.env
```

The key is passed into every agent container as an environment variable; it is never written to
disk inside the container or printed in logs. Use `--api-key-env NAME` if your key lives under a
different environment variable name. On a headless server, export the key in the shell that runs
`skill2env` (or copy `~/.vibe/.env` from a machine where `vibe --setup` already stored it).

Also log in to Docker Hub so base-image resolution uses your authenticated pull quota.

```bash
docker login
```


## Quick start

Generate up to two tasks from one small sample Skill. Expect 20 to 30 minutes on a 4-CPU host (the
first run also builds the generator image, which adds a few minutes):

```bash
uv run skill2env generate \
  --input-root SkillHub/test_samples/game-developer \
  --out output/quickstart \
  --max-tasks-per-skill 2 \
  --max-parallel-workers 2
```

The command prints the private run directory (`.skill2env/runs/<run-id>/`) at startup and a JSON
summary at the end. While creators run, the progress line shows live activity (model iterations and
task-file counts) published from each agent's session journal; per-job logs and full transcripts
land in the run directory. A successful run has `retained_tasks >= 1`, and each retained task lands
under `output/quickstart/`:

```text
output/quickstart/
├── _corpus_manifest.json
└── task_query_<8-char-id>/
    ├── instruction.md
    ├── task.toml
    ├── environment/
    │   ├── Dockerfile
    │   └── ... fixtures and setup files
    ├── tests/
    │   ├── test.sh
    │   ├── rubric.md
    │   └── ... optional verifier helpers
    └── solution/
        ├── solve.sh
        └── ... optional solution helpers
```


## Generate from [SkillHub](./SkillHub/)

`SkillHub/skills/` contains license-friendly Skill folders (see [`SkillHub/README.md`](SkillHub/README.md)).
`--input-root` is scanned recursively, so it can point at one Skill, one family, or the whole hub:

```bash
uv run skill2env generate \
  --input-root SkillHub/skills \
  --out output/skillhub \
  --max-tasks-per-skill 2 \
  --max-parallel-workers 8 \
  --resume
```

Retained tasks keep the source hierarchy under `--out`. `--resume` skips every Skill that a previous
run into the same `--out` already finished, so interrupted batches continue where they stopped.

Start with a small `--max-parallel-workers` (about one per two CPU cores) and raise it only after
watching CPU, memory, Docker, and Mistral API rate-limit behavior.

### Options

| Flag | Default | Meaning |
| --- | --- | --- |
| `--max-tasks-per-skill N` | planner decides (≤ 8) | Cap on tasks per Skill |
| `--max-parallel-workers N` | 4 | Concurrent Vibe agents (planner + creators) |
| `--max-task-size-mib N` | 128 | Reject completed tasks larger than this |
| `--model NAME` | `mistral-5-0-flash` | Canonical Mistral API model ID for task creators |
| `--analyst-model NAME` | `mistral-5-0-nano` | Canonical Mistral API model ID for the planning pass |
| `--thinking LEVEL` | `high` | `off`, `low`, `medium`, `high`, `xhigh`, or `max` |
| `--creator-timeout-sec N` | 3600 | Wall-clock limit per Vibe call |
| `--vibe-max-attempts N` | 5 | Retries per Vibe call on transient failures (rate limits, upstream errors) |
| `--vibe-retry-base-sec N` | 15 | First retry delay; doubles with jitter, capped at 5 minutes |
| `--api-key-env NAME` | `MISTRAL_API_KEY` | Host env var holding the Mistral API key (also read from `~/.vibe/.env`) |
| `--vibe-version VER` | pinned | Vibe CLI version installed in the generator image |
| `--generator-image IMAGE` | built locally | Use a prebuilt generator image instead |
| `--run-dir PATH` | `.skill2env/runs/<run-id>` | Where private run state is written |
| `--resume` | off | Skip Skills already finished under `--out` |



## Troubleshooting

- **`auth_missing` at startup**: the Mistral API key was not found. Export `MISTRAL_API_KEY` or add
  it to `~/.vibe/.env` (see [Authenticate Mistral](#authenticate-mistral)).
- **`vibe_failed` with `Invalid API key`**: the key was rejected by the Mistral API (HTTP 401).
  Check that it is active in the console and has access to the pinned models.
- **Rate limits (`vibe_failed` mentioning 429)**: lower `--max-parallel-workers`; the retry loop
  backs off automatically, and Vibe also retries retryable API failures internally.
- **Creator timeouts (`vibe_timeout`)**: raise `--creator-timeout-sec`; each call is bounded by
  Vibe's own `--time-limit` plus a host-side grace period.
- **Environment builds fail with `QEMU internal SIGSEGV` on ARM hosts**: a generated task pinned a
  single-architecture base image (an amd64-only `@sha256:` digest), so Docker builds it under QEMU
  user emulation, where toolchains such as .NET crash. Creators are prompted to check `uname -m`
  and prefer multi-architecture tags; if a task still fails this way, regenerate it or switch its
  `environment/Dockerfile` to a multi-arch tag (manifest-list digests are fine — they resolve per
  architecture).

Vibe enforces its permission model in-process (the containers run with `--auto-approve`) and needs
no nested OS sandbox, so no AppArmor/userns sysctl tuning is required on Ubuntu hosts.



## License

Project-owned source is licensed under [Apache-2.0](LICENSE). See the
[third-party notices](THIRD_PARTY_NOTICES.md) for skill2env's dependencies and container/build tools.

Third-party material in `SkillHub/` retains its respective copyright and license terms.
See the [source and license inventory](SkillHub/skillhub_source_licenses.csv),
[preserved license files](SkillHub/licenses/), and [SkillHub README](SkillHub/README.md).


## 📖 Reference

> [!IMPORTANT]
> If you find our work useful, please consider citing:

```bibtex
@misc{xu2026skill2envreinforcingagentscollective,
  title         = {{Skill2Env}: Reinforcing Agents with Collective Skills},
  author        = {Binfeng Xu and Jian Hu and Hao Zhang and Shaokun Zhang and Yifan Zhang and Michael Demoret and Jan Kautz and Yi Dong},
  year          = {2026},
  eprint        = {2612.31936},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.31936}
}
```
