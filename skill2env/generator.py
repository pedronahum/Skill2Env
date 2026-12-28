# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Containerized Mistral Vibe runner for one-call task creation."""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable, Optional, Protocol, TypeVar

from .axes import AxisPreference, valid_axis_label
from .models import (
    AssetRecommendation,
    AssetSource,
    ContractError,
    CreatorResult,
    SkillBundle,
    Workflow,
)
from .prompts import creator_prompt, workflow_analysis_prompt
from .tracker import RunTracker


DEFAULT_VIBE_VERSION = "3.2.9"
DEFAULT_MODEL = "mistral-5-0-flash"
DEFAULT_ANALYST_MODEL = "mistral-5-0-nano"
DEFAULT_THINKING = "high"
THINKING_LEVELS = ("off", "low", "medium", "high", "xhigh", "max")
MAX_WORKFLOWS = 8
DEFAULT_MAX_VIBE_ATTEMPTS = 5
DEFAULT_RETRY_BASE_DELAY_SEC = 15.0
RETRY_MAX_DELAY_SEC = 300.0
HEARTBEAT_INTERVAL_SEC = 20.0
GENERATOR_IMAGE_REVISION = "vibe1"
DEFAULT_API_KEY_ENV = "MISTRAL_API_KEY"

# VIBE_HOME lives inside the bind-mounted workspace so the container user (the
# host uid/gid) can write session state without any image-side permission setup.
CONTAINER_VIBE_HOME = PurePosixPath(".vibe-home")
CONTAINER_HOME = PurePosixPath(".home")
CONTAINER_EXPORT_DIR = PurePosixPath("vibe-export")

# Transient upstream failures worth retrying with backoff. Vibe already retries
# retryable API failures internally (api_retry_max_elapsed_time), so the outer
# loop mainly catches container-level and exhausted-retry failures.
_RETRYABLE_OUTPUT = re.compile(
    r"rate limit"
    r"|too many requests"
    r"|\b429\b"
    r"|usage limit"
    r"|internal server error"
    r"|bad gateway"
    r"|service unavailable"
    r"|gateway timeout"
    r"|\boverloaded\b"
    r"|connection reset by peer"
    r"|stream disconnected",
    re.IGNORECASE,
)
_RETRYABLE_CODES = {"vibe_failed"}

_T = TypeVar("_T")


def retryable_vibe_error(exc: "GeneratorError") -> bool:
    return exc.code in _RETRYABLE_CODES and bool(_RETRYABLE_OUTPUT.search(str(exc)))


def default_generator_image(vibe_version: str) -> str:
    """Return a cache-busting tag for the bundled generator toolset."""
    return f"skill2env-vibe:{vibe_version}-{GENERATOR_IMAGE_REVISION}"


class GeneratorError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class CreationRun:
    workspace: Path
    task_dir: Optional[Path]
    result: CreatorResult
    transcript: str
    prompt: str


class AgentRunner(Protocol):
    model: str
    analyst_model: str
    thinking: str
    vibe_version: str
    image: str

    def prepare(self) -> None: ...

    def analyze(
        self,
        bundle: SkillBundle,
        *,
        state_dir: Path,
        max_workflows: int = MAX_WORKFLOWS,
    ) -> list[Workflow]: ...

    def create(
        self,
        bundle: SkillBundle,
        *,
        task_name: str,
        variant_index: int,
        state_dir: Path,
        axes: AxisPreference,
        workflow: Workflow | None = None,
    ) -> CreationRun: ...


class ContainerizedVibeRunner:
    """Run one isolated creator per task without exposing the host Docker daemon."""

    def __init__(
        self,
        *,
        api_key_env: str = DEFAULT_API_KEY_ENV,
        model: str = DEFAULT_MODEL,
        analyst_model: str = DEFAULT_ANALYST_MODEL,
        thinking: str = DEFAULT_THINKING,
        vibe_version: str = DEFAULT_VIBE_VERSION,
        image: Optional[str] = None,
        creator_timeout_sec: int = 3600,
        tracker: Optional[RunTracker] = None,
        max_parallel_workers: Optional[int] = None,
        max_vibe_attempts: int = DEFAULT_MAX_VIBE_ATTEMPTS,
        retry_base_delay_sec: float = DEFAULT_RETRY_BASE_DELAY_SEC,
    ):
        if not model.strip():
            raise ValueError("a pinned Mistral model is required")
        if not analyst_model.strip():
            raise ValueError("a pinned Mistral analyst model is required")
        if thinking not in THINKING_LEVELS:
            raise ValueError(f"thinking must be one of {THINKING_LEVELS!r}")
        if not vibe_version.strip():
            raise ValueError("a pinned Vibe CLI version is required")
        if not api_key_env.strip():
            raise ValueError("an API key environment variable name is required")
        if max_parallel_workers is not None and max_parallel_workers < 1:
            raise ValueError("max_parallel_workers must be positive")
        if max_vibe_attempts < 1:
            raise ValueError("max_vibe_attempts must be positive")
        if retry_base_delay_sec <= 0:
            raise ValueError("retry_base_delay_sec must be positive")
        self.model = model.strip()
        self.analyst_model = analyst_model.strip()
        self.thinking = thinking
        self.api_key_env = api_key_env.strip()
        self.vibe_version = vibe_version.strip()
        self.image = image or default_generator_image(self.vibe_version)
        self._external_image = image is not None
        self.creator_timeout_sec = creator_timeout_sec
        self.tracker = tracker
        self.max_vibe_attempts = max_vibe_attempts
        self.retry_base_delay_sec = retry_base_delay_sec
        # Global cap on concurrent Vibe agent containers (planner + creators),
        # regardless of how the calling thread pools are shaped.
        self._worker_slots = (
            threading.BoundedSemaphore(max_parallel_workers)
            if max_parallel_workers is not None
            else None
        )
        self._prepared = False
        self._active_processes: set[subprocess.Popen[str]] = set()
        self._active_lock = threading.Lock()

    def cancel_all(self) -> None:
        with self._active_lock:
            processes = list(self._active_processes)
        for process in processes:
            if process.poll() is None:
                process.terminate()

    def prepare(self) -> None:
        if self._prepared:
            return
        if shutil.which("docker") is None:
            raise GeneratorError("docker_unavailable", "docker is not on PATH")
        self._ensure_api_key()

        inspect = _host_command(["docker", "image", "inspect", self.image], timeout=60)
        if inspect.returncode != 0:
            if self._external_image:
                pull = _host_command(["docker", "pull", self.image], timeout=900)
                if pull.returncode != 0:
                    raise GeneratorError(
                        "generator_image_pull_failed", _bounded_output(pull, 8000)
                    )
            else:
                dockerfile = Path(__file__).with_name("generator.Dockerfile")
                build = _host_command(
                    [
                        "docker",
                        "build",
                        "--build-arg",
                        f"VIBE_VERSION={self.vibe_version}",
                        "--tag",
                        self.image,
                        "--file",
                        str(dockerfile),
                        str(dockerfile.parent),
                    ],
                    timeout=900,
                )
                if build.returncode != 0:
                    raise GeneratorError(
                        "generator_image_build_failed", _bounded_output(build, 12000)
                    )

        version = _host_command(
            ["docker", "run", "--rm", "--entrypoint", "vibe", self.image, "--version"],
            timeout=60,
        )
        if version.returncode != 0:
            raise GeneratorError("vibe_unavailable", _bounded_output(version, 4000))
        reported = (version.stdout or version.stderr).strip()
        if not self._external_image and self.vibe_version not in reported:
            raise GeneratorError(
                "vibe_version_mismatch",
                f"generator image reports {reported!r}, expected {self.vibe_version!r}",
            )
        if self._external_image:
            self.vibe_version = reported.split()[-1] if reported else self.vibe_version
        self._prepared = True

    def _ensure_api_key(self) -> None:
        """Resolve the Mistral API key into the process environment.

        The key is read from the host environment variable named by
        ``api_key_env``, falling back to the same name in ``$VIBE_HOME/.env``
        (or ``~/.vibe/.env``). It is then exported as ``MISTRAL_API_KEY`` so the
        docker client passes it into every container with ``--env``; the value
        never appears in command lines, logs, or error messages.
        """
        key = os.environ.get(self.api_key_env) or _dotenv_lookup(self.api_key_env)
        if not key:
            raise GeneratorError(
                "auth_missing",
                f"Mistral API key not found: set {self.api_key_env} in the environment "
                f"or add it to ~/.vibe/.env (create one at https://console.mistral.ai)",
            )
        os.environ.setdefault(DEFAULT_API_KEY_ENV, key)

    def analyze(
        self,
        bundle: SkillBundle,
        *,
        state_dir: Path,
        max_workflows: int = MAX_WORKFLOWS,
    ) -> list[Workflow]:
        """Identify the distinct instructed workflows in a Skill (host-owned pre-pass)."""
        self.prepare()
        return self._retry_vibe(
            lambda: self._analyze_once(
                bundle, state_dir=state_dir, max_workflows=max_workflows
            ),
            state_dir=state_dir,
            phase="analyst",
            variant_index=0,
        )

    def _analyze_once(
        self,
        bundle: SkillBundle,
        *,
        state_dir: Path,
        max_workflows: int,
    ) -> list[Workflow]:
        workspace = _new_workspace(state_dir, f"analyze-{_safe_name(bundle.id)}-")
        try:
            _stage_bundle(bundle, workspace / "source")
            prompt = workflow_analysis_prompt(bundle=bundle, max_workflows=max_workflows)
            result_path = workspace / "workflows.json"
            self._run_vibe(
                workspace=workspace,
                prompt=prompt,
                transcript_path=workspace / "analyst-transcript.json",
                output_path=workspace / "analyst-last-message.txt",
                timeout=self.creator_timeout_sec,
                state_dir=state_dir,
                variant_index=0,
                phase="analyst",
                model=self.analyst_model,
            )
            try:
                data = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise GeneratorError("workflow_contract_failed", str(exc)) from exc
            return _parse_workflows(data, limit=max_workflows)
        finally:
            _rmtree_writable(workspace)

    def create(
        self,
        bundle: SkillBundle,
        *,
        task_name: str,
        variant_index: int,
        state_dir: Path,
        axes: AxisPreference,
        workflow: Workflow | None = None,
    ) -> CreationRun:
        self.prepare()
        return self._retry_vibe(
            lambda: self._create_once(
                bundle,
                task_name=task_name,
                variant_index=variant_index,
                state_dir=state_dir,
                axes=axes,
                workflow=workflow,
            ),
            state_dir=state_dir,
            phase="creator",
            variant_index=variant_index,
        )

    def _retry_vibe(
        self,
        attempt_fn: Callable[[], _T],
        *,
        state_dir: Path,
        phase: str,
        variant_index: int,
    ) -> _T:
        """Run one Vibe call, retrying provider failures or transient upstream errors.

        Each retry starts from a fresh workspace (the failed one is discarded),
        so a partially written task tree never leaks into the next attempt.
        """
        delay = self.retry_base_delay_sec
        for attempt in range(1, self.max_vibe_attempts + 1):
            try:
                return attempt_fn()
            except GeneratorError as exc:
                cancelled = self.tracker is not None and self.tracker.cancelled
                retryable = retryable_vibe_error(exc)
                if (
                    cancelled
                    or attempt >= self.max_vibe_attempts
                    or not retryable
                ):
                    raise
                failed_workspace = getattr(exc, "workspace", None)
                if failed_workspace is not None:
                    _rmtree_writable(failed_workspace)
                sleep_for = min(delay, RETRY_MAX_DELAY_SEC) * random.uniform(0.5, 1.5)
                self._note_retry(
                    state_dir=state_dir,
                    phase=phase,
                    variant_index=variant_index,
                    attempt=attempt,
                    sleep_for=sleep_for,
                    exc=exc,
                )
                if self._sleep_unless_cancelled(sleep_for):
                    raise
                delay *= 2
        raise AssertionError("unreachable")

    def _sleep_unless_cancelled(self, seconds: float) -> bool:
        """Sleep in small slices; return True if the run was cancelled meanwhile."""
        deadline = time.monotonic() + seconds
        while True:
            if self.tracker is not None and self.tracker.cancelled:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(remaining, 2.0))

    def _note_retry(
        self,
        *,
        state_dir: Path,
        phase: str,
        variant_index: int,
        attempt: int,
        sleep_for: float,
        exc: GeneratorError,
    ) -> None:
        if self.tracker is None:
            return
        job_id = self.tracker.job_id_for(state_dir, phase, variant_index)
        if job_id is None:
            return
        detail = " ".join(str(exc).split())[:200]
        self.tracker.update_job(
            job_id,
            status="running",
            stage="retrying",
            message=(
                f"[{exc.code}] retry {attempt}/{self.max_vibe_attempts - 1} "
                f"in {sleep_for:.0f}s: {detail}"
            ),
        )

    def _create_once(
        self,
        bundle: SkillBundle,
        *,
        task_name: str,
        variant_index: int,
        state_dir: Path,
        axes: AxisPreference,
        workflow: Workflow | None = None,
    ) -> CreationRun:
        workspace = _new_workspace(state_dir, f"create-{_safe_name(bundle.id)}-")
        _stage_bundle(bundle, workspace / "source")
        task_dir = workspace / task_name
        for relative in ("environment", "tests", "solution"):
            (task_dir / relative).mkdir(parents=True, exist_ok=True)
        prompt = creator_prompt(
            bundle=bundle,
            task_name=task_name,
            variant_index=variant_index,
            axes=axes,
            workflow=workflow,
        )
        transcript_path = workspace / "creator-transcript.json"
        output_path = workspace / "creator-last-message.txt"
        result_path = workspace / "creator-result.json"
        try:
            transcript = self._run_vibe(
                workspace=workspace,
                prompt=prompt,
                transcript_path=transcript_path,
                output_path=output_path,
                timeout=self.creator_timeout_sec,
                state_dir=state_dir,
                variant_index=variant_index,
                model=self.model,
            )
            try:
                result = CreatorResult.from_dict(
                    json.loads(result_path.read_text(encoding="utf-8"))
                )
            except (OSError, json.JSONDecodeError, ContractError, TypeError) as exc:
                raise GeneratorError("creator_contract_failed", str(exc)) from exc

            if result.status == "created" and not task_dir.is_dir():
                raise GeneratorError(
                    "task_missing", f"creator did not create expected directory {task_name!r}"
                )
            if result.status == "skipped":
                if any(path.is_file() or path.is_symlink() for path in task_dir.rglob("*")):
                    raise GeneratorError(
                        "skip_left_task", "skipped creator result left task files"
                    )
                shutil.rmtree(task_dir, ignore_errors=True)
            return CreationRun(
                workspace=workspace,
                task_dir=task_dir if result.status == "created" else None,
                result=result,
                transcript=transcript,
                prompt=prompt,
            )
        except GeneratorError as exc:
            wrapped = GeneratorError(
                exc.code, f"{exc} (diagnostic workspace: {workspace})"
            )
            # Let the retry loop discard this workspace before re-attempting.
            wrapped.workspace = workspace
            raise wrapped from exc

    def _run_vibe(
        self,
        *,
        workspace: Path,
        prompt: str,
        transcript_path: Path,
        output_path: Path,
        timeout: int,
        state_dir: Path,
        variant_index: int,
        model: str,
        phase: str = "creator",
    ) -> str:
        if self._worker_slots is None:
            return self._execute_vibe(
                workspace=workspace,
                prompt=prompt,
                transcript_path=transcript_path,
                output_path=output_path,
                timeout=timeout,
                state_dir=state_dir,
                variant_index=variant_index,
                model=model,
                phase=phase,
            )
        with self._worker_slots:
            return self._execute_vibe(
                workspace=workspace,
                prompt=prompt,
                transcript_path=transcript_path,
                output_path=output_path,
                timeout=timeout,
                state_dir=state_dir,
                variant_index=variant_index,
                model=model,
                phase=phase,
            )

    def _execute_vibe(
        self,
        *,
        workspace: Path,
        prompt: str,
        transcript_path: Path,
        output_path: Path,
        timeout: int,
        state_dir: Path,
        variant_index: int,
        model: str,
        phase: str = "creator",
    ) -> str:
        workspace = workspace.resolve()
        # Host-owned HOME/VIBE_HOME inside the bind mount so the non-root
        # container user can write ephemeral state, and so created task files
        # stay writable by the host process that authors task.toml afterward.
        home_dir = workspace / CONTAINER_HOME
        home_dir.mkdir(parents=True, exist_ok=True)
        vibe_home = workspace / CONTAINER_VIBE_HOME
        vibe_home.mkdir(parents=True, exist_ok=True)
        _write_vibe_config(vibe_home, {self.model, self.analyst_model})
        export_dir = workspace / CONTAINER_EXPORT_DIR
        command = [
            "docker",
            "run",
            "--rm",
            "--interactive",
            # Vibe has no nested OS sandbox: its permission model is enforced
            # in-process (--auto-approve below), so the container keeps Docker's
            # default seccomp/AppArmor confinement. The container still runs as
            # the host uid/gid and receives only the workspace mount below.
            *_docker_user_args(),
            "--mount",
            f"type=bind,src={workspace},dst={workspace}",
            "--workdir",
            str(workspace),
            "--env",
            f"HOME={home_dir}",
            "--env",
            f"VIBE_HOME={vibe_home}",
            # Pass-through: the docker client forwards the host process value.
            "--env",
            DEFAULT_API_KEY_ENV,
            "--env",
            "VIBE_AUTH_MECHANISM=api_key",
            "--env",
            "VIBE_ENABLE_TELEMETRY=false",
            "--env",
            "VIBE_ENABLE_UPDATE_CHECKS=false",
            self.image,
            # Headless one-shot: prompt on stdin, JSON journal on stdout, and a
            # durable export (export.json + session journal copy) on exit.
            "-p",
            "--output",
            "json",
            "--output-dir",
            str(export_dir),
            "--auto-approve",
            "--model",
            model,
            "--thinking",
            self.thinking,
            "--time-limit",
            str(timeout),
        ]
        durable_stdout = None
        durable_stderr = None
        job_id = None
        if self.tracker is not None:
            job_id = self.tracker.job_id_for(state_dir, phase, variant_index)
            if job_id is not None:
                durable_stdout, durable_stderr = self.tracker.log_paths(job_id)

        transcript_parts: list[str] = []
        stderr_parts: list[str] = []
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            raise GeneratorError("docker_execution_failed", str(exc)) from exc

        with self._active_lock:
            self._active_processes.add(process)

        stdout_targets = [transcript_path]
        if durable_stdout is not None and durable_stdout != transcript_path:
            stdout_targets.append(durable_stdout)
        stderr_targets = [durable_stderr] if durable_stderr is not None else []
        drain_threads = [
            threading.Thread(
                target=_drain_stream,
                args=(process.stdout, stdout_targets, transcript_parts),
                name="skill2env-creator-stdout",
                daemon=True,
            ),
            threading.Thread(
                target=_drain_stream,
                args=(process.stderr, stderr_targets, stderr_parts),
                name="skill2env-creator-stderr",
                daemon=True,
            ),
        ]
        for thread in drain_threads:
            thread.start()

        # Live progress: vibe emits its output only at exit, so without a
        # heartbeat the tracker (and the terminal progress line) stays silent
        # for the whole run. Publish journal-derived activity while running.
        heartbeat_stop = threading.Event()
        heartbeat_thread = None
        if self.tracker is not None and job_id is not None and phase == "creator":
            heartbeat_thread = threading.Thread(
                target=self._heartbeat,
                args=(job_id, workspace, heartbeat_stop),
                name="skill2env-heartbeat",
                daemon=True,
            )
            heartbeat_thread.start()

        try:
            if process.stdin is not None:
                process.stdin.write(prompt)
                process.stdin.close()
            # Vibe's own --time-limit fires at `timeout` and exits 3 after
            # writing the export; the host wait allows a grace period for that.
            returncode = process.wait(timeout=timeout + 60)
        except subprocess.TimeoutExpired as exc:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise GeneratorError("vibe_timeout", f"Vibe timed out after {timeout}s") from exc
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
        except OSError as exc:
            process.kill()
            process.wait()
            raise GeneratorError("docker_execution_failed", str(exc)) from exc
        finally:
            heartbeat_stop.set()
            if heartbeat_thread is not None:
                heartbeat_thread.join(timeout=5)
            for thread in drain_threads:
                thread.join(timeout=5)
            with self._active_lock:
                self._active_processes.discard(process)

        transcript = "".join(transcript_parts)
        stderr = "".join(stderr_parts)
        export = _read_export(export_dir)
        if returncode != 0 or (export is not None and export.get("outcome") != "finished"):
            raise _vibe_run_failure(returncode, transcript, stderr, export, timeout)
        final_message = _final_assistant_text(transcript)
        if final_message is None:
            raise GeneratorError(
                "vibe_output_missing", "Vibe produced no final assistant message"
            )
        output_path.write_text(final_message, encoding="utf-8")
        return transcript

    def _heartbeat(self, job_id: str, workspace: Path, stop: threading.Event) -> None:
        """Publish live progress to the tracker while a creator run is in flight.

        Best-effort only: any failure here must never break the run.
        """
        last = ""
        while not stop.wait(HEARTBEAT_INTERVAL_SEC):
            if self.tracker is None or self.tracker.cancelled:
                return
            try:
                progress = _journal_progress(workspace)
            except Exception:
                continue
            if not progress or progress == last:
                continue
            last = progress
            try:
                self.tracker.update_job(
                    job_id, status="running", stage="creating", message=progress
                )
            except Exception:
                continue


MAX_AXIS_POOL_COMBOS = 5


def _parse_workflows(data: object, *, limit: int) -> list[Workflow]:
    """Leniently parse the planner's workflows.json into a bounded Workflow list.

    ``name``/``summary`` are required; ``plan``, ``asset_recommendations``, and
    ``axis_pool`` are optional planner enrichments that degrade to empty values,
    never to a failed run.
    """
    raw = data.get("workflows", []) if isinstance(data, dict) else data
    if not isinstance(raw, list):
        return []
    workflows: list[Workflow] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        summary = str(item.get("summary", "")).strip()
        if name and summary:
            workflows.append(
                Workflow(
                    name=name,
                    summary=summary,
                    plan=_parse_plan(item.get("plan")),
                    asset_recommendations=_parse_asset_recommendations(
                        item.get("asset_recommendations")
                    ),
                    axis_pool=_parse_axis_pool(item.get("axis_pool")),
                )
            )
        if len(workflows) >= limit:
            break
    return workflows


def _parse_plan(value: object) -> dict:
    if not isinstance(value, dict):
        return {}
    return {str(key): item for key, item in value.items() if str(key).strip()}


def _parse_asset_recommendations(value: object) -> tuple[AssetRecommendation, ...]:
    """Keep well-shaped planner guidance without validating remote availability."""
    if not isinstance(value, list):
        return ()
    recommendations: list[AssetRecommendation] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        purpose = _nonempty_text(item.get("purpose"))
        kind = _nonempty_text(item.get("kind"))
        composition = _nonempty_text(item.get("composition"))
        fallback = _nonempty_text(item.get("fallback"))
        if not all((purpose, kind, composition, fallback)):
            continue
        recommendations.append(
            AssetRecommendation(
                purpose=purpose,
                kind=kind,
                sources=_parse_asset_sources(item.get("sources")),
                composition=composition,
                fallback=fallback,
            )
        )
    return tuple(recommendations)


def _parse_asset_sources(value: object) -> tuple[AssetSource, ...]:
    if not isinstance(value, list):
        return ()
    sources: list[AssetSource] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        description = _nonempty_text(item.get("description"))
        url = _nonempty_text(item.get("url"))
        path = _nonempty_text(item.get("path"))
        revision = _nonempty_text(item.get("revision"))
        if description and (url or path):
            sources.append(
                AssetSource(
                    description=description,
                    url=url or None,
                    path=path or None,
                    revision=revision or None,
                )
            )
    return tuple(sources)


def _nonempty_text(value: object) -> str:
    return value.strip() if isinstance(value, str) and value.strip() else ""


def _parse_axis_pool(value: object) -> tuple:
    if not isinstance(value, list):
        return ()
    combos: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict) or not valid_axis_label(item.get("archetype")):
            continue
        combo = {"archetype": item["archetype"]}
        for key in ("primary_verifier_pattern", "persona"):
            if valid_axis_label(item.get(key)):
                combo[key] = item[key]
        combos.append(combo)
        if len(combos) >= MAX_AXIS_POOL_COMBOS:
            break
    return tuple(combos)


def _write_vibe_config(vibe_home: Path, models: set[str]) -> None:
    """Pin the runner's models in VIBE_HOME so `--model` always resolves.

    Vibe resolves `--model` against its model catalog, which needs an
    authenticated fetch at startup; defining the models explicitly keeps the
    pinned identifiers valid even when the catalog is unreachable. Model values
    are canonical Mistral API model IDs served by the built-in `mistral` provider.
    """
    entries = "\n".join(
        f"[[models]]\nname = {json.dumps(name)}\nprovider = \"mistral\"\nalias = {json.dumps(name)}\n"
        for name in sorted(models)
    )
    (vibe_home / "config.toml").write_text(entries, encoding="utf-8")


def _dotenv_lookup(name: str) -> Optional[str]:
    """Read ``name`` from $VIBE_HOME/.env (default ~/.vibe/.env), if present."""
    vibe_home = Path(os.environ.get("VIBE_HOME", "~/.vibe")).expanduser()
    env_file = vibe_home / ".env"
    try:
        lines = env_file.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        if key.strip() == name:
            return value.strip().strip("'\"") or None
    return None


def _read_export(export_dir: Path) -> Optional[dict]:
    """Read the Vibe run export (export.json) written by --output-dir, if any."""
    try:
        data = json.loads((export_dir / "export.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _journal_progress(workspace: Path) -> Optional[str]:
    """Summarize live agent activity from the Vibe session journal, if any.

    Journals roll over into numbered segments and the newest segment can be
    empty, so scan the tails of the latest few segments. Returns None when
    there is nothing meaningful to report yet.
    """
    journals = sorted(
        workspace.glob(".vibe-home/logs/session/unified/*/journal/*.jsonl")
    )[-3:]
    iterations: list[str] = []
    for journal in journals:
        try:
            size = journal.stat().st_size
            if size == 0:
                continue
            with journal.open("rb") as handle:
                handle.seek(max(0, size - 512_000))
                tail = handle.read().decode("utf-8", errors="replace")
        except OSError:
            continue
        iterations.extend(re.findall(r'"iteration":\s*(\d+)', tail))
    task_files = sum(1 for path in workspace.glob("task_*/**/*") if path.is_file())
    if not iterations and task_files == 0:
        return None
    parts = []
    if iterations:
        parts.append(f"iteration {iterations[-1]}")
    parts.append(f"{task_files} task files")
    return " · ".join(parts)


def _final_assistant_text(transcript: str) -> Optional[str]:
    """Extract the last assistant message text from a `vibe --output json` journal."""
    try:
        entries = json.loads(transcript)
    except json.JSONDecodeError:
        return None
    if not isinstance(entries, list):
        return None
    for entry in reversed(entries):
        if (
            isinstance(entry, dict)
            and entry.get("type") == "message"
            and entry.get("role") == "assistant"
        ):
            content = entry.get("content")
            if isinstance(content, list):
                parts = [
                    item.get("text", "")
                    for item in content
                    if isinstance(item, dict) and item.get("type") == "text"
                ]
                text = "".join(parts).strip()
                if text:
                    return text
    return None


def _vibe_run_failure(
    returncode: int,
    transcript: str,
    stderr: str,
    export: Optional[dict],
    timeout: int,
) -> GeneratorError:
    """Map a failed Vibe run to a GeneratorError, preferring export diagnostics."""
    stop_reason = str(export.get("stop_reason") or "") if export else ""
    outcome = str(export.get("outcome") or "") if export else ""
    error = export.get("error") if export else None
    error_detail = ""
    if isinstance(error, dict):
        error_detail = str(error.get("message") or error.get("code") or "")
    elif error:
        error_detail = str(error)
    timed_out = returncode == 3 or "time" in stop_reason.lower() or outcome == "time_limit"
    if timed_out:
        return GeneratorError(
            "vibe_timeout", f"Vibe hit the {timeout}s time limit (stop_reason={stop_reason!r})"
        )
    completed = subprocess.CompletedProcess(["vibe"], returncode, transcript, stderr)
    detail = _bounded_output(completed, 12000)
    if error_detail:
        detail = f"{error_detail}\n{detail}"
    if outcome and outcome != "finished":
        detail = f"outcome={outcome!r} stop_reason={stop_reason!r}\n{detail}"
    return GeneratorError("vibe_failed", detail)


def _drain_stream(
    stream: Optional[object], targets: list[Optional[Path]], capture: list[str]
) -> None:
    if stream is None:
        return
    handles = []
    try:
        for path in targets:
            if path is None:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            handles.append(path.open("a", encoding="utf-8"))
        for line in iter(stream.readline, ""):
            capture.append(line)
            for handle in handles:
                handle.write(line)
                handle.flush()
    finally:
        for handle in handles:
            handle.close()
        stream.close()


def _stage_bundle(bundle: SkillBundle, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    root = bundle.root.resolve()

    for current, directories, _ in os.walk(root, followlinks=False):
        current_path = Path(current)
        relative_dir = current_path.relative_to(root)
        (destination / relative_dir).mkdir(parents=True, exist_ok=True)
        for name in directories:
            source = current_path / name
            target = destination / relative_dir / name
            if source.is_symlink():
                _stage_internal_symlink(source, target, root, destination)
            else:
                target.mkdir(parents=True, exist_ok=True)

    for record in bundle.files:
        source_path = root / record.path
        source = source_path.resolve()
        try:
            source.relative_to(root)
        except ValueError as exc:
            raise GeneratorError(
                "source_escape", f"bundle file escaped source root: {record.path}"
            ) from exc
        target = destination / record.path
        target.parent.mkdir(parents=True, exist_ok=True)
        if source_path.is_symlink():
            _stage_internal_symlink(source_path, target, root, destination)
        else:
            shutil.copy2(source, target)


def _stage_internal_symlink(
    source: Path, target: Path, source_root: Path, destination_root: Path
) -> None:
    resolved = source.resolve()
    try:
        resolved_relative = resolved.relative_to(source_root)
    except ValueError as exc:
        raise GeneratorError(
            "source_escape", f"bundle symlink escaped source root: {source}"
        ) from exc
    staged_target = destination_root / resolved_relative
    relative_target = os.path.relpath(staged_target, start=target.parent)
    target.symlink_to(relative_target, target_is_directory=resolved.is_dir())


def _new_workspace(state_dir: Path, prefix: str) -> Path:
    workspaces = state_dir / "workspaces"
    workspaces.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=workspaces)).resolve()


def _rmtree_writable(path: Path) -> None:
    """Remove a workspace tree that may contain read-only files.

    Vibe stores a read-only plugin-package snapshot under VIBE_HOME, which
    makes a plain rmtree fail silently (ignore_errors=True) and leak the whole
    workspace on disk. chmod first, then remove. Symlinks are never followed:
    chmod through a link could modify files outside the workspace.
    """
    for root, dirs, files in os.walk(path):
        for name in [".", *dirs, *files]:
            candidate = os.path.join(root, name)
            if os.path.islink(candidate):
                continue
            try:
                os.chmod(candidate, 0o700 if name in dirs or name == "." else 0o600)
            except OSError:
                pass
    shutil.rmtree(path, ignore_errors=True)


def _docker_user_args() -> list[str]:
    """Run the creator as the host user so bind-mounted files stay host-owned.

    Without this, the container defaults to root and leaves root-owned task
    trees that the host cannot rewrite (e.g. when authoring task.toml).
    """
    getuid = getattr(os, "getuid", None)
    getgid = getattr(os, "getgid", None)
    if getuid is None or getgid is None:
        return []
    return ["--user", f"{getuid()}:{getgid()}"]


def _safe_name(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_" else "-" for char in value)
    return cleaned.strip("-") or "skill"


def _bounded_output(result: subprocess.CompletedProcess[str], limit: int) -> str:
    value = (result.stdout or "") + (result.stderr or "")
    return value[-limit:] or f"command exited {result.returncode} without output"


def _host_command(command: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise GeneratorError(
            "docker_timeout", f"Docker command timed out after {timeout}s: {command[:3]!r}"
        ) from exc
    except OSError as exc:
        raise GeneratorError("docker_execution_failed", str(exc)) from exc
