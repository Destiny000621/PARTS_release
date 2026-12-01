"""Agent backends — drive agentic coding CLIs headlessly.

Each backend runs a coding agent in a working directory with a prompt; the agent
edits files in that dir and reports. This is the ENPIRE agent class (codebase
access + run checks), NOT a chat-completion call.

- ClaudeCodeBackend: `claude -p ... --output-format json`, file tools only.
- CodexBackend:       `codex exec ... --sandbox workspace-write`.

Both use configured CLI authentication. Neither backend starts the robot or
disables permission/sandbox enforcement. A source review is not a hardware test.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
from pathlib import Path


def _find_keyfile(name: str = "openai_key.txt") -> Path | None:
    """Walk up from this file to find a `.api/<name>` (works regardless of where
    the package is moved within the research tree)."""
    for parent in Path(__file__).resolve().parents:
        cand = parent / ".api" / name
        if cand.exists():
            return cand
    return None


@dataclasses.dataclass
class AgentResult:
    ok: bool
    text: str                       # the agent's final message
    backend: str
    model: str
    num_turns: int | None = None
    cost_usd: float | None = None
    duration_s: float | None = None
    error: str = ""
    raw: str = ""                   # raw stdout (truncated)


class AgentBackend:
    name: str = "base"

    def available(self) -> bool:
        raise NotImplementedError

    def run(self, workdir: Path, prompt: str, *, model: str | None = None,
            timeout_s: int = 900, images: list[str] | None = None) -> AgentResult:
        raise NotImplementedError


def _image_prompt_note(images: list[str] | None) -> str:
    """For backends without a native image flag: point the agent at the frames on
    disk and tell it to VIEW them (its Read tool renders images)."""
    if not images:
        return ""
    lines = "\n".join(f"  - {p}" for p in images)
    return ("\n\nCAMERA FRAMES from your last attempt — VIEW each of these image files "
            "(use your image/Read tool) and reason about the geometry you SEE before editing:\n"
            f"{lines}\n")


class ClaudeCodeBackend(AgentBackend):
    """Claude Code in print mode with automatic file edits and no shell tools.

    This is CLI tool/permission restriction, not an operating-system sandbox.
    The working directory should be a separate, git-versioned artifact folder.
    Syntax checking is performed by the parent harness after authoring.
    """

    name = "claude_code"
    DEFAULT_MODEL = "opus"          # pass a full id to pin a model

    def available(self) -> bool:
        return shutil.which("claude") is not None

    def run(self, workdir: Path, prompt: str, *, model: str | None = None,
            timeout_s: int = 900, images: list[str] | None = None) -> AgentResult:
        model = self.DEFAULT_MODEL if model in (None, "__default__") else model
        if not self.available():
            return AgentResult(False, "", self.name, model, error="claude CLI not installed")
        # Claude Code has no --image flag; it reads image files via its Read tool.
        prompt = prompt + _image_prompt_note(images)
        cmd = [
            "claude", "-p", prompt,
            "--output-format", "json",
            "--model", model,
            "--permission-mode", "acceptEdits",
            "--tools", "Read,Edit,Write,Glob,Grep",
            "--strict-mcp-config",
        ]
        try:
            p = subprocess.run(cmd, cwd=str(workdir), capture_output=True,
                               text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return AgentResult(False, "", self.name, model, error=f"timeout {timeout_s}s")
        out = p.stdout.strip()
        if p.returncode != 0:
            return AgentResult(False, "", self.name, model,
                               error=f"exit {p.returncode}: {p.stderr[-400:]}", raw=out[:1000])
        # claude -p --output-format json: a single JSON object with result/is_error/...
        try:
            obj = json.loads(out)
            text = obj.get("result", "") or obj.get("text", "")
            is_err = bool(obj.get("is_error", False))
            return AgentResult(
                ok=not is_err, text=text, backend=self.name, model=model,
                num_turns=obj.get("num_turns"), cost_usd=obj.get("total_cost_usd"),
                duration_s=(obj.get("duration_ms") or 0) / 1000.0 or None,
                raw=out[:1000],
            )
        except json.JSONDecodeError:
            # fall back to raw text (older/newer formats)
            return AgentResult(ok=True, text=out, backend=self.name, model=model, raw=out[:1000])


class CodexBackend(AgentBackend):
    """Codex CLI with workspace writes and no interactive approval requests.

    Commands that require leaving the sandbox fail instead of bypassing it.
    Uses the CLI's configured model unless the caller explicitly selects one.
    """

    name = "codex"
    DEFAULT_MODEL = None

    def available(self) -> bool:
        return shutil.which("codex") is not None

    def run(self, workdir: Path, prompt: str, *, model: str | None = "__default__",
            timeout_s: int = 900, images: list[str] | None = None) -> AgentResult:
        model = self.DEFAULT_MODEL if model == "__default__" else model
        if not self.available():
            return AgentResult(False, "", self.name, model or "?",
                               error="codex CLI not installed (npm i -g @openai/codex)")
        env = dict(os.environ)
        kf = _find_keyfile()
        if kf and "OPENAI_API_KEY" not in env:
            env["OPENAI_API_KEY"] = kf.read_text().strip()
        # autonomous, non-interactive editing in the (isolated) workdir
        cmd = ["codex", "--ask-for-approval", "never", "exec", "--sandbox", "workspace-write",
               "--skip-git-repo-check", "-C", str(workdir)]
        if model:
            cmd += ["-m", model]
        # Codex has a native vision flag; one -i per file so the positional prompt
        # is not swallowed by the variadic <FILE>... .
        for img in (images or []):
            cmd += ["-i", str(img)]
        cmd += [prompt]
        try:
            p = subprocess.run(cmd, cwd=str(workdir), capture_output=True,
                               text=True, timeout=timeout_s, env=env)
        except subprocess.TimeoutExpired:
            return AgentResult(False, "", self.name, model or "?", error=f"timeout {timeout_s}s")
        out = (p.stdout or "").strip()
        ok = p.returncode == 0
        return AgentResult(ok=ok, text=out, backend=self.name, model=model or "default",
                           error="" if ok else f"exit {p.returncode}: {(p.stderr or out)[-500:]}",
                           raw=out[:1500])


_BACKENDS = {"claude_code": ClaudeCodeBackend, "codex": CodexBackend}


def get_backend(name: str) -> AgentBackend:
    if name not in _BACKENDS:
        raise ValueError(f"unknown backend {name!r}; choices: {list(_BACKENDS)}")
    return _BACKENDS[name]()
