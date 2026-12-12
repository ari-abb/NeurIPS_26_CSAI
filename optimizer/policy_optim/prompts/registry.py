"""Per-cell prompt registry — versioned policy storage with content-hash + lineage.

Each cell-run has its own `policies/` directory under the run_dir. Every
policy the optimizer produces (including the seed at v000) gets a YAML
file there. Filenames are version-numbered (`v003.yaml`); the content
hash lives INSIDE the YAML so the human-readable name is preserved but
content addressing is available for any "did this actually change?" check.

Lineage:
  • Seed → v000, parent_ref=None, seed_source records the baseline YAML path
  • Iter k → v{k:03d}, parent_ref = whichever version was given to the
    optimizer as input this iter. For OPRO/APO/TextGrad/MIPROv2 this is
    always v{k-1}, but GEPA can backtrack (parent_ref might be v{k-5}
    if it pulled an older entry from its Pareto archive). The registry
    just records what the runner says happened.

File schema (`policies/v003.yaml`):

    version: "v003"
    content_hash: "sha256:abc123..."   # of policy_text only
    iter_idx: 3
    parent_ref: "v002"                 # null only for v000 (the seed)
    seed_source: null                  # baseline YAML path for v000, null otherwise
    created_utc: "2026-05-28T..."
    optimizer_id: "apo"                # "baseline" for v000
    optimizer_llm: "gpt_oss_20b"       # "none" for v000
    rationale: "..."                   # OptimizerOutput.rationale; null for v000
    policy_text: |
      ...the actual prompt the judge will see in its system message...

Integrity: `read(...)` recomputes the content_hash and refuses to load a
file where the stored hash disagrees — catches manual edits, file
corruption, or partial writes.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

from ruamel.yaml import YAML

_yaml = YAML(typ="rt")
_yaml.default_flow_style = False
_yaml.indent(mapping=2, sequence=4, offset=2)
_yaml.preserve_quotes = True
# Pin block-style scalars for the policy text so multi-line prompts read clean
_yaml.width = 4096


def _policy_text_hash(text: str) -> str:
    """SHA-256 of the policy text (no surrounding whitespace), prefixed with algorithm."""
    canonical = text.strip().encode("utf-8")
    return "sha256:" + hashlib.sha256(canonical).hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _version_ref(iter_idx: int) -> str:
    """Standardized ref string: v000, v001, ..., v999."""
    if iter_idx < 0 or iter_idx > 999:
        raise ValueError(f"iter_idx out of supported range [0, 999]: {iter_idx}")
    return f"v{iter_idx:03d}"


class PromptRegistryError(RuntimeError):
    """Base class for registry-related failures."""


class HashMismatchError(PromptRegistryError):
    """A policy file's stored content_hash doesn't match its policy_text."""


class VersionExistsError(PromptRegistryError):
    """Attempted to write a version that already exists. Use a new iter_idx."""


class PromptRegistry:
    """Per-cell policy versioning.

    Construct once per cell with `PromptRegistry(run_dir)`. The registry
    owns `<run_dir>/policies/`, which `create_run_dir(...)` already created.

    Typical lifecycle:
        registry = PromptRegistry(run_dir)
        seed_ref = registry.write_seed(seed_yaml_path)        # → "v000"
        # ... optimizer loop ...
        new_ref = registry.write(
            policy_text=new_text,
            iter_idx=1,
            parent_ref=seed_ref,
            rationale=optimizer_out.rationale,
            optimizer_id="apo",
            optimizer_llm="gpt_oss_20b",
        )                                                     # → "v001"
        # Judge calls in iter 2 use registry.read_policy_text(new_ref)
    """

    def __init__(self, run_dir: Path):
        self.policies_dir = run_dir / "policies"
        if not self.policies_dir.exists():
            raise PromptRegistryError(
                f"policies/ subdir missing under {run_dir}. "
                f"Use policy_optim.runs.create_run_dir(...) to create the run."
            )

    # ----- Writers -----

    def write_seed(self, seed_yaml_path: Path) -> str:
        """Register a baseline seed YAML as v000.

        Reads `prompts/baselines/<judge>/seed_a.yaml`, extracts the
        `prompt.system` text, writes it as v000 with parent_ref=None and
        `seed_source` set to the baseline file's path.

        Returns the version_ref ("v000").
        """
        with open(seed_yaml_path, encoding="utf-8") as f:
            seed_doc = _yaml.load(f)
        try:
            policy_text = seed_doc["prompt"]["system"]
        except (KeyError, TypeError) as e:
            raise PromptRegistryError(
                f"Seed YAML {seed_yaml_path} missing prompt.system: {e}"
            ) from e

        return self._write_internal(
            policy_text=policy_text,
            iter_idx=0,
            parent_ref=None,
            rationale=None,
            optimizer_id="baseline",
            optimizer_llm="none",
            seed_source=str(seed_yaml_path),
        )

    def write(
        self,
        policy_text: str,
        iter_idx: int,
        parent_ref: str,
        rationale: str,
        optimizer_id: str,
        optimizer_llm: str,
    ) -> str:
        """Write a new (non-seed) policy version.

        Args:
            policy_text: the prompt text the judge will see as system message.
            iter_idx: ≥ 1 — must not collide with an existing version.
            parent_ref: which version this was derived from (see module docstring).
            rationale: OptimizerOutput.rationale (logged for forensics).
            optimizer_id: "opro" | "apo" | "textgrad" | "mipro_v2" | "gepa".
            optimizer_llm: e.g. "gpt_oss_20b" or "gpt_oss_120b".

        Returns:
            The new version_ref (e.g. "v003").

        Raises:
            VersionExistsError: if v{iter_idx} already exists.
            ValueError: for iter_idx out of range or iter_idx == 0 (use write_seed).
        """
        if iter_idx == 0:
            raise ValueError("iter_idx=0 reserved for seed; use write_seed(...)")
        return self._write_internal(
            policy_text=policy_text,
            iter_idx=iter_idx,
            parent_ref=parent_ref,
            rationale=rationale,
            optimizer_id=optimizer_id,
            optimizer_llm=optimizer_llm,
            seed_source=None,
        )

    def _write_internal(
        self,
        policy_text: str,
        iter_idx: int,
        parent_ref: str | None,
        rationale: str | None,
        optimizer_id: str,
        optimizer_llm: str,
        seed_source: str | None,
    ) -> str:
        version = _version_ref(iter_idx)
        path = self.policies_dir / f"{version}.yaml"
        if path.exists():
            raise VersionExistsError(
                f"Refusing to overwrite existing {path}. "
                f"Each iter_idx may only be written once per run."
            )

        doc = {
            "version": version,
            "content_hash": _policy_text_hash(policy_text),
            "iter_idx": iter_idx,
            "parent_ref": parent_ref,
            "seed_source": seed_source,
            "created_utc": _utc_now_iso(),
            "optimizer_id": optimizer_id,
            "optimizer_llm": optimizer_llm,
            "rationale": rationale,
            "policy_text": policy_text,
        }

        # Atomic write: .tmp then rename
        tmp_path = path.with_suffix(".yaml.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            _yaml.dump(doc, f)
        tmp_path.replace(path)
        return version

    # ----- Readers -----

    def read(self, version_ref: str) -> dict:
        """Load a policy file by version ref, verifying its content_hash.

        Raises:
            FileNotFoundError: if the ref doesn't exist.
            HashMismatchError: if stored content_hash disagrees with policy_text.
        """
        path = self.policies_dir / f"{version_ref}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"Policy {version_ref} not found at {path}")
        with open(path, encoding="utf-8") as f:
            doc = _yaml.load(f)
        # Convert ruamel.CommentedMap → plain dict for consumers
        doc = dict(doc)

        recomputed = _policy_text_hash(doc["policy_text"])
        if recomputed != doc["content_hash"]:
            raise HashMismatchError(
                f"Hash mismatch on {path}: stored={doc['content_hash']}, "
                f"recomputed={recomputed}. File may be corrupted or hand-edited."
            )
        return doc

    def read_policy_text(self, version_ref: str) -> str:
        """Shortcut for the common case of just wanting the prompt text."""
        return self.read(version_ref)["policy_text"]

    def list_versions(self) -> list[str]:
        """All registered versions in ascending order."""
        versions = []
        for p in self.policies_dir.glob("v*.yaml"):
            stem = p.stem  # "v003"
            if stem.startswith("v") and stem[1:].isdigit():
                versions.append(stem)
        return sorted(versions)

    def latest_version(self) -> str | None:
        """The most-recent version_ref, or None if the registry is empty."""
        versions = self.list_versions()
        return versions[-1] if versions else None
