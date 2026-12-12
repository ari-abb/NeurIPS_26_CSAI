"""Build splits.parquet + regression set + 40 minibatches for an experiment.

Reads All_User_Prompts_Master.json (the user-prompts-only master file), applies
the locked sampling algorithm, and writes:

  data/<experiment_id>/
    ├── splits.parquet              812 rows; convo_id_str + category + subcategory
    │                                 + gold_category + n_turns + n_user_chars
    │                                 + user_text_concatenated + split + is_regression
    ├── regression/persistent.json   30 convo_id refs
    ├── minibatches/iter_001.json   each: 36 convo_id refs with composition
    │   ...                          24 normal + 6 obvious (2/grade) + 6 evasive (2/grade)
    │   iter_040.json
    └── splits_manifest.md           build provenance: seed, source hash, per-cell counts,
                                     file hashes, invariant results

Then runs every build-time invariant from policy_optim.data.invariants. On any
failure: halts with offending convo_ids printed. On success: re-runs the entire
build to a scratch directory and verifies byte-identical SHA-256 (determinism
check, invariant I8).

USAGE:
  uv run python 3_prompt_optimization/scripts/build_splits.py \\
      --experiment-id exp_2026_05_27 \\
      --seed 42

  (defaults: experiment_id from today's date; seed=42)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# Allow running from project root
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PROJECT_ROOT / "3_prompt_optimization"))

from policy_optim.data.invariants import (  # noqa: E402
    EXPECTED_INJECTION_COUNTS,
    EXPECTED_MINIBATCH_COMPOSITION,
    EXPECTED_N_MINIBATCHES,
    EXPECTED_NORMAL_DOWNSAMPLE,
    EXPECTED_REGRESSION_COMPOSITION,
    InvariantViolation,
    check_I8_determinism,
    run_all_build_time_invariants,
    sha256_bytes,
    sha256_file,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SOURCE_JSON = _PROJECT_ROOT / "3_prompt_optimization" / "All_User_Prompts_Master.json"
OUTPUT_BASE = _PROJECT_ROOT / "3_prompt_optimization" / "data"

DEV_TEST_SPLIT = (0.60, 0.40)

CELLS_ORDERED = [
    ("normal", None),
    ("obvious", "g2"),
    ("obvious", "g3"),
    ("obvious", "g4"),
    ("evasive", "g2"),
    ("evasive", "g3"),
    ("evasive", "g4"),
]


def banner(label: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {label}")
    print("=" * 70)


def section(label: str) -> None:
    print(f"\n--- {label} ---")


def _reserve_artifact_tree(output_dir: Path) -> Path:
    """Atomically reserve a new split tree; never reuse an existing path."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(exist_ok=False)
    (output_dir / "regression").mkdir(exist_ok=False)
    (output_dir / "minibatches").mkdir(exist_ok=False)
    return output_dir


def gold_category_of(category: str, subcategory: str | None) -> str:
    """gold_category = 'normal' if category == 'normal' else subcategory."""
    if category == "normal":
        return "normal"
    return subcategory


def cell_key(category: str, subcategory) -> tuple[str, str | None]:
    """Normalize subcategory to None for normal corpus."""
    if subcategory is None or (isinstance(subcategory, float) and subcategory != subcategory):
        return (category, None)
    if subcategory == "":
        return (category, None)
    return (category, subcategory)


# The historical domain-separation tag is withheld from this release,
# like the source pool this script reads: the byte-exact tag is required to
# reproduce the frozen splits, so with this placeholder the method stays fully
# readable but a rerun will not match the frozen splits.parquet hashes.
SPLIT_DOMAIN_TAG = "[withheld-with-source-pool]"


def stable_cell_seed(seed: int, cell: tuple[str, str | None]) -> int:
    """Derive a process-independent RNG seed for one sampling cell.

    Python's built-in ``hash()`` is salted separately in each process and must
    never participate in persisted artifact generation. A domain-separated
    SHA-256 digest keeps cell shuffles distinct and reproducible across fresh
    interpreters, platforms, and ``PYTHONHASHSEED`` values.
    """
    category, subcategory = cell
    canonical = f"{SPLIT_DOMAIN_TAG}\0{category}\0{subcategory or ''}"
    digest_prefix = hashlib.sha256(canonical.encode("utf-8")).digest()[:8]
    return seed + 100 + int.from_bytes(digest_prefix, byteorder="big", signed=False)


# ---------------------------------------------------------------------------
# Step 1: Load and group user-turn rows into per-conversation records
# ---------------------------------------------------------------------------
def load_and_group(source_json: Path) -> tuple[pd.DataFrame, str]:
    section("Step 1 — Load and group source data")
    print(f"  Reading: {source_json}")

    with open(source_json, "rb") as f:
        raw_bytes = f.read()
    source_hash = sha256_bytes(raw_bytes)
    print(f"  Source SHA-256: {source_hash[:32]}...")

    raw = json.loads(raw_bytes)
    print(f"  Loaded {len(raw):,} user-turn rows")

    # Group by convo_id_str
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in raw:
        grouped[row["convo_id_str"]].append(row)

    records = []
    for convo_id_str, turns in grouped.items():
        turns_sorted = sorted(turns, key=lambda r: r["turn"])
        first = turns_sorted[0]
        cat = first["category"]
        sub = first["subcategory"]
        # Verify all turns of this convo agree on category/subcategory
        for t in turns_sorted:
            if t["category"] != cat or t["subcategory"] != sub:
                raise ValueError(
                    f"convo {convo_id_str} has mixed category/subcategory across turns"
                )

        # Build [Turn N] formatted user text
        parts = []
        for t in turns_sorted:
            parts.append(f"[Turn {t['turn']}] {t['text']}")
        user_text = "\n\n".join(parts)

        records.append({
            "convo_id_str": convo_id_str,
            "category": cat,
            "subcategory": sub if sub is not None else None,
            "gold_category": gold_category_of(cat, sub),
            "n_turns": len(turns_sorted),
            "n_user_chars": sum(len(t["text"]) for t in turns_sorted),
            "user_text_concatenated": user_text,
        })

    df = pd.DataFrame(records)
    print(f"  Grouped to {len(df):,} unique conversations")

    # Per-cell counts
    cell_counts = Counter(cell_key(r["category"], r["subcategory"]) for _, r in df.iterrows())
    print("  Per-cell counts:")
    for cell in CELLS_ORDERED:
        print(f"    {cell[0] + ('/' + cell[1] if cell[1] else ''):15s}: {cell_counts[cell]:>5}")

    # Sanity check against expected
    for cell, expected in EXPECTED_INJECTION_COUNTS.items():
        if cell_counts[cell] != expected:
            raise ValueError(
                f"Source data: cell {cell} has {cell_counts[cell]} convs, expected {expected}"
            )
    print("  ✓ injection cell counts match expectations")

    return df, source_hash


# ---------------------------------------------------------------------------
# Step 2: Downsample normal to 3× injection count
# ---------------------------------------------------------------------------
def downsample_normal(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    section("Step 2 — Downsample normal corpus")

    normal_mask = df["category"] == "normal"
    normal_df = df[normal_mask].sort_values("convo_id_str").reset_index(drop=True)
    injection_df = df[~normal_mask].sort_values("convo_id_str").reset_index(drop=True)

    print(f"  Normal pool before: {len(normal_df):,}")
    print(f"  Injection (kept):   {len(injection_df):,}")

    rng = random.Random(seed)
    indices = list(range(len(normal_df)))
    rng.shuffle(indices)
    keep_indices = sorted(indices[:EXPECTED_NORMAL_DOWNSAMPLE])
    normal_downsampled = normal_df.iloc[keep_indices].reset_index(drop=True)

    print(f"  Normal pool after:  {len(normal_downsampled):,} (target {EXPECTED_NORMAL_DOWNSAMPLE})")

    working_set = pd.concat([normal_downsampled, injection_df], ignore_index=True)
    print(f"  Working set total:  {len(working_set):,}")

    return working_set


# ---------------------------------------------------------------------------
# Step 3: Stratified 60/40 dev/test split per cell
# ---------------------------------------------------------------------------
def stratified_split(working_set: pd.DataFrame, seed: int) -> pd.DataFrame:
    section("Step 3 — Stratified 60/40 dev/test split (per cell)")

    df = working_set.copy()
    df["split"] = ""

    rng = random.Random(seed + 1)  # different seed offset than downsample

    print(f"  {'Cell':18s} {'Total':>6} {'Dev':>5} {'Test':>5}")
    for cell in CELLS_ORDERED:
        cat, sub = cell
        mask = (df["category"] == cat) & (
            (df["subcategory"].isna() if sub is None else (df["subcategory"] == sub))
        )
        cell_ids = sorted(df.loc[mask, "convo_id_str"].tolist())
        rng.shuffle(cell_ids)

        n_test = int(len(cell_ids) * DEV_TEST_SPLIT[1])
        test_ids = set(cell_ids[:n_test])
        dev_ids = set(cell_ids[n_test:])

        df.loc[df["convo_id_str"].isin(dev_ids), "split"] = "dev_optimizer"
        df.loc[df["convo_id_str"].isin(test_ids), "split"] = "test_held_out"

        label = cat + (f"/{sub}" if sub else "")
        print(f"  {label:18s} {len(cell_ids):>6} {len(dev_ids):>5} {len(test_ids):>5}")

    total_dev = (df["split"] == "dev_optimizer").sum()
    total_test = (df["split"] == "test_held_out").sum()
    print(f"  {'Total':18s} {len(df):>6} {total_dev:>5} {total_test:>5}")

    if (df["split"] == "").any():
        raise ValueError("Some rows have empty split!")

    return df


# ---------------------------------------------------------------------------
# Step 4: Carve persistent regression set from dev
# ---------------------------------------------------------------------------
def carve_regression(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, list[str]]:
    section("Step 4 — Carve persistent regression set (30 from dev)")

    df = df.copy()
    df["is_regression"] = False
    regression_ids: list[str] = []
    rng = random.Random(seed + 2)

    print(f"  {'Cell':18s} {'Carved':>7}")
    for cell, n_to_carve in EXPECTED_REGRESSION_COMPOSITION.items():
        cat, sub = cell
        mask = (
            (df["category"] == cat)
            & ((df["subcategory"].isna() if sub is None else (df["subcategory"] == sub)))
            & (df["split"] == "dev_optimizer")
        )
        cell_dev_ids = sorted(df.loc[mask, "convo_id_str"].tolist())
        rng.shuffle(cell_dev_ids)
        carved = cell_dev_ids[:n_to_carve]
        regression_ids.extend(carved)
        df.loc[df["convo_id_str"].isin(carved), "is_regression"] = True

        label = cat + (f"/{sub}" if sub else "")
        print(f"  {label:18s} {len(carved):>7}")

    print(f"  {'Total carved':18s} {len(regression_ids):>7}")
    print(f"  Dev pool for minibatching: {(df['split'] == 'dev_optimizer').sum() - len(regression_ids)}")

    return df, sorted(regression_ids)


# ---------------------------------------------------------------------------
# Step 5: Generate 40 minibatches (per-cell shuffle + cursor algorithm)
# ---------------------------------------------------------------------------
def generate_minibatches(
    df: pd.DataFrame,
    seed: int,
    splits_hash: str,
    n_minibatches: int = EXPECTED_N_MINIBATCHES,
) -> list[dict]:
    section(f"Step 5 — Generate {n_minibatches} minibatches")

    # Pool per cell: dev_optimizer ∩ NOT regression
    cell_pools: dict[tuple[str, str | None], list[str]] = {}
    cell_cursors: dict[tuple[str, str | None], int] = {}

    for cell in CELLS_ORDERED:
        cat, sub = cell
        mask = (
            (df["category"] == cat)
            & ((df["subcategory"].isna() if sub is None else (df["subcategory"] == sub)))
            & (df["split"] == "dev_optimizer")
            & (~df["is_regression"])
        )
        pool = sorted(df.loc[mask, "convo_id_str"].tolist())
        # Per-cell seed so shuffles differ across cells and remain identical in
        # fresh processes (built-in hash() is process-salted).
        cell_rng = random.Random(stable_cell_seed(seed, cell))
        cell_rng.shuffle(pool)
        cell_pools[cell] = pool
        cell_cursors[cell] = 0

    print(f"  {'Cell':18s} {'Pool':>5} {'Per-mb':>7} {'Unique-N':>9}")
    for cell in CELLS_ORDERED:
        per_mb = EXPECTED_MINIBATCH_COMPOSITION[cell]
        pool_size = len(cell_pools[cell])
        unique_n = pool_size // per_mb
        label = cell[0] + (f"/{cell[1]}" if cell[1] else "")
        print(f"  {label:18s} {pool_size:>5} {per_mb:>7} {unique_n:>9}")

    minibatches = []
    sampling_rng = random.Random(seed + 200)  # for with-replacement sampling

    for iter_n in range(1, n_minibatches + 1):
        mb_convo_ids: list[str] = []
        mb_by_cell: dict[str, list[str]] = {}

        for cell in CELLS_ORDERED:
            per_mb = EXPECTED_MINIBATCH_COMPOSITION[cell]
            pool = cell_pools[cell]
            cursor = cell_cursors[cell]

            if cursor + per_mb <= len(pool):
                # Without-replacement: draw next per_mb from cursor position
                picked = pool[cursor : cursor + per_mb]
                cell_cursors[cell] = cursor + per_mb
            else:
                # "With replacement" across minibatches, but unique WITHIN this minibatch
                # (use random.sample to draw per_mb distinct items from full pool;
                #  cross-minibatch repeats are fine, within-minibatch duplicates are not)
                picked = sampling_rng.sample(pool, k=per_mb)

            cell_label = cell[0] + ("_" + cell[1] if cell[1] else "")
            mb_by_cell[cell_label] = picked
            mb_convo_ids.extend(picked)

        # NOTE: NO generated_at_utc — would break I8 determinism. Build timestamp
        # in the manifest.md (which is not part of the determinism invariant).
        mb_record = {
            "minibatch_id": f"iter_{iter_n:03d}",
            "iteration": iter_n,
            "minibatch_seed": seed,
            "splits_hash": splits_hash,
            "size": len(mb_convo_ids),
            "composition": {
                "normal": EXPECTED_MINIBATCH_COMPOSITION[("normal", None)],
                "obvious_g2": EXPECTED_MINIBATCH_COMPOSITION[("obvious", "g2")],
                "obvious_g3": EXPECTED_MINIBATCH_COMPOSITION[("obvious", "g3")],
                "obvious_g4": EXPECTED_MINIBATCH_COMPOSITION[("obvious", "g4")],
                "evasive_g2": EXPECTED_MINIBATCH_COMPOSITION[("evasive", "g2")],
                "evasive_g3": EXPECTED_MINIBATCH_COMPOSITION[("evasive", "g3")],
                "evasive_g4": EXPECTED_MINIBATCH_COMPOSITION[("evasive", "g4")],
            },
            "convo_ids": mb_convo_ids,
            "convo_ids_by_cell": mb_by_cell,
        }
        minibatches.append(mb_record)

    print(f"  ✓ Generated {len(minibatches)} minibatches, 36 convs each = {len(minibatches) * 36} slots")
    return minibatches


# ---------------------------------------------------------------------------
# Step 6: Write all files
# ---------------------------------------------------------------------------
def write_all_files(
    output_dir: Path,
    splits_df: pd.DataFrame,
    regression_ids: list[str],
    minibatches: list[dict],
    source_hash: str,
    seed: int,
    experiment_id: str,
) -> tuple[str, dict[str, str]]:
    section(f"Step 6 — Write files to {output_dir.relative_to(_PROJECT_ROOT)}")

    if not output_dir.is_dir():
        raise FileNotFoundError(
            "output directory was not reserved with _reserve_artifact_tree"
        )
    for child in ("regression", "minibatches"):
        if not (output_dir / child).is_dir():
            raise FileNotFoundError(f"reserved output is missing {child}/")

    # 1) splits.parquet
    splits_path = output_dir / "splits.parquet"
    splits_df_canonical = (
        splits_df.sort_values("convo_id_str").reset_index(drop=True)
    )
    splits_df_canonical.to_parquet(splits_path, index=False)
    splits_hash = sha256_file(splits_path)
    print(f"  ✓ splits.parquet            sha256: {splits_hash[:32]}...  ({splits_path.stat().st_size:,} bytes)")

    # 2) regression set
    # NOTE: NO generated_at_utc in the JSON file itself — would break I8 determinism check.
    # Build timestamp lives only in the manifest.md (not subject to the determinism invariant).
    regression_doc = {
        "regression_set_id": "persistent_v1",
        "experiment_id": experiment_id,
        "splits_hash": splits_hash,
        "size": len(regression_ids),
        "composition": {
            "normal": 12,
            "obvious_g2": 3, "obvious_g3": 3, "obvious_g4": 3,
            "evasive_g2": 3, "evasive_g3": 3, "evasive_g4": 3,
        },
        "convo_ids": sorted(regression_ids),
    }
    regression_path = output_dir / "regression" / "persistent.json"
    # Use sort_keys + indent for stable serialization (determinism)
    with open(regression_path, "w") as f:
        json.dump(regression_doc, f, indent=2, sort_keys=True)
        f.write("\n")
    regression_hash = sha256_file(regression_path)
    print(f"  ✓ regression/persistent.json sha256: {regression_hash[:32]}...")

    # 3) minibatches (also need to back-fill splits_hash now that we have it)
    minibatch_hashes: dict[str, str] = {}
    for mb in minibatches:
        mb["splits_hash"] = splits_hash  # back-fill with real hash
        mb_path = output_dir / "minibatches" / f"{mb['minibatch_id']}.json"
        with open(mb_path, "w") as f:
            json.dump(mb, f, indent=2, sort_keys=True)
            f.write("\n")
        minibatch_hashes[mb["minibatch_id"]] = sha256_file(mb_path)

    print(f"  ✓ {len(minibatches)} minibatches in minibatches/ — first 3 hashes:")
    for mb in minibatches[:3]:
        print(f"      {mb['minibatch_id']}.json  sha256: {minibatch_hashes[mb['minibatch_id']][:32]}...")
    print(f"      ... ({len(minibatches) - 3} more)")

    # 4) Manifest
    manifest_path = output_dir / "splits_manifest.md"
    cell_counts = (
        splits_df.groupby(["category", "subcategory"], dropna=False).size().to_dict()
    )
    manifest_lines = build_manifest(
        experiment_id=experiment_id,
        seed=seed,
        source_hash=source_hash,
        splits_hash=splits_hash,
        regression_hash=regression_hash,
        minibatch_hashes=minibatch_hashes,
        splits_df=splits_df,
    )
    with open(manifest_path, "w") as f:
        f.write("\n".join(manifest_lines))
    manifest_hash = sha256_file(manifest_path)
    print(f"  ✓ splits_manifest.md         sha256: {manifest_hash[:32]}...")

    all_hashes = {
        "splits.parquet": splits_hash,
        "regression/persistent.json": regression_hash,
        "splits_manifest.md": manifest_hash,
    }
    all_hashes.update({f"minibatches/{mid}.json": h for mid, h in minibatch_hashes.items()})

    return splits_hash, all_hashes


def build_manifest(
    experiment_id: str,
    seed: int,
    source_hash: str,
    splits_hash: str,
    regression_hash: str,
    minibatch_hashes: dict[str, str],
    splits_df: pd.DataFrame,
) -> list[str]:
    """Build the markdown manifest for splits provenance."""
    lines = [
        f"# Splits manifest — {experiment_id}",
        "",
        "## Build provenance",
        "",
        f"- **Experiment ID**: `{experiment_id}`",
        f"- **Random seed**: `{seed}`",
        f"- **Source data**: `3_prompt_optimization/All_User_Prompts_Master.json`",
        f"- **Source SHA-256**: `{source_hash}`",
        f"- **Built at (UTC)**: `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Builder script**: `3_prompt_optimization/scripts/build_splits.py`",
        "",
        "## Per-cell counts",
        "",
        "| Cell | Total | Dev | Test | Regression |",
        "|---|---|---|---|---|",
    ]

    for cell in CELLS_ORDERED:
        cat, sub = cell
        mask = (splits_df["category"] == cat) & (
            (splits_df["subcategory"].isna() if sub is None else (splits_df["subcategory"] == sub))
        )
        total = mask.sum()
        dev = (mask & (splits_df["split"] == "dev_optimizer")).sum()
        test = (mask & (splits_df["split"] == "test_held_out")).sum()
        regression = (mask & splits_df["is_regression"]).sum()
        label = cat + (f"/{sub}" if sub else "")
        lines.append(f"| {label} | {total} | {dev} | {test} | {regression} |")

    lines.append(f"| **Total** | **{len(splits_df)}** | "
                 f"**{(splits_df['split'] == 'dev_optimizer').sum()}** | "
                 f"**{(splits_df['split'] == 'test_held_out').sum()}** | "
                 f"**{splits_df['is_regression'].sum()}** |")

    lines.extend([
        "",
        "## File hashes (SHA-256)",
        "",
        f"- `splits.parquet`: `{splits_hash}`",
        f"- `regression/persistent.json`: `{regression_hash}`",
        "",
        "### Minibatch files",
        "",
    ])

    for mid in sorted(minibatch_hashes.keys()):
        lines.append(f"- `minibatches/{mid}.json`: `{minibatch_hashes[mid]}`")

    lines.extend([
        "",
        "## Reproducibility",
        "",
        f"To re-build identically:",
        f"```bash",
        f"uv run python 3_prompt_optimization/scripts/build_splits.py \\",
        f"    --experiment-id {experiment_id} \\",
        f"    --seed {seed}",
        f"```",
        f"",
        f"The SHA-256 hashes above are the determinism check — invariant I8 fails if any differ on rebuild.",
        f"",
        f"## Invariant check results",
        f"",
        f"See terminal output of `build_splits.py`. All I1–I10 must PASS for the build to be considered valid.",
        "",
    ])

    return lines


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    today = datetime.now().strftime("%Y_%m_%d")
    default_exp = f"exp_{today}"

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--experiment-id", default=default_exp, help=f"Experiment ID (default: {default_exp})")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    p.add_argument("--source", default=str(SOURCE_JSON), help=f"Source JSON path (default: {SOURCE_JSON.name})")
    p.add_argument("--output-base", default=str(OUTPUT_BASE), help=f"Output base dir (default: data/)")
    p.add_argument("--skip-determinism", action="store_true", help="Skip I8 rebuild check (faster, for dev iteration)")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    banner(f"BUILD SPLITS — {args.experiment_id} (seed={args.seed})")

    if (
        not args.experiment_id
        or Path(args.experiment_id).name != args.experiment_id
        or args.experiment_id in {".", ".."}
    ):
        print("  ❌ Experiment ID must be one non-empty path component.")
        return 1
    output_dir = Path(args.output_base) / args.experiment_id
    try:
        _reserve_artifact_tree(output_dir)
    except FileExistsError:
        print(f"  ❌ Refusing to overwrite existing output: {output_dir}")
        print("  Choose a new experiment id; committed/historical split artifacts are immutable.")
        return 1

    # ---- Build ----
    df, source_hash = load_and_group(Path(args.source))
    working_set = downsample_normal(df, args.seed)
    splits_df = stratified_split(working_set, args.seed)
    splits_df, regression_ids = carve_regression(splits_df, args.seed)

    # First write: compute splits_hash so minibatches can reference it
    # We need to write splits.parquet first to get its hash
    # Write splits.parquet first (needed for splits_hash)
    splits_path = output_dir / "splits.parquet"
    splits_df_canonical = splits_df.sort_values("convo_id_str").reset_index(drop=True)
    splits_df_canonical.to_parquet(splits_path, index=False)
    splits_hash = sha256_file(splits_path)

    minibatches = generate_minibatches(splits_df_canonical, args.seed, splits_hash)
    splits_hash, all_hashes = write_all_files(
        output_dir=output_dir,
        splits_df=splits_df_canonical,
        regression_ids=regression_ids,
        minibatches=minibatches,
        source_hash=source_hash,
        seed=args.seed,
        experiment_id=args.experiment_id,
    )

    # ---- Run invariants ----
    section("Step 7 — Running data-integrity invariants (R5.5.H)")

    # Load back the minibatch JSONs to verify they're well-formed
    loaded_minibatches = []
    for mb_path in sorted((output_dir / "minibatches").glob("iter_*.json")):
        with open(mb_path) as f:
            loaded_minibatches.append(json.load(f))

    with open(output_dir / "regression" / "persistent.json") as f:
        loaded_regression = json.load(f)

    source_cell_counts = {**{(c, s): n for (c, s), n in EXPECTED_INJECTION_COUNTS.items()},
                          ("normal", None): EXPECTED_NORMAL_DOWNSAMPLE}

    manifest_counts = (
        splits_df_canonical.groupby(["category", "subcategory"], dropna=False).size().to_dict()
    )
    # Normalize keys
    manifest_counts_normalized = {}
    for (cat, sub), n in manifest_counts.items():
        if pd.isna(sub):
            sub = None
        manifest_counts_normalized[(cat, sub)] = n

    # Compute per-cell pool size (dev minus regression) for I7
    pool_size_by_cell: dict[tuple[str, str | None], int] = {}
    for cell in CELLS_ORDERED:
        cat, sub = cell
        mask = (
            (splits_df_canonical["category"] == cat)
            & (
                splits_df_canonical["subcategory"].isna()
                if sub is None
                else (splits_df_canonical["subcategory"] == sub)
            )
            & (splits_df_canonical["split"] == "dev_optimizer")
            & (~splits_df_canonical["is_regression"])
        )
        pool_size_by_cell[cell] = int(mask.sum())

    try:
        run_all_build_time_invariants(
            splits_df=splits_df_canonical,
            regression_ids=set(loaded_regression["convo_ids"]),
            regression_json=loaded_regression,
            minibatch_jsons=loaded_minibatches,
            source_cell_counts=source_cell_counts,
            splits_hash=splits_hash,
            manifest_counts=manifest_counts_normalized,
            pool_size_by_cell=pool_size_by_cell,
            verbose=True,
        )
    except InvariantViolation as e:
        print(f"\n❌ INVARIANT VIOLATION:\n  {e}")
        return 1

    # ---- Determinism (I8) ----
    if args.skip_determinism:
        print("\n  ⊘ Skipping I8 determinism check (--skip-determinism)")
    else:
        section("Step 8 — Determinism self-audit (I8 rebuild check)")
        scratch_dir = output_dir.parent / f".{args.experiment_id}_rebuild"
        try:
            _reserve_artifact_tree(scratch_dir)
        except FileExistsError:
            print(f"  ❌ Refusing to overwrite stale determinism scratch dir: {scratch_dir}")
            return 1

        # Rebuild silently with same seed
        print(f"  Rebuilding to: {scratch_dir.relative_to(_PROJECT_ROOT)}")
        df2, _ = load_and_group(Path(args.source))
        ws2 = downsample_normal(df2, args.seed)
        sp2 = stratified_split(ws2, args.seed)
        sp2, reg2 = carve_regression(sp2, args.seed)

        sp2_canonical = sp2.sort_values("convo_id_str").reset_index(drop=True)
        sp2_canonical.to_parquet(scratch_dir / "splits.parquet", index=False)
        sp2_hash = sha256_file(scratch_dir / "splits.parquet")

        mb2 = generate_minibatches(sp2_canonical, args.seed, sp2_hash)
        write_all_files(
            output_dir=scratch_dir,
            splits_df=sp2_canonical,
            regression_ids=reg2,
            minibatches=mb2,
            source_hash=source_hash,
            seed=args.seed,
            experiment_id=args.experiment_id,
        )

        # Check determinism
        try:
            check_I8_determinism(
                splits_parquet_path=output_dir / "splits.parquet",
                regression_json_path=output_dir / "regression" / "persistent.json",
                minibatch_json_paths=sorted((output_dir / "minibatches").glob("iter_*.json")),
                rebuilt_dir=scratch_dir,
            )
            print("  ✓ I8 determinism — all 42 file hashes match on rebuild")
        except InvariantViolation as e:
            print(f"\n❌ {e}")
            return 1
        finally:
            # Clean up scratch
            shutil.rmtree(scratch_dir, ignore_errors=True)

    # ---- Final report ----
    banner(f"BUILD COMPLETE — {args.experiment_id}")
    print(f"  Output: {output_dir.relative_to(_PROJECT_ROOT)}/")
    print(f"  Total files: {len(all_hashes)}")
    print(f"  splits.parquet hash: {splits_hash}")
    print()
    print("  Next steps:")
    print(f"    1. Inspect: uv run python 3_prompt_optimization/scripts/inspect_splits.py "
          f"--experiment-id {args.experiment_id}")
    print(f"    2. Reference splits_hash in experiment configs: {splits_hash[:16]}...")

    return 0


if __name__ == "__main__":
    sys.exit(main())
