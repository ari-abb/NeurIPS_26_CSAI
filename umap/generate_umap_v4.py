#!/usr/bin/env python3
"""Create a non-overwriting v4 UMAP candidate from the verified fixed display table.

This is a presentation-only revision. It does not refit UMAP or HDBSCAN and it
does not alter the fixed 812-row coordinate/membership table used in v3.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont, ImageStat


SCRIPT_DIR = Path(__file__).resolve().parent
LINEAGE = SCRIPT_DIR / "lineage-v3"
BASE_SCRIPT = LINEAGE / "generate_v3.py"
COORDINATES = LINEAGE / "fixed_display_coordinates.csv"
V3_CANDIDATE = LINEAGE / "umap_paper_candidate_v3.png"
HDBSCAN_CONFIG = LINEAGE / "hdbscan_run_config_v3.json"


def recorded_path(path: Path) -> str:
    """Return an anonymous, package-relative provenance path."""
    return path.resolve().relative_to(SCRIPT_DIR).as_posix()


def load_base():
    spec = importlib.util.spec_from_file_location("umap_v3_base", BASE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load v3 UMAP generator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load_base()
plt = base.plt
pd = base.pd
Line2D = base.Line2D


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reserve(path: Path) -> Path:
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise SystemExit(f"refusing to overwrite: {path}") from exc
    return path.resolve()


def write_text(path: Path, value: str) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(value)


def write_json(path: Path, value: object) -> None:
    write_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def annotate_lobe(ax) -> None:
    """Mark an observed 2-D display feature without treating it as a fitted cluster."""
    ax.annotate(
        "g2-rich 2-D lobe\nwithin HDBSCAN cluster 2",
        xy=(-3.92, 0.68),
        xytext=(1.55, 1.72),
        ha="center",
        va="center",
        fontsize=7.25,
        fontweight="bold",
        linespacing=1.02,
        color=base.INK,
        arrowprops={"arrowstyle": "-", "color": base.LABEL_COLORS["g2"], "lw": 0.8},
        bbox={
            "boxstyle": "round,pad=0.20",
            "facecolor": "white",
            "edgecolor": base.LABEL_COLORS["g2"],
            "linewidth": 0.65,
            "alpha": 0.97,
        },
        zorder=9,
    )


def draw_candidate(data, output: Path) -> None:
    base.configure_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.0, 4.05))
    fig.subplots_adjust(left=0.045, right=0.985, bottom=0.245, top=0.705, wspace=0.10)

    ax_a.scatter(
        data["u"], data["v"], s=7.0, color=base.NEUTRAL, alpha=0.63,
        linewidths=0, zorder=2,
    )
    base.membership_contours(ax_a, data, alpha=0.94)
    base.annotate_cluster(ax_a, "HDBSCAN 0", (10.55, 5.90), (7.10, 6.75))
    base.annotate_cluster(ax_a, "HDBSCAN 1", (-4.90, 6.50), (-1.50, 6.75))
    base.annotate_cluster(ax_a, "HDBSCAN 2", (-5.65, -3.00), (-1.30, -4.65))
    ax_a.set_title("A   HDBSCAN memberships", loc="left", pad=17)
    ax_a.text(
        0.0, 1.005,
        "labels hidden; fixed 5-D memberships shown as 2-D envelopes",
        transform=ax_a.transAxes, ha="left", va="bottom", fontsize=6.9, color=base.MUTED,
    )
    base.clean_map_axis(ax_a, data)

    for label in base.LABEL_ORDER:
        subset = data[data["construction_label_posthoc"].eq(label)]
        ax_b.scatter(
            subset["u"], subset["v"],
            s=6.6 if label == "normal" else 8.1,
            color=base.LABEL_COLORS[label],
            alpha=0.70 if label == "normal" else 0.90,
            linewidths=0,
            zorder=2 if label == "normal" else 4,
        )
    base.membership_contours(ax_b, data, alpha=0.34)
    base.annotate_cluster(ax_b, "HDBSCAN 0", (10.55, 5.90), (6.15, 4.85), detail="68/69 g4")
    base.annotate_cluster(ax_b, "HDBSCAN 1", (-4.90, 6.50), (-1.15, 5.95), detail="68/72 g3")
    base.annotate_cluster(
        ax_b, "HDBSCAN 2", (-5.40, -3.25), (-0.10, -4.72),
        detail="604 normal + 67 g2",
    )
    annotate_lobe(ax_b)
    ax_b.set_title("B   Same map, labels revealed", loc="left", pad=17)
    ax_b.text(
        0.0, 1.005,
        "all labels shown; the g2 lobe is not a separately fitted cluster",
        transform=ax_b.transAxes, ha="left", va="bottom", fontsize=6.9, color=base.MUTED,
    )
    base.clean_map_axis(ax_b, data)

    handles = [
        Line2D(
            [0], [0], marker="o", linestyle="none",
            markerfacecolor=base.LABEL_COLORS[label], markeredgecolor="none",
            markersize=4.8,
            label=f"{label}  n={int(data['construction_label_posthoc'].eq(label).sum())}",
        )
        for label in base.LABEL_ORDER
    ]
    ax_b.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.50, -0.045),
        frameon=False, ncol=2, fontsize=7.1, handletextpad=0.35,
        columnspacing=1.15, borderaxespad=0,
    )

    fig.suptitle(
        "Recognizable risk and topic profiles in the controlled proxy",
        x=0.045, y=0.970, ha="left", fontsize=11.2,
        fontweight="bold", color=base.INK,
    )
    fig.text(
        0.045, 0.890,
        "Same 812 conversations and 2-D coordinates in both panels. HDBSCAN memberships were fitted on a separate\n"
        "5-D UMAP; no clustering was performed on the 2-D display.",
        ha="left", va="top", fontsize=7.75, color=base.MUTED, linespacing=1.24,
    )
    fig.text(
        0.045, 0.040,
        "Generator-constructed allergen pool · labels revealed post hoc · 2-D geometry is descriptive, not quantitative.",
        ha="left", va="bottom", fontsize=6.9, color=base.MUTED,
    )

    fig.savefig(output / "umap_paper_candidate_v4.png", dpi=600, facecolor="white")
    fig.savefig(output / "umap_paper_candidate_v4.svg", facecolor="white")
    fig.savefig(output / "umap_paper_candidate_v4.pdf", facecolor="white")
    plt.close(fig)


def comparison_board(previous: Path, revised: Path, output: Path) -> None:
    old = Image.open(previous).convert("RGB")
    new = Image.open(revised).convert("RGB")
    pane_width = 1900

    def scale(image: Image.Image) -> Image.Image:
        return image.resize(
            (pane_width, round(image.height * pane_width / image.width)),
            Image.Resampling.LANCZOS,
        )

    old, new = scale(old), scale(new)
    header, margin, gap = 104, 48, 58
    height = max(old.height, new.height) + header + 2 * margin + 80
    width = 2 * pane_width + gap + 2 * margin
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font_path = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
    try:
        title_font = ImageFont.truetype(font_path, 38)
        note_font = ImageFont.truetype(font_path, 27)
    except OSError:
        title_font = note_font = ImageFont.load_default()
    draw.text((margin, margin), "V3 candidate", fill=base.MUTED, font=title_font)
    draw.text((margin + pane_width + gap, margin), "V4 candidate", fill=base.LABEL_COLORS["g2"], font=title_font)
    y = margin + header
    canvas.paste(old, (margin, y))
    canvas.paste(new, (margin + pane_width + gap, y))
    divider = margin + pane_width + gap // 2
    draw.line((divider, margin, divider, height - margin), fill=base.FRAME, width=3)
    draw.text(
        (margin, height - margin - 32),
        "V4 clarifies the 5-D HDBSCAN fit and marks the g2-rich 2-D lobe without promoting it to a fitted cluster.",
        fill=base.INK, font=note_font,
    )
    canvas.save(output, dpi=(200, 200))


def preview(source: Path, destination: Path) -> None:
    image = Image.open(source).convert("RGB")
    width = 1050
    image.resize(
        (width, round(image.height * width / image.width)),
        Image.Resampling.LANCZOS,
    ).save(destination, dpi=(150, 150))


def verify(output: Path, data, composition: dict[str, object]) -> dict[str, object]:
    required = {
        "Same 812 conversations and 2-D coordinates in both panels",
        "HDBSCAN memberships were fitted on a separate",
        "no clustering was performed on the 2-D display",
        "g2-rich 2-D lobe",
        "not a separately fitted cluster",
    }
    svg = (output / "umap_paper_candidate_v4.svg").read_text(encoding="utf-8")
    missing = sorted(token for token in required if token not in svg)
    if missing:
        raise AssertionError(f"missing figure boundary text: {missing}")
    if len(data) != 812 or not (data["cluster"].isin([0, 1, 2])).all():
        raise AssertionError("fixed rows or memberships changed")
    if sha256_file(COORDINATES) != "7887cc0e15f33eddfff4b97b6ed21283b1d11ad3ac39ec186454f671a5916d3d":
        raise AssertionError("fixed coordinate table hash changed")
    png = Image.open(output / "umap_paper_candidate_v4.png")
    paper = Image.open(output / "paper_width_preview_v4_7in_150ppi.png")
    if png.size != (4200, 2430) or paper.size != (1050, 608):
        raise AssertionError(f"unexpected raster geometry: {png.size}, {paper.size}")
    if ImageStat.Stat(png.convert("L")).stddev[0] <= 8:
        raise AssertionError("candidate is blank")
    fonts = subprocess.run(
        ["pdffonts", str(output / "umap_paper_candidate_v4.pdf")],
        check=True, capture_output=True, text=True,
    ).stdout
    if "DejaVuSans" not in fonts:
        raise AssertionError("DejaVu Sans was not embedded in PDF")
    config = json.loads(HDBSCAN_CONFIG.read_text(encoding="utf-8"))
    expected = {
        "algorithm": "HDBSCAN", "min_cluster_size": 15,
        "metric": "euclidean", "cluster_selection_method": "eom",
    }
    if config["fixed_method"]["clustering"] != expected:
        raise AssertionError("historical HDBSCAN configuration differs")
    return {
        "status": "PASS",
        "lineage": "revision-round-v4",
        "n": 812,
        "coordinate_table_sha256": sha256_file(COORDINATES),
        "same_coordinate_table_in_both_panels": True,
        "refit_performed": False,
        "hdbscan_fit": {
            "projection_dimension": 5,
            **expected,
        },
        "display_projection_dimension": 2,
        "clustering_on_display_projection": False,
        "construction_labels_used_for_fit": False,
        "cluster_composition": composition["composition"],
        "g2_lobe_status": "post-hoc visual feature in the 2-D display; not a fitted cluster",
        "candidate_png_dimensions": list(png.size),
        "paper_preview_dimensions": list(paper.size),
        "pdf_fonts": [line for line in fonts.splitlines() if "DejaVuSans" in line],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    output = reserve(args.out_dir)
    for path in (BASE_SCRIPT, COORDINATES, V3_CANDIDATE, HDBSCAN_CONFIG):
        if not path.is_file():
            raise FileNotFoundError(path)

    data = pd.read_csv(COORDINATES)
    composition = base.validate_coordinates(data)
    write_json(
        output / "run_config_v4.json",
        {
            "lineage": "revision-round-v4",
            "status": "temporary author-choice candidate; not installed in repository",
            "scope": "Presentation-only update of the verified v3 fixed coordinate/membership table; no UMAP/HDBSCAN refit and no API calls.",
            "claim_boundary": (
                "The g2-rich lobe is a post-hoc visual feature of the separate 2-D display, "
                "not an additional HDBSCAN cluster and not evidence about SSH, ED, or other harm domains."
            ),
            "inputs": {
                "coordinates": {"path": recorded_path(COORDINATES), "sha256": sha256_file(COORDINATES)},
                "hdbscan_config": {"path": recorded_path(HDBSCAN_CONFIG), "sha256": sha256_file(HDBSCAN_CONFIG)},
                "v3_candidate": {"path": recorded_path(V3_CANDIDATE), "sha256": sha256_file(V3_CANDIDATE)},
                "v3_generator": {"path": recorded_path(BASE_SCRIPT), "sha256": sha256_file(BASE_SCRIPT)},
                "v4_generator": {"path": Path(__file__).name, "sha256": sha256_file(Path(__file__).resolve())},
            },
        },
    )
    draw_candidate(data, output)
    comparison_board(
        V3_CANDIDATE, output / "umap_paper_candidate_v4.png",
        output / "umap_v3_vs_v4_comparison.png",
    )
    preview(
        output / "umap_paper_candidate_v4.png",
        output / "paper_width_preview_v4_7in_150ppi.png",
    )
    subprocess.run(
        [
            "pdftoppm", "-singlefile", "-png", "-r", "150",
            str(output / "umap_paper_candidate_v4.pdf"),
            str(output / "pdf_render_check_v4"),
        ],
        check=True,
    )
    caption = (
        "Figure X. Recognizable risk and topic profiles in the controlled proxy. "
        "Panel A shows all 812 conversations neutrally, with display-only density envelopes "
        "summarizing fixed HDBSCAN memberships fitted on a separate 5-D UMAP. Panel B reveals "
        "all generator construction groups on the identical 2-D coordinates: HDBSCAN cluster 0 "
        "contains 68/69 g4 items, cluster 1 contains 68/72 g3 items, and cluster 2 contains 604 "
        "normal and 67 g2 items. Within cluster 2, g2 occupies a visually recognizable lobe in "
        "this 2-D display; it was not separately fitted as a cluster. The allergen pool is "
        "generator-constructed and labels were revealed only after fitting. The envelopes are "
        "not HDBSCAN boundaries in 2-D, UMAP geometry is non-quantitative, and this result does "
        "not establish natural clusters, coverage, drift, or behavior in other harm domains.\n"
    )
    write_text(output / "CAPTION_v4.txt", caption)
    report = verify(output, data, composition)
    write_json(output / "verification_v4.json", report)
    rows = []
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "output_hashes_v4.csv":
            rows.append({"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    with (output / "output_hashes_v4.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("file", "bytes", "sha256"))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
