"""Create Circos-style ECoG Green-response connectograms.

The design follows the Circos ideogram/link/histogram-track grammar, but uses
Matplotlib so the figure is reproducible without a Perl Circos installation.
Each electrode is an ideogram node, exact cortical areas share a color, and
functionally related areas are enclosed by a group arc immediately outside the
nodes. Directed links show channel-to-channel response energy (receiver <- seed). Three outer bar
tracks show channel-level total energy, off-diagonal spread, and N_eff.

REM and NREM use medians across four independent intervals.  The difference
panel is NREM minus REM, as requested.  Within each interval, Green start points
are reduced to their median before stage aggregation.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
STAGE_INTERVALS = {
    "REM": ("REM_interval01", "REM_interval02", "REM_interval03", "REM_interval18"),
    "NREM": ("NREM_interval01", "NREM_interval02", "NREM_interval03", "NREM_interval04"),
}
ARMS = ("jode", "sjode")

# Clockwise conceptual order: executive -> sensorimotor -> parietal -> temporal
# -> visual. Within Visual, V1 -> V2 -> V4 is explicitly preserved.
LAYOUT = (
    ("Executive", (("PFC", (14, 47)),)),
    ("Sensorimotor", (("PMv", (7, 92)), ("M2", (50,)), ("M1", (28, 41)), ("S1", (19, 108)))),
    ("Parietal", (("SPC", (44,)),)),
    ("Temporal", (("ST", (69,)),)),
    ("Visual", (("V1", (78, 102)), ("V2", (120,)), ("V4", (110,)), ("VOT", (85,)))),
)
AREA_FULL_NAMES = {
    "PFC": "Prefrontal cortex",
    "PMv": "Ventral premotor cortex",
    "M2": "Medial premotor cortex",
    "M1": "Primary motor cortex",
    "S1": "Primary somatosensory cortex",
    "SPC": "Superior parietal cortex",
    "ST": "Superior temporal region",
    "V1": "Primary visual cortex",
    "V2": "Visual area V2",
    "V4": "Visual area V4",
    "VOT": "Ventral occipitotemporal visual cortex",
}
AREA_COLORS = {
    "PFC": "#7F3C8D", "PMv": "#E68310", "M2": "#F2B701", "M1": "#E73F74",
    "S1": "#008695", "SPC": "#4C78A8", "ST": "#54A24B", "V1": "#00A6D6",
    "V2": "#59A14F", "V4": "#9C755F", "VOT": "#B279A2",
}
GROUP_COLORS = {"Executive": "#6F2C7D", "Sensorimotor": "#D56A00", "Parietal": "#356A9A", "Temporal": "#39853B", "Visual": "#008EAE"}
TRACKS = (
    ("total_energy", "Total energy", "#D55E00"),
    ("spread", "Off-diag spread", "#CC79A7"),
    ("n_eff", "Effective channels", "#009E73"),
)


def read_matrix(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    channels = np.asarray([int(value) for value in rows[0][1:]], int)
    matrix = np.asarray([[float(value) for value in row[1:]] for row in rows[1:]], float)
    receivers = np.asarray([int(row[0]) for row in rows[1:]], int)
    if not np.array_equal(channels, receivers) or matrix.shape != (len(channels), len(channels)):
        raise ValueError(f"Invalid receiver-by-seed matrix: {path}")
    return channels, matrix


def read_channel_metrics(path: Path, channels: np.ndarray) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["method"] == "time_varying"]
    result = {}
    for key, _, _ in TRACKS:
        result[key] = np.asarray([
            np.nanmedian([float(row[key]) for row in rows if int(row["seed_channel"]) == int(channel)])
            for channel in channels
        ])
    return result


def channel_metadata() -> tuple[list[int], dict[int, str], dict[str, str]]:
    order: list[int] = []
    channel_area: dict[int, str] = {}
    area_group: dict[str, str] = {}
    for group, areas in LAYOUT:
        for area, channels in areas:
            area_group[area] = group
            for channel in channels:
                order.append(channel); channel_area[channel] = area
    if len(order) != 16 or len(set(order)) != 16:
        raise ValueError("Electrode layout must contain exactly 16 unique channels")
    return order, channel_area, area_group


def load_data(input_root: Path) -> tuple[np.ndarray, dict[str, dict[str, dict[str, object]]]]:
    expected_channels = {7, 14, 19, 28, 41, 44, 47, 50, 69, 78, 85, 92, 102, 108, 110, 120}
    records: dict[str, dict[str, dict[str, object]]] = {arm: {} for arm in ARMS}
    reference = None
    for arm in ARMS:
        for stage, intervals in STAGE_INTERVALS.items():
            for interval in intervals:
                root = input_root / interval / arm
                required = (root / "energy_matrix.csv", root / "metrics_by_start_seed.csv")
                if not all(path.is_file() for path in required):
                    raise FileNotFoundError(f"Missing Green output for {arm}/{interval}: {root}")
                channels, energy = read_matrix(required[0])
                if set(channels.tolist()) != expected_channels:
                    raise ValueError(f"Unexpected channel set in {required[0]}")
                if reference is None: reference = channels
                if not np.array_equal(reference, channels): raise ValueError(f"Channel order mismatch: {required[0]}")
                records[arm][interval] = {"stage": stage, "energy": energy, "metrics": read_channel_metrics(required[1], channels)}
    assert reference is not None
    return reference, records


def stage_summary(channels: np.ndarray, records: dict[str, dict[str, object]]) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for stage, names in STAGE_INTERVALS.items():
        energies = np.stack([records[name]["energy"] for name in names])
        metric_samples = {key: np.stack([records[name]["metrics"][key] for name in names]) for key, _, _ in TRACKS}
        # Apply the same display transformation before calculating centers and
        # interval-level whiskers.
        metric_samples["total_energy"] = np.log10(np.maximum(metric_samples["total_energy"], 1e-300))
        metric_samples["spread"] = np.log10(np.maximum(metric_samples["spread"], 1e-300))
        result[stage] = {
            "energy": np.nanmedian(energies, axis=0),
            "metrics": {key: np.nanmedian(value, axis=0) for key, value in metric_samples.items()},
            "metric_samples": metric_samples,
        }
    difference_samples = {
        key: (result["NREM"]["metric_samples"][key][:, None, :] - result["REM"]["metric_samples"][key][None, :, :]).reshape(-1, len(channels))
        for key, _, _ in TRACKS
    }
    # Difference uses all 4x4 interval contrasts for its IQR whiskers.
    result["NREM_minus_REM"] = {
        "energy": result["NREM"]["energy"] - result["REM"]["energy"],
        "metrics": {key: result["NREM"]["metrics"][key] - result["REM"]["metrics"][key] for key, _, _ in TRACKS},
        "metric_samples": difference_samples,
    }
    return result


def angular_layout() -> tuple[dict[int, tuple[float, float, float]], dict[str, tuple[float, float]], dict[str, tuple[float, float]]]:
    """Return channel, area, and functional-group angular spans in degrees."""
    group_gap, area_gap = 5.0, 1.5
    area_count = sum(len(areas) for _, areas in LAYOUT)
    usable = 360.0 - group_gap * len(LAYOUT) - area_gap * (area_count - len(LAYOUT))
    width = usable / 16.0
    cursor = 90.0
    channel_angles: dict[int, tuple[float, float, float]] = {}
    area_spans: dict[str, tuple[float, float]] = {}
    group_spans: dict[str, tuple[float, float]] = {}
    for group_index, (group, areas) in enumerate(LAYOUT):
        group_start = cursor
        for area_index, (area, channels) in enumerate(areas):
            area_start = cursor
            for channel in channels:
                start, end = cursor, cursor + width
                channel_angles[channel] = (start, end, 0.5 * (start + end)); cursor = end
            area_spans[area] = (area_start, cursor)
            if area_index < len(areas) - 1: cursor += area_gap
        group_spans[group] = (group_start, cursor)
        if group_index < len(LAYOUT) - 1: cursor += group_gap
    return channel_angles, area_spans, group_spans


def channel_links(matrix: np.ndarray, channels: np.ndarray, channel_area: dict[int, str]) -> list[dict[str, object]]:
    """Return every directed off-diagonal channel link.

    Matrix convention is [receiver, seed], hence seed is the arrow source.
    """
    links = []
    for source_index, source_channel in enumerate(channels):
        for target_index, target_channel in enumerate(channels):
            if source_index == target_index: continue
            links.append({
                "source_channel": int(source_channel), "target_channel": int(target_channel),
                "source_area": channel_area[int(source_channel)], "target_area": channel_area[int(target_channel)],
                "value": float(matrix[target_index, source_index]),
            })
    return links


def select_links(links: list[dict[str, object]], max_links: int, min_abs_quantile: float) -> list[dict[str, object]]:
    magnitudes = np.asarray([abs(float(link["value"])) for link in links])
    cutoff = float(np.quantile(magnitudes, min_abs_quantile))
    eligible = [link for link in links if abs(float(link["value"])) >= cutoff and float(link["value"]) != 0]
    return sorted(eligible, key=lambda link: abs(float(link["value"])), reverse=True)[:max_links]


def polar_point(angle_deg: float, radius: float) -> tuple[float, float]:
    angle = np.deg2rad(angle_deg)
    return radius * np.cos(angle), radius * np.sin(angle)


def add_curved_arrow(axis, source_angle: float, target_angle: float, value: float, min_abs: float, max_abs: float, color: str, linestyle="-") -> None:
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.path import Path as MplPath
    source = polar_point(source_angle, 0.89); target = polar_point(target_angle, 0.89)
    delta = ((target_angle - source_angle + 180) % 360) - 180
    separation = abs(delta)
    # A quadratic Bezier whose control point is well inside the circle. Nearby
    # nodes get a narrow inward parabola; distant nodes bend closer to center.
    control_angle = source_angle + 0.5 * delta + 5.0 * np.sign(delta if delta else 1)
    control_radius = float(np.clip(0.60 - 0.48 * separation / 180.0, 0.12, 0.56))
    control = polar_point(control_angle, control_radius)
    path = MplPath([source, control, target], [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3])
    # Stretch the selected-link magnitude range across a much wider linewidth
    # range. This makes even modest energy differences visually salient.
    denominator = max(max_abs - min_abs, np.finfo(float).eps)
    relative = float(np.clip((abs(value) - min_abs) / denominator, 0.0, 1.0))
    contrast = relative ** 0.72
    width = 0.18 + 5.4 * contrast
    arrow = FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=5.0 + 4.0 * contrast, linewidth=width, linestyle=linestyle, color=color, alpha=0.24 + 0.60 * contrast, zorder=2)
    axis.add_patch(arrow)


def draw_plot(output: Path, arm: str, state: str, channels: np.ndarray, summary: dict[str, dict[str, object]], channel_area: dict[int, str], max_links: int, min_abs_quantile: float) -> dict[str, object]:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Wedge, Patch
    from matplotlib.lines import Line2D

    channel_angles, area_spans, group_spans = angular_layout()
    values = summary[state]
    links_all = channel_links(values["energy"], channels, channel_area)
    links = select_links(links_all, max_links, min_abs_quantile)
    max_abs_link = max(abs(float(link["value"])) for link in links) if links else 1.0
    min_abs_link = min(abs(float(link["value"])) for link in links) if links else 0.0

    fig, axis = plt.subplots(figsize=(14, 14)); axis.set_aspect("equal"); axis.axis("off")
    # Central directional links first so node arcs remain visually foregrounded.
    for link in reversed(links):
        source = int(link["source_channel"]); target = int(link["target_channel"])
        value = float(link["value"])
        if state == "NREM_minus_REM":
            color, linestyle = ("#D62728", "-") if value >= 0 else ("#1F77B4", "-")
        else:
            color, linestyle = AREA_COLORS[channel_area[source]], "-"
        add_curved_arrow(axis, channel_angles[source][2], channel_angles[target][2], value, min_abs_link, max_abs_link, color, linestyle)

    # Electrode ideograms: distinct nodes, same-area nodes share color and adjacency.
    for channel in [item for _, areas in LAYOUT for _, nodes in areas for item in nodes]:
        start, end, center = channel_angles[channel]; area = channel_area[channel]
        axis.add_patch(Wedge((0, 0), 1.02, start + 0.35, end - 0.35, width=0.095, facecolor=AREA_COLORS[area], edgecolor="white", linewidth=1.2, zorder=5))
        x, y = polar_point(center, 0.965); axis.text(x, y, f"{channel}\n{area}", ha="center", va="center", fontsize=7.5, linespacing=0.88, fontweight="bold", color="white", zorder=6)

    # Functional-group arcs are the second layer, directly above channel nodes.
    for group, (start, end) in group_spans.items():
        axis.add_patch(Wedge((0, 0), 1.145, start, end, width=0.075, facecolor=GROUP_COLORS[group], edgecolor="white", linewidth=0.9, zorder=5))
        center = 0.5 * (start + end); x, y = polar_point(center, 1.1075)
        rotation = center - 90
        if 180 < (center % 360) < 360: rotation += 180
        axis.text(x, y, group, ha="center", va="center", rotation=rotation, rotation_mode="anchor", fontsize=7.5, fontweight="bold", color="white", zorder=6)

    # Shared scales across REM/NREM; symmetric scales for NREM-REM.
    metric_scaling = {}
    for key, _, _ in TRACKS:
        if state == "NREM_minus_REM":
            limit = float(np.nanmax(np.abs(values["metric_samples"][key]))) or 1.0
            metric_scaling[key] = (-limit, limit)
        else:
            both = np.concatenate((summary["REM"]["metric_samples"][key].ravel(), summary["NREM"]["metric_samples"][key].ravel()))
            low, high = float(np.nanmin(both)), float(np.nanmax(both))
            metric_scaling[key] = (low, high if high > low else low + 1.0)

    # All three metrics share one radial layer. Within every channel sector its
    # angular width is split into three adjacent narrow bars (3 x 16 = 48).
    bar_inner, bar_outer = 1.19, 1.42
    channel_index = {int(channel): index for index, channel in enumerate(channels)}

    def radial_position(value, low, high):
        if state == "NREM_minus_REM":
            midpoint = 0.5 * (bar_inner + bar_outer); half = 0.5 * (bar_outer - bar_inner)
            return midpoint + half * np.clip(value / max(abs(low), abs(high)), -1.0, 1.0)
        return bar_inner + (bar_outer - bar_inner) * np.clip((value - low) / (high - low), 0.0, 1.0)

    for channel, (start, end, _) in channel_angles.items():
        slot_gap = 0.35
        usable_start, usable_end = start + slot_gap, end - slot_gap
        sub_width = (usable_end - usable_start) / len(TRACKS)
        for metric_index, (key, label, color) in enumerate(TRACKS):
            slot_start = usable_start + metric_index * sub_width
            slot_end = usable_start + (metric_index + 1) * sub_width
            sub_start = slot_start + 0.72
            sub_end = slot_end - 0.45
            inner, outer = bar_inner, bar_outer
            low, high = metric_scaling[key]
            index = channel_index[channel]
            value = float(values["metrics"][key][index])
            whisker_low, whisker_high = np.nanpercentile(values["metric_samples"][key][:, index], [25, 75])
            if state == "NREM_minus_REM":
                midpoint = 0.5 * (inner + outer); half = 0.5 * (outer - inner)
                height = half * min(abs(value) / max(abs(low), abs(high)), 1.0)
                radius, width = (midpoint + height, height) if value >= 0 else (midpoint, height)
            else:
                height = (outer - inner) * np.clip((value - low) / (high - low), 0, 1)
                radius, width = inner + height, height
            # Draw every one of the 16 channel slots in every track (48 bars).
            visible_width = max(float(width), 0.0015)
            visible_radius = radius if width > 0 else inner + visible_width
            axis.add_patch(Wedge((0, 0), visible_radius, sub_start, sub_end, width=visible_width, facecolor=color, edgecolor="none", alpha=0.90, zorder=4))

            # IQR whisker at the center of each bar, with short tangential caps.
            bar_center = 0.5 * (sub_start + sub_end)
            r_low, r_high = radial_position(whisker_low, low, high), radial_position(whisker_high, low, high)
            x1, y1 = polar_point(bar_center, r_low); x2, y2 = polar_point(bar_center, r_high)
            axis.plot([x1, x2], [y1, y2], color="#222222", linewidth=0.65, zorder=5.5)
            for radius_tick in (r_low, r_high):
                cap1 = polar_point(bar_center - 0.18, radius_tick); cap2 = polar_point(bar_center + 0.18, radius_tick)
                axis.plot([cap1[0], cap2[0]], [cap1[1], cap2[1]], color="#222222", linewidth=0.65, zorder=5.5)


    title_state = state.replace("_", " ")
    fig.suptitle(f"{arm.upper()} | {title_state}\nChannel-to-channel Green response energy · top {len(links)} directed links", y=0.965, fontsize=16, fontweight="bold")
    track_suffix = {"total_energy": "log10", "spread": "log10", "n_eff": "native"}
    if state == "NREM_minus_REM": track_suffix = {"total_energy": "log10 ratio", "spread": "log10 ratio", "n_eff": "difference"}
    track_legend = [Patch(facecolor=color, label=f"{label} ({track_suffix[key]})") for key, label, color in TRACKS]
    area_legend = [Patch(facecolor=AREA_COLORS[area], label=f"{area}: {AREA_FULL_NAMES[area]}") for area in AREA_COLORS]
    if state == "NREM_minus_REM":
        sign_legend = [Line2D([0], [0], color="#D62728", lw=2.5, linestyle="-", label="positive NREM−REM energy"), Line2D([0], [0], color="#1F77B4", lw=2.5, linestyle="-", label="negative NREM−REM energy")]
        arrow_note = "Arrow: source/seed channel → receiver channel · red positive, blue negative · width = |energy difference|"
    else:
        sign_legend = [Line2D([0], [0], color="#555555", lw=2.5, linestyle="-", label="positive energy; color = source area")]
        arrow_note = "Arrow: source/seed channel → receiver channel · color = source area · width = response energy"
    fig.legend(handles=track_legend, loc="upper center", bbox_to_anchor=(0.5, 0.915), ncol=3, frameon=False, fontsize=8)
    fig.legend(handles=area_legend + sign_legend, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=3, frameon=False, fontsize=8)
    fig.text(0.5, 0.882, arrow_note, ha="center", fontsize=8, color="#555555")
    axis.set_xlim(-1.72, 1.72); axis.set_ylim(-1.72, 1.72)
    stem = f"{arm}_{state.lower()}_circos"
    fig.savefig(output / f"{stem}.png", dpi=240, bbox_inches="tight", facecolor="white")
    fig.savefig(output / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"arm": arm, "state": state, "displayed_link_count": len(links), "bar_count": 48, "bar_axis_count": 0, "whisker": "25th-75th percentile across intervals; NREM-REM uses all 16 cross-stage interval contrasts", "max_links": max_links, "minimum_absolute_link_quantile": min_abs_quantile, "metric_scales": metric_scaling, "links": links}


def write_links(path: Path, links: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("source_channel", "target_channel", "source_area", "target_area", "value")); writer.writeheader(); writer.writerows(links)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT / "analysis" / "ecog_green_subset_8_clip01")
    parser.add_argument("--output-root", type=Path, default=ROOT / "analysis" / "ecog_green_circos_subset_8_clip01_v7")
    parser.add_argument("--max-links", type=int, default=50)
    parser.add_argument("--min-abs-link-quantile", type=float, default=0.0)
    parser.add_argument("--arm", choices=("both", *ARMS), default="both")
    args = parser.parse_args()
    if args.max_links < 1: raise ValueError("--max-links must be positive")
    if not 0 <= args.min_abs_link_quantile < 1: raise ValueError("--min-abs-link-quantile must be in [0,1)")
    input_root, output_root = args.input_root.resolve(), args.output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()): raise FileExistsError(f"Output must be new or empty: {output_root}")
    channels, records = load_data(input_root)
    _, channel_area, area_group = channel_metadata()
    arms = ARMS if args.arm == "both" else (args.arm,)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "input_root": str(input_root), "intervals": STAGE_INTERVALS, "independent_unit": "interval",
        "stage_aggregate": "median across four interval summaries", "difference": "NREM minus REM",
        "link_measure": "Green response energy", "link_unit": "directed channel-to-channel", "matrix_convention": "receiver row, seed/source column", "channel_area": channel_area,
        "area_group": area_group, "area_full_names": AREA_FULL_NAMES, "layout": LAYOUT,
        "outer_tracks": {"layout": "three adjacent narrow bars per channel in one radial layer; no gray background", "bar_axes": "none", "whisker": "IQR", "REM/NREM": "log10 total energy, log10 spread, native N_eff", "NREM_minus_REM": "log10 ratio differences for energy/spread; arithmetic difference for N_eff"},
        "source_design_reference": "https://circos.ca/guide/genomic/",
        "plots": [],
    }
    for arm in arms:
        summary = stage_summary(channels, records[arm])
        arm_output = output_root / arm; arm_output.mkdir()
        for state in ("REM", "NREM", "NREM_minus_REM"):
            result = draw_plot(arm_output, arm, state, channels, summary, channel_area, args.max_links, args.min_abs_link_quantile)
            write_links(arm_output / f"{arm}_{state.lower()}_all_channel_links.csv", channel_links(summary[state]["energy"], channels, channel_area))
            manifest["plots"].append(result)
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Circos-style plots: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
