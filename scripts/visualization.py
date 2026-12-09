import gc
import textwrap
from pathlib import Path
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from scripts.evaluation import DEFAULT_AUTOMATIC, REFERENCE_CONDITION, agreement_table, of_condition
from scripts.geometry import canal_part_at_point, centerline
from scripts.localization import (DISC_SPACE_HEIGHT_MM, LEVEL_STRATEGIES, SLICE_STRATEGIES, canal_area_per_slice, disc_level_height)
from scripts.methods import METHOD_NAMES, METHODS
from scripts.preprocess import CANAL_LABEL, LEVELS, load_case

METHOD_COLORS = {"HZ": "green", "CN": "yellow", "DP": "darkturquoise", "IC": "lime", "WD": "blue", "CC": "magenta"}
RADIOLOGIST_COLOR = "red"
MASK_COLOR = "peachpuff"
MASK_ALPHA = 0.4                   
OUTLINE_COLOR = "black"            
NEUTRAL_COLOR = "#9a9a9a"          
CENTRELINE_COLOR = "white"         
LIGHT_ORANGE, ORANGE, DARK_ORANGE = "#FFBF66", "#E67300", "#994000"
SLICE_STRATEGY_COLORS = {"middle": LIGHT_ORANGE, "max_canal_area": ORANGE, "max_canal_area_level": DARK_ORANGE}
SLICE_STRATEGY_MARKERS = {"middle": "D", "max_canal_area": "s", "max_canal_area_level": "v"}
LEVEL_STRATEGY_COLORS = {"disc_plane": ORANGE, "narrowest": LIGHT_ORANGE, "three_band_split": DARK_ORANGE}
LEVEL_STRATEGY_MARKERS = {"disc_plane": "o", "narrowest": "^"}
LEVEL_LABELS = {"L1-L2": "L1–L2", "L3-L4": "L3–L4", "L5-S1": "L5–S1"}
SLICE_LABELS = {"radiologist": "Radiologist slice", 
                "middle": "Middle slice", 
                "max_canal_area": "Max canal area",
                "max_canal_area_level": "Max canal area per level"}
LEVEL_STRATEGY_LABELS = {"radiologist": "Radiologist level", "disc_plane": "Disc plane", "narrowest": "Narrowest near disc", "three_band_split": "Three-band split"}
SLICE_TAGS = {"radiologist": "radiologist", "middle": "middle", "max_canal_area": "maxarea", "max_canal_area_level": "maxarea-per-level"}           
LEVEL_TAGS = {"radiologist": "radiologist", "disc_plane": "discplane", "narrowest": "narrowest"}
MEASUREMENT_LINE_WIDTH = 0.6
RADIOLOGIST_LINE_WIDTH = 0.45
ENDPOINT_SIZE = 1.6                
RADIOLOGIST_ENDPOINT_SIZE = 1.2
CIRCLE_LINE_WIDTH = 0.5
GUIDE_LINE_WIDTH = 0.45            
LOCALIZATION_MARKER_SIZE = 3.0
MRI_PANEL_WIDTH = 4.0
MRI_DPI = 200
MRI_TITLE_SIZE = 7
MRI_SUPTITLE_SIZE = 8

PLOT_WIDTH = 7.0                   
PLOT_DPI = 300
OUTLINE_WIDTH = 0.5
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "savefig.facecolor": "white",
})


FIGURE_CONDITIONS = ([REFERENCE_CONDITION] + [(strategy, "radiologist") for strategy in SLICE_STRATEGIES[1:]] + [("radiologist", strategy) for strategy in LEVEL_STRATEGIES[1:]] + [DEFAULT_AUTOMATIC])


def save(fig, path, dpi=PLOT_DPI):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    gc.collect()        


def method_tick_labels():
    return [f"{method}\n{METHOD_NAMES[method].replace(' ', chr(10), 1)}" for method in METHODS]


def method_legend(fig, y_position, extra=()):
    handles = [Patch(facecolor=METHOD_COLORS[m], edgecolor=OUTLINE_COLOR, linewidth=OUTLINE_WIDTH, label=m) for m in METHODS] + list(extra)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, y_position))


def grouped_method_bars(ax, groups, mae_of):
    bar_width = 0.8 / len(METHODS)
    for i, method in enumerate(METHODS):
        x = np.arange(len(groups)) - 0.4 + (i + 0.5) * bar_width
        values = np.array([mae_of(group, method) for group in groups], dtype=float)
        ax.bar(x, values[:, 0], bar_width * 0.92, color=METHOD_COLORS[method], edgecolor=OUTLINE_COLOR, linewidth=OUTLINE_WIDTH)
        if np.isfinite(values[:, 1]).any():
            ax.errorbar(x, values[:, 0], yerr=[values[:, 0] - values[:, 1], values[:, 2] - values[:, 0]], fmt="none",
                        ecolor="black", elinewidth=0.6, capsize=1.2)


def plot_measurement_methods(df, plots_folder):
    reference = of_condition(df, *REFERENCE_CONDITION)
    overall = agreement_table(reference)
    by_level = agreement_table(reference, by_level=True)
    overall, by_level = overall[overall["sample"] == "matched"], by_level[by_level["sample"] == "matched"]
    fig, ax = plt.subplots(figsize=(PLOT_WIDTH, 3.0))

    def mae_of(group, method):
        rows = overall if group == "all" else by_level[by_level["level"] == group]
        row = rows[rows["method"] == method].iloc[0]
        return row["mae_mm"], row["mae_ci_low"], row["mae_ci_high"]

    groups = ["all"] + LEVELS
    grouped_method_bars(ax, groups, mae_of)
    ax.set_xticks(range(len(groups)), ["All levels"] + [LEVEL_LABELS[level] for level in LEVELS])
    ax.set_ylabel("Mean absolute error (mm)")
    method_legend(fig, -0.06)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, Path(plots_folder) / "measurement_methods_mae.png")


def plot_signed_error(df, line_on_mask, plots_folder):
    reference = of_condition(df[df["status"] == "ok"], *REFERENCE_CONDITION)
    line_errors = (line_on_mask["diameter_mm"] - line_on_mask["ref_diameter_mm"]).dropna()
    data = [line_errors] + [reference[reference["method"] == m]["error_mm"] for m in METHODS]
    colors = [NEUTRAL_COLOR] + [METHOD_COLORS[m] for m in METHODS]
    fig, ax = plt.subplots(figsize=(PLOT_WIDTH, 3.2))
    boxes = ax.boxplot(data, positions=range(len(data)), widths=0.5, patch_artist=True,
                       medianprops=dict(color="black", linewidth=1.2),
                       whiskerprops=dict(color=OUTLINE_COLOR, linewidth=0.8),
                       capprops=dict(color=OUTLINE_COLOR, linewidth=0.8),
                       flierprops=dict(marker="o", markersize=2.5, markeredgecolor=OUTLINE_COLOR, markeredgewidth=0.4))
    for box, flier, color in zip(boxes["boxes"], boxes["fliers"], colors):
        box.set(facecolor=color, edgecolor=OUTLINE_COLOR, linewidth=OUTLINE_WIDTH)
        flier.set(markerfacecolor=color)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(data)), ["Radiologist's\nline on\nthe mask"] + method_tick_labels())
    ax.set_ylabel("Method − radiologist (mm)\n← underestimation | overestimation →")
    fig.tight_layout()
    save(fig, Path(plots_folder) / "signed_error.png")


def plot_bland_altman(df, plots_folder):
    reference = of_condition(df[df["status"] == "ok"], *REFERENCE_CONDITION)
    fig, axes = plt.subplots(2, 3, figsize=(PLOT_WIDTH, 5.4), sharex=True, sharey=True)
    for ax, method in zip(axes.ravel(), METHODS):
        rows = reference[reference["method"] == method]
        mean_of_both = (rows["diameter_mm"] + rows["ref_diameter_mm"]) / 2
        bias, sd = rows["error_mm"].mean(), rows["error_mm"].std(ddof=1)
        ax.scatter(mean_of_both, rows["error_mm"], s=12, color=METHOD_COLORS[method], edgecolors=OUTLINE_COLOR,
                   linewidths=0.4, zorder=3)
        ax.axhline(0, color=NEUTRAL_COLOR, linewidth=0.6)
        ax.axhline(bias, color="black", linewidth=0.9)
        for limit in (bias - 1.96 * sd, bias + 1.96 * sd):
            ax.axhline(limit, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(f"{method}: {METHOD_NAMES[method]} (n = {len(rows)})\nbias {bias:+.2f} mm, "
                     f"limits {bias - 1.96 * sd:+.1f} to {bias + 1.96 * sd:+.1f} mm", fontsize=7.5)
    fig.supylabel("Method − radiologist (mm)", fontsize=9)
    fig.supxlabel("Mean of method and radiologist (mm)", fontsize=9)
    fig.legend(handles=[Line2D([], [], color="black", linewidth=0.9, label="Bias (mean difference)"),
                        Line2D([], [], color="black", linewidth=0.8, linestyle="--", label="95% limits of agreement")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0, 0.01, 1, 1))
    save(fig, Path(plots_folder) / "bland_altman_reference.png")


def plot_slice_selection(df, locations, plots_folder):
    slices = locations[(locations["level_strategy"] == "radiologist") & locations["slice"].notna()]
    strategies = SLICE_STRATEGIES[1:]
    fig, (ax_slices, ax_mae) = plt.subplots(1, 2, figsize=(PLOT_WIDTH, 3.0), gridspec_kw={"width_ratios": [1, 1.6]})
    categories = [("same slice", lambda d: d == 0, "#4d4d4d"), ("one slice away", lambda d: d == 1, "#9a9a9a"), ("two or more", lambda d: d >= 2, "#dcdcdc")]
    bottom = np.zeros(len(strategies))
    for label, rule, color in categories:
        shares = np.array([100 * np.mean(rule(slices[slices["slice_strategy"] == s]["slice_difference"].abs())) for s in strategies])
        ax_slices.bar(range(len(strategies)), shares, 0.6, bottom=bottom, color=color, edgecolor=OUTLINE_COLOR, linewidth=OUTLINE_WIDTH, label=label)
        bottom += shares
    ax_slices.set_xticks(range(len(strategies)), [SLICE_LABELS[s].replace(" ", "\n", 2) for s in strategies])
    ax_slices.set_ylabel("Levels (%)")
    ax_slices.set_ylim(0, 128)
    ax_slices.set_yticks([0, 25, 50, 75, 100])
    ax_slices.set_title("Chosen slice vs radiologist's slice")
    ax_slices.legend(loc="upper center", ncol=3, fontsize=6.5, handlelength=1.0, columnspacing=0.8)

    successful = df[(df["status"] == "ok") & (df["level_strategy"] == "radiologist")]

    def mae_of(strategy, method):
        errors = successful[(successful["slice_strategy"] == strategy) & (successful["method"] == method)]
        return errors["abs_error_mm"].mean(), np.nan, np.nan

    grouped_method_bars(ax_mae, SLICE_STRATEGIES, mae_of)
    ax_mae.set_xticks(range(len(SLICE_STRATEGIES)), [SLICE_LABELS[s].replace(" ", "\n", 2) for s in SLICE_STRATEGIES])
    ax_mae.set_ylabel("Mean absolute error (mm)")
    ax_mae.set_title("MAE with the radiologist's level")
    method_legend(fig, -0.12)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, Path(plots_folder) / "slice_selection.png")


def plot_level_localization(df, locations, bands, plots_folder):
   
    on_reference_slice = locations[(locations["slice_strategy"] == "radiologist") & (locations["status"] == "ok")]
    band_rows = bands[(bands["slice_strategy"] == "radiologist") & (bands["status"] == "ok")]
    fig, (ax_height, ax_mae) = plt.subplots(1, 2, figsize=(PLOT_WIDTH, 3.0), gridspec_kw={"width_ratios": [1, 1.6]})
    strategies = ["disc_plane", "narrowest", "three_band_split"]
    data = [on_reference_slice[on_reference_slice["level_strategy"] == s]["height_difference_mm"].abs() for s in strategies[:2]]
    data.append(band_rows[band_rows["statistic"] == "band_mean"]["height_difference_mm"].abs())
    boxes = ax_height.boxplot(data, widths=0.5, patch_artist=True, medianprops=dict(color="black", linewidth=1.2),
                              flierprops=dict(marker="o", markersize=2.5, markeredgecolor=OUTLINE_COLOR, markeredgewidth=0.4))
    for box, flier, strategy in zip(boxes["boxes"], boxes["fliers"], strategies):
        box.set(facecolor=LEVEL_STRATEGY_COLORS[strategy], edgecolor=OUTLINE_COLOR, linewidth=OUTLINE_WIDTH)
        flier.set(markerfacecolor=LEVEL_STRATEGY_COLORS[strategy])
    ax_height.set_xticks([1, 2, 3], ["Disc\nplane", "Narrowest\nnear disc", "Three-band\nsplit (center)"])
    ax_height.set_ylabel("|automatic − radiologist height| (mm)")
    ax_height.set_title("Height of the measurement")

    successful = df[(df["status"] == "ok") & (df["slice_strategy"] == "radiologist")]

    def mae_of(strategy, method):
        if strategy == "three_band_split":
            return np.nan, np.nan, np.nan
        errors = successful[(successful["level_strategy"] == strategy) & (successful["method"] == method)]
        return errors["abs_error_mm"].mean(), np.nan, np.nan

    groups = LEVEL_STRATEGIES + ["three_band_split"]
    grouped_method_bars(ax_mae, groups, mae_of)
    for offset, statistic in zip((-0.15, 0.15), ("band_mean", "band_median")):
        mae = band_rows[band_rows["statistic"] == statistic]["abs_error_mm"].mean()
        ax_mae.bar(len(groups) - 1 + offset, mae, 0.28, color=LEVEL_STRATEGY_COLORS["three_band_split"], edgecolor=OUTLINE_COLOR, linewidth=OUTLINE_WIDTH, 
            hatch=None if statistic == "band_mean" else "////")
    ax_mae.set_xticks(range(len(groups)), [LEVEL_STRATEGY_LABELS[g].replace(" ", "\n", 1) for g in groups])
    ax_mae.set_ylabel("Mean absolute error (mm)")
    ax_mae.set_title("MAE on the radiologist's slice")
    band_color = LEVEL_STRATEGY_COLORS["three_band_split"]
    method_legend(fig, -0.12, extra=[
        Patch(facecolor=band_color, edgecolor=OUTLINE_COLOR, linewidth=OUTLINE_WIDTH, label="band mean"),
        Patch(facecolor=band_color, edgecolor=OUTLINE_COLOR, linewidth=OUTLINE_WIDTH, hatch="////",
              label="band median")])
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, Path(plots_folder) / "level_localization.png")


def plot_automatic_pipelines(df, bands, plots_folder):
    successful = df[df["status"] == "ok"]
    rows, labels = [], []
    for slice_strategy in SLICE_STRATEGIES:
        for level_strategy in LEVEL_STRATEGIES:
            of_this = of_condition(successful, slice_strategy, level_strategy)
            rows.append([of_this[of_this["method"] == m]["abs_error_mm"].mean() for m in METHODS] + [np.nan, np.nan])
            labels.append(f"{SLICE_LABELS[slice_strategy]} + {LEVEL_STRATEGY_LABELS[level_strategy].lower()}")
        band_rows = bands[(bands["slice_strategy"] == slice_strategy) & (bands["status"] == "ok")]
        rows.append([np.nan] * len(METHODS) + [band_rows[band_rows["statistic"] == s]["abs_error_mm"].mean() for s in ("band_mean", "band_median")])
        labels.append(f"{SLICE_LABELS[slice_strategy]} + three-band split")
    values = np.array(rows)
    fig, ax = plt.subplots(figsize=(PLOT_WIDTH, 5.4))
    vmin, vmax = 1.0, np.nanmax(values) + 1.0
    image = ax.imshow(values, cmap="Greys", vmin=vmin, vmax=vmax, aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        if np.isfinite(value):           
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if (value - vmin) / (vmax - vmin) > 0.55 else "black")
    ax.set_xticks(range(values.shape[1]), METHODS + ["Band\nmean", "Band\nmedian"])
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    for i in range(3, len(labels), 4):
        ax.axhline(i + 0.5, color="black", linewidth=0.8)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02, label="Mean absolute error (mm)")
    fig.tight_layout()
    save(fig, Path(plots_folder) / "automatic_pipelines.png")


def plot_method_complexity(complexity, plots_folder):
    
    rows = complexity.set_index("method").reindex(METHODS)
    y = np.arange(len(METHODS))[::-1]                       
    fig, (ax_mae, ax_time) = plt.subplots(1, 2, figsize=(PLOT_WIDTH, 2.8), sharey=True)
    for position, method in zip(y, METHODS):
        row = rows.loc[method]
        style = dict(color=METHOD_COLORS[method], edgecolor=OUTLINE_COLOR, linewidth=OUTLINE_WIDTH, height=0.6)
        ax_mae.barh(position, row["mae_mm"], **style)
        ax_mae.errorbar(row["mae_mm"], position, xerr=[[row["mae_mm"] - row["mae_ci_low"]], [row["mae_ci_high"] - row["mae_mm"]]],
                        fmt="none", ecolor="black", elinewidth=0.6, capsize=1.5)
        ax_time.plot(row["median_time_ms"], position, marker="o", markersize=6, linestyle="",
                     markerfacecolor=METHOD_COLORS[method], markeredgecolor=OUTLINE_COLOR, markeredgewidth=OUTLINE_WIDTH)
    ax_mae.set_yticks(y, [f"{m}: {METHOD_NAMES[m]}" for m in METHODS])
    ax_mae.set_xlabel("Mean absolute error (mm)\nwith 95% CI")
    ax_time.set_xscale("log")
    ax_time.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10, 20])
    ax_time.set_xlim(0.1, 20)
    ax_time.grid(axis="x", color="#e5e5e5", linewidth=0.6)
    ax_time.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value:g}"))
    ax_time.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_time.set_xlabel("Median computing time per\nmeasurement (ms, log scale)")
    fig.tight_layout()
    save(fig, Path(plots_folder) / "method_complexity.png")


def make_plots(df, locations, bands, line_on_mask, complexity, plots_folder):
    plot_measurement_methods(df, plots_folder)
    plot_signed_error(df, line_on_mask, plots_folder)
    plot_bland_altman(df, plots_folder)
    plot_slice_selection(df, locations, plots_folder)
    plot_level_localization(df, locations, bands, plots_folder)
    plot_automatic_pipelines(df, bands, plots_folder)
    plot_method_complexity(complexity, plots_folder)
    return sorted(Path(plots_folder).glob("*.png"))


def show_slice(ax, image_slice, spacing_2d, canal=None):
    dj, dk = spacing_2d
    extent = [-dj / 2, (image_slice.shape[0] - 0.5) * dj, -dk / 2, (image_slice.shape[1] - 0.5) * dk]
    low, high = np.percentile(image_slice, [1, 99.5])
    ax.imshow(image_slice.T, cmap="gray", origin="lower", extent=extent, vmin=low, vmax=high, interpolation="nearest")
    if canal is not None and canal.any():
        overlay = np.zeros(canal.T.shape + (4,))
        overlay[canal.T] = to_rgba(MASK_COLOR, MASK_ALPHA)
        ax.imshow(overlay, origin="lower", extent=extent, interpolation="nearest")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.axis("off")


def panel_height(case_data):
    n_j, n_k = case_data["image"].shape[1:]
    dj, dk = case_data["spacing"][1:]
    return MRI_PANEL_WIDTH * (n_k * dk) / (n_j * dj)


def draw_line(ax, y1, z1, y2, z2, color, line_width=MEASUREMENT_LINE_WIDTH, marker_size=ENDPOINT_SIZE):
    ax.plot([y1, y2], [z1, z2], color=color, linewidth=line_width, solid_capstyle="butt",
            marker="o", markersize=marker_size, markeredgewidth=0, markerfacecolor=color)


def draw_radiologist_line(ax, line):
    draw_line(ax, line.p1_y, line.p1_z, line.p2_y, line.p2_z, RADIOLOGIST_COLOR, RADIOLOGIST_LINE_WIDTH,
              RADIOLOGIST_ENDPOINT_SIZE)


def draw_measurement(ax, m):
    color = METHOD_COLORS[m.method]
    if m.method in ("HZ", "CN", "DP"):           
        draw_line(ax, m.p1_y, m.p1_z, m.p2_y, m.p2_z, color)
    elif m.method == "WD":                       
        draw_line(ax, m.a_y, m.a_z, m.qa_y, m.qa_z, color)
        draw_line(ax, m.b_y, m.b_z, m.qb_y, m.qb_z, color)
    else:                                        
        ax.add_patch(Circle((m.center_y, m.center_z), m.radius_mm, fill=False, edgecolor=color, linewidth=CIRCLE_LINE_WIDTH))
        draw_line(ax, m.p1_y, m.p1_z, m.p2_y, m.p2_z, color)


def draw_centerline(ax, canal, level_point, spacing_2d):
    canal_part, _, _ = canal_part_at_point(canal, level_point, spacing_2d)
    if canal_part is None:
        return
    spline, z_range = centerline(canal_part, spacing_2d)
    if spline is not None:
        z = np.linspace(z_range[0], z_range[1], 300)
        ax.plot(spline(z), z, color=CENTRELINE_COLOR, linewidth=GUIDE_LINE_WIDTH, linestyle=(0, (4, 3)))


def draw_level_point(ax, loc):

    if loc.level_strategy == "radiologist":
        ax.plot(loc.level_y, loc.level_z, marker="x", markersize=LOCALIZATION_MARKER_SIZE, color=RADIOLOGIST_COLOR, markeredgewidth=0.8, linestyle="")
    else:
        ax.plot(loc.level_y, loc.level_z, marker=LEVEL_STRATEGY_MARKERS[loc.level_strategy], linestyle="", markersize=LOCALIZATION_MARKER_SIZE, 
            markerfacecolor=LEVEL_STRATEGY_COLORS[loc.level_strategy], markeredgecolor="black", markeredgewidth=0.3)


def draw_disc_plane(ax, loc):
    ax.plot([loc.disc_center_y, loc.level_y], [loc.disc_center_z, loc.level_z], color=LEVEL_STRATEGY_COLORS["disc_plane"],
            linewidth=GUIDE_LINE_WIDTH, linestyle=(0, (4, 2)))


def draw_search_range(ax, loc):
    center = np.array([loc.disc_center_y, loc.disc_center_z])
    axis = np.array([loc.disc_axis_y, loc.disc_axis_z])
    normal = np.array([loc.disc_normal_y, loc.disc_normal_z])
    reach = (np.array([loc.level_y, loc.level_z]) - center) @ axis + 8.0     
    for offset in (loc.disc_lowest_offset_mm, loc.disc_highest_offset_mm):
        start, end = center + offset * normal, center + offset * normal + reach * axis
        ax.plot([start[0], end[0]], [start[1], end[1]], color=LEVEL_STRATEGY_COLORS["narrowest"],
                linewidth=GUIDE_LINE_WIDTH, linestyle=(0, (1, 1.5)))


def draw_band_limits(ax, band_rows, canal, spacing_2d):
    columns = np.nonzero(canal.any(axis=1))[0]
    if len(band_rows) == 0 or len(columns) == 0:
        return
    y_range = [(columns[0] - 8) * spacing_2d[0], (columns[-1] + 8) * spacing_2d[0]]
    for z in sorted(set(np.round(np.r_[band_rows["z_low"], band_rows["z_high"]], 6))):
        ax.plot(y_range, [z, z], color=LEVEL_STRATEGY_COLORS["three_band_split"], linewidth=GUIDE_LINE_WIDTH,
                linestyle=(0, (1, 1.5)))


def mask_handle():
    return Patch(facecolor=to_rgba(MASK_COLOR, MASK_ALPHA), edgecolor=MASK_COLOR, linewidth=0.5,
                 label="SPIDER canal mask")


def line_handle(color, label, line_width=1.0, marker_size=3.0):
    return Line2D([], [], color=color, linewidth=line_width, marker="o", markersize=marker_size, label=label)


def methods_legend(fig):
    handles = [mask_handle(), line_handle(RADIOLOGIST_COLOR, "Radiologist")]
    handles += [line_handle(METHOD_COLORS[m], f"{m}: {METHOD_NAMES[m]}") for m in METHODS]
    handles.append(Line2D([], [], color="0.4", linewidth=0.8, linestyle=(0, (4, 3)), label="CN centerline (white)"))
    fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=7)


def localization_legend(fig):
    handles = [mask_handle(), line_handle(RADIOLOGIST_COLOR, "Radiologist's line (on its own slice only)"),
               Line2D([], [], color=RADIOLOGIST_COLOR, marker="x", linestyle="", markersize=5,
                      label="Radiologist level (height of the radiologist's line)"),
               Line2D([], [], marker="o", linestyle="", markersize=5, markerfacecolor=LEVEL_STRATEGY_COLORS["disc_plane"],
                      markeredgecolor="black", markeredgewidth=0.3, label="Disc-plane level"),
               Line2D([], [], color=LEVEL_STRATEGY_COLORS["disc_plane"], linestyle=(0, (4, 2)), linewidth=1.0,
                      label="Disc mid-plane, extended to the canal"),
               Line2D([], [], marker="^", linestyle="", markersize=5, markerfacecolor=LEVEL_STRATEGY_COLORS["narrowest"],
                      markeredgecolor="black", markeredgewidth=0.3, label="Narrowest point near the disc"),
               Line2D([], [], color=LEVEL_STRATEGY_COLORS["narrowest"], linestyle=(0, (1, 1.5)), linewidth=1.0,
                      label="Search range of the narrowest point"),
               Line2D([], [], color=LEVEL_STRATEGY_COLORS["three_band_split"], linestyle=(0, (1, 1.5)), linewidth=1.0,
                      label="Three-band split: band limits")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=7)


def level_results(rows):
    parts = []
    for m in rows.itertuples():
        parts.append(f"{LEVEL_LABELS[m.level]} {m.diameter_mm:.1f} ({m.error_mm:+.1f})" if m.status == "ok"
                     else f"{LEVEL_LABELS[m.level]} failed")
    return "   ".join(parts).replace("-", "−")


def radiologist_slice_note(reference_of_case, levels, slice_index, spacing_i):
    notes = []
    for line in reference_of_case[reference_of_case["level"].isin(levels)].itertuples():
        difference = slice_index - int(line.slice_ref)
        where = "same slice" if difference == 0 else (f"slice {int(line.slice_ref)}, {difference:+d} slice(s) = "
                                                      f"{abs(difference) * spacing_i:.1f} mm lateral offset")
        notes.append(f"{LEVEL_LABELS[line.level]}: {where}")
    return "Radiologist measured " + "; ".join(notes)


def radiologist_figure(case, case_data, reference_of_case, path):

    slices = sorted(reference_of_case["slice_ref"].unique())
    spacing = case_data["spacing"][1:]
    fig, axes = plt.subplots(len(slices), 2, squeeze=False, layout="constrained", figsize=(2 * MRI_PANEL_WIDTH, len(slices) * (panel_height(case_data) + 0.35) + 0.5))
    for (ax_image, ax_mask), slice_index in zip(axes, slices):
        lines = reference_of_case[reference_of_case["slice_ref"] == slice_index]
        show_slice(ax_image, case_data["image"][slice_index], spacing)
        show_slice(ax_mask, case_data["image"][slice_index], spacing, case_data["mask"][slice_index] == CANAL_LABEL)
        for line in lines.itertuples():
            draw_radiologist_line(ax_mask, line)
        ax_image.set_title(f"Slice {slice_index}: MRI", fontsize=MRI_TITLE_SIZE)
        ax_mask.set_title("Radiologist: " + "   ".join(f"{LEVEL_LABELS[l.level]} {l.ref_diameter_mm:.1f} mm" for l in lines.itertuples()), fontsize=MRI_TITLE_SIZE)
    fig.suptitle(f"{case}: radiologist's measurements and the SPIDER canal mask", fontsize=MRI_SUPTITLE_SIZE)
    fig.legend(handles=[mask_handle(), line_handle(RADIOLOGIST_COLOR, "Radiologist")], loc="outside lower center", ncol=2, fontsize=7)
    save(fig, path, MRI_DPI)


def slice_selection_figure(case, case_data, reference_of_case, locations_of_case, path):
   
    mask, spacing = case_data["mask"], case_data["spacing"]
    pixel_area = spacing[1] * spacing[2]
    slices = np.arange(mask.shape[0])
    chosen = locations_of_case[locations_of_case["level_strategy"] == "radiologist"]
    fig, (ax_all, ax_level) = plt.subplots(1, 2, figsize=(PLOT_WIDTH, 3.4), sharex=True)
    area_mm2 = canal_area_per_slice(mask) * pixel_area
    ax_all.bar(slices, area_mm2, 0.7, color="#dcdcdc", edgecolor=OUTLINE_COLOR, linewidth=OUTLINE_WIDTH)
    for strategy in ("middle", "max_canal_area"):
        slice_index = chosen[chosen["slice_strategy"] == strategy]["slice"].dropna()
        if len(slice_index):
            s = int(slice_index.iloc[0])
            ax_all.plot(s, area_mm2[s], marker=SLICE_STRATEGY_MARKERS[strategy], linestyle="", markersize=6,
                        markerfacecolor=SLICE_STRATEGY_COLORS[strategy], markeredgecolor="black",
                        markeredgewidth=OUTLINE_WIDTH, label=f"{SLICE_LABELS[strategy]} (slice {s})", zorder=3)
    ax_all.set_ylabel("Canal area (mm²)")
    ax_all.set_title("Whole canal on each slice")
    styles = {"L1-L2": "-", "L3-L4": "--", "L5-S1": ":"}
    per_level = chosen[chosen["slice_strategy"] == "max_canal_area_level"]
    for row in per_level.itertuples():
        height = disc_level_height(mask, spacing, row.level)     
        if pd.isna(row.slice) or height is None:
            continue
        window = DISC_SPACE_HEIGHT_MM[row.level]
        k_low = max(0, int(np.ceil((height - window) / spacing[2])))
        k_high = min(mask.shape[2] - 1, int(np.floor((height + window) / spacing[2])))
        level_area = canal_area_per_slice(mask, (k_low, k_high)) * pixel_area
        ax_level.plot(slices, level_area, color="black", linestyle=styles[row.level], linewidth=0.9,
                      label=f"{LEVEL_LABELS[row.level]} (±{window:.1f} mm): slice {int(row.slice)}")
        ax_level.plot(int(row.slice), level_area[int(row.slice)], marker=SLICE_STRATEGY_MARKERS["max_canal_area_level"],
                      linestyle="", markersize=6, markerfacecolor=SLICE_STRATEGY_COLORS["max_canal_area_level"],
                      markeredgecolor="black", markeredgewidth=OUTLINE_WIDTH, zorder=3)
    ax_level.set_ylabel("Canal area near the level (mm²)")
    ax_level.set_title("Canal near each level (▼ chosen slice)")
    for ax in (ax_all, ax_level):
        for slice_index in sorted(reference_of_case["slice_ref"].unique()):
            ax.plot(slice_index, 0, marker="^", color=RADIOLOGIST_COLOR, markersize=6, clip_on=False, linestyle="")
        ax.set_xlabel(f"Sagittal slice ({spacing[0]:.1f} mm apart)")
        used = slices[area_mm2 > 0]
        ax.set_xlim(used.min() - 1.5, used.max() + 1.5)
        ax.set_ylim(bottom=0)
    radiologist = ", ".join(f"{LEVEL_LABELS[l.level]} {l.slice_ref}" for l in reference_of_case.itertuples())
    ax_all.plot([], [], marker="^", color=RADIOLOGIST_COLOR, linestyle="", label=f"Radiologist: {radiologist}")
    for ax in (ax_all, ax_level):
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=6.5)
    fig.suptitle(f"{case}: slice selection ({mask.shape[0]} sagittal slices)", fontsize=MRI_SUPTITLE_SIZE)
    fig.tight_layout()
    save(fig, path)


def level_localization_figure(case, case_data, locations_of_case, bands_of_case, reference_of_case, path):

    spacing = case_data["spacing"][1:]
    chosen = locations_of_case[locations_of_case["slice"].notna()]
    slices = sorted(chosen["slice"].astype(int).unique())
    n_columns = min(len(slices), 3)
    n_rows = int(np.ceil(len(slices) / n_columns))
    fig, axes = plt.subplots(n_rows, n_columns, squeeze=False, layout="constrained", 
        figsize=(n_columns * MRI_PANEL_WIDTH, n_rows * (panel_height(case_data) + 0.6) + 1.0))
    for ax in axes.ravel()[len(slices):]:
        ax.axis("off")
    for ax, slice_index in zip(axes.ravel(), slices):
        canal = case_data["mask"][slice_index] == CANAL_LABEL
        show_slice(ax, case_data["image"][slice_index], spacing, canal)
        draw_band_limits(ax, bands_of_case[(bands_of_case["slice"] == slice_index)
                                           & (bands_of_case["status"] == "ok")], canal, spacing)
        on_slice = chosen[(chosen["slice"].astype(int) == slice_index) & (chosen["status"] == "ok")]
        on_slice = on_slice.drop_duplicates(["level", "level_strategy"])
        for loc in on_slice[on_slice["level_strategy"] == "narrowest"].itertuples():
            draw_search_range(ax, loc)
        for loc in on_slice[on_slice["level_strategy"] == "disc_plane"].itertuples():
            draw_disc_plane(ax, loc)
        for line in reference_of_case[reference_of_case["slice_ref"] == slice_index].itertuples():
            draw_radiologist_line(ax, line)
        for loc in on_slice.sort_values("level_strategy", key=lambda s: s == "radiologist").itertuples():
            draw_level_point(ax, loc)            
        users = []
        for strategy in SLICE_STRATEGIES:
            levels = chosen[(chosen["slice_strategy"] == strategy) & (chosen["slice"].astype(int) == slice_index)]
            levels = [level for level in LEVELS if level in set(levels["level"])]
            if levels:
                users.append(SLICE_LABELS[strategy] + ("" if len(levels) == len(reference_of_case) else
                                                       " (" + ", ".join(LEVEL_LABELS[l] for l in levels) + ")"))
        ax.set_title(textwrap.fill(f"Slice {slice_index}, chosen by: " + "; ".join(users), 70),
                     fontsize=MRI_TITLE_SIZE)
    fig.suptitle(f"{case}: level localization on every slice chosen by a slice strategy", fontsize=MRI_SUPTITLE_SIZE)
    localization_legend(fig)
    save(fig, path, MRI_DPI)


def methods_figure(case, case_data, rows_on_slice, reference_of_case, condition, slice_index, path):
    
    spacing = case_data["spacing"][1:]
    canal = case_data["mask"][slice_index] == CANAL_LABEL
    levels = [level for level in LEVELS if level in set(rows_on_slice["level"])]
    lines_on_slice = reference_of_case[(reference_of_case["slice_ref"] == slice_index) & reference_of_case["level"].isin(levels)]
    fig, axes = plt.subplots(2, 3, figsize=(3 * MRI_PANEL_WIDTH, 2 * (panel_height(case_data) + 0.3) + 1.1), layout="constrained")
    for ax, method in zip(axes.ravel(), METHODS):
        show_slice(ax, case_data["image"][slice_index], spacing, canal)
        of_method = rows_on_slice[rows_on_slice["method"] == method].sort_values("level")
        successful = of_method[of_method["status"] == "ok"]
        if method == "CN":
            for m in successful.itertuples():
                draw_centerline(ax, canal, np.array([m.level_y, m.level_z]), spacing)
        for m in successful.itertuples():
            draw_measurement(ax, m)
        for line in lines_on_slice.itertuples():
            draw_radiologist_line(ax, line)
        ax.set_title(f"{method}: {METHOD_NAMES[method]}\n{level_results(of_method)}", fontsize=MRI_TITLE_SIZE)
    slice_strategy, level_strategy = condition
    fig.suptitle(f"{case}, slice {slice_index}: {SLICE_LABELS[slice_strategy]} + {LEVEL_STRATEGY_LABELS[level_strategy]}"
                 f"\n{radiologist_slice_note(reference_of_case, levels, slice_index, case_data['spacing'][0])}"
                 "\nPanel titles: diameter in mm (method − radiologist)", fontsize=MRI_SUPTITLE_SIZE)
    methods_legend(fig)
    save(fig, path, MRI_DPI)


def geometry_key(rows):
    columns = ["level", "method", "status", "diameter_mm", "p1_y", "p1_z", "p2_y", "p2_z", "a_y", "a_z", "qa_y",
               "qa_z", "b_y", "b_z", "qb_y", "qb_z", "center_y", "center_z", "radius_mm", "level_y", "level_z"]
    return rows.sort_values(["level", "method"])[columns].round(4).astype(str).to_csv(index=False)


def methods_file_name(case, condition, slice_index):
    return f"{case}_methods_slice-{SLICE_TAGS[condition[0]]}_level-{LEVEL_TAGS[condition[1]]}_s{slice_index:02d}.png"


def make_case_figures(df, reference, locations, bands, images, masks, figures_folder, img_cases):
    index = []
    for case in img_cases:
        case_folder = Path(figures_folder) / case
        case_folder.mkdir(parents=True, exist_ok=True)
        for old_file in case_folder.glob("*.png"):        
            old_file.unlink()
        case_data = load_case(case, images, masks)
        reference_of_case = reference[reference["case"] == case]
        locations_of_case = locations[locations["case"] == case]
        about = {"case": case, "radiologist_slices": ", ".join(f"{l.level}: {l.slice_ref}" for l in reference_of_case.itertuples())}
        path = case_folder / f"{case}_radiologist.png"
        radiologist_figure(case, case_data, reference_of_case, path)
        index.append({**about, "figure": "radiologist", "file": f"{case}/{path.name}"})
        path = case_folder / f"{case}_slice-selection.png"
        slice_selection_figure(case, case_data, reference_of_case, locations_of_case, path)
        index.append({**about, "figure": "slice selection", "file": f"{case}/{path.name}"})
        path = case_folder / f"{case}_level-localization.png"
        level_localization_figure(case, case_data, locations_of_case, bands[bands["case"] == case],
                                  reference_of_case, path)
        index.append({**about, "figure": "level localization", "file": f"{case}/{path.name}"})

        drawn = {}                                         
        for condition in FIGURE_CONDITIONS:
            rows = of_condition(df[df["case"] == case], *condition)
            for slice_index in sorted(rows[rows["status"] == "ok"]["slice"].astype(int).unique()):
                rows_on_slice = rows[(rows["status"] != "not measured") & (rows["slice"] == slice_index)]
                key = (slice_index, geometry_key(rows_on_slice))
                file_name = methods_file_name(case, condition, slice_index)
                record = {**about, "figure": "methods", "slice_strategy": condition[0], "level_strategy": condition[1],
                          "slice": slice_index, "levels": ", ".join(sorted(rows_on_slice["level"].unique()))}
                if key in drawn:
                    index.append({**record, "file": drawn[key], "identical_to_figure_of": drawn[key]})
                    continue
                methods_figure(case, case_data, rows_on_slice, reference_of_case, condition, slice_index,
                               case_folder / file_name)
                drawn[key] = f"{case}/{file_name}"
                index.append({**record, "file": drawn[key]})
            not_measured = rows[rows["status"] == "not measured"].drop_duplicates("level")
            for row in not_measured.itertuples():
                index.append({**about, "figure": "methods: not measured", "slice_strategy": condition[0],
                              "level_strategy": condition[1], "levels": row.level, "file": "",
                              "note": row.failure_reason})
        print(f"{case}: figures done", flush=True)
    index = pd.DataFrame(index, columns=["case", "figure", "slice_strategy", "level_strategy", "slice", "levels",
                                         "radiologist_slices", "file", "identical_to_figure_of", "note"])
    index.to_csv(Path(figures_folder) / "index.csv", index=False)
    return index
