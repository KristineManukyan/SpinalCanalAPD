from pathlib import Path
import matplotlib.image
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scripts.geometry import (BOUNDARY_VALUE, boundary_points, canal_part_at_point, centerline, centerline_direction, chord, mask_value, nearest_point, point_on_centerline)
from scripts.evaluation import CONDITION, of_condition, read_measurements
from scripts.localization import DISC_SPACE_HEIGHT_MM, disc_level_height
from scripts.methods import METHODS
from scripts.preprocess import CANAL_LABEL, disk_index_to_lps_index, load_case, same_grid, to_array

TOLERANCE_MM = 1e-6
BOUNDARY_TOLERANCE = 0.02       # the interpolated mask at a chord endpoint must be 0.5 +- 0.02

def check_geometry(img_cases, images, masks, n_voxels=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for case in img_cases:
        case_data = load_case(case, images, masks)
        image_disk, image_lps = case_data["image_disk"], case_data["image_lps"]
        array_disk = sitk.GetArrayFromImage(image_disk)          # [k, j, i] 
        array_lps = to_array(image_lps)                           # [i, j, k]
        largest_position_error, same_values = 0.0, True

        for voxel in rng.integers(0, image_disk.GetSize(), size=(n_voxels, 3)):
            new_voxel = np.rint(disk_index_to_lps_index(case_data, voxel)).astype(int)
            position_disk = np.array(image_disk.TransformIndexToPhysicalPoint([int(v) for v in voxel]))
            position_lps = np.array(image_lps.TransformIndexToPhysicalPoint([int(v) for v in new_voxel]))
            largest_position_error = max(largest_position_error, float(np.linalg.norm(position_disk - position_lps)))
            same_values &= bool(array_disk[voxel[2], voxel[1], voxel[0]] == array_lps[tuple(new_voxel)])

        mask_disk = sitk.ReadImage(str(Path(masks) / f"{case}.mha"))
        spacing_kept = bool(np.allclose(sorted(image_disk.GetSpacing()), sorted(case_data["spacing"])))
        row = {"case": case, "orientation_on_disk": case_data["orientation_on_disk"],
               "max_position_error_mm": largest_position_error, "same_grey_values": same_values,
               "spacing_kept": spacing_kept, "mask_on_image_grid": same_grid(mask_disk, image_disk),
               "mask_same_shape_as_image": case_data["mask"].shape == case_data["image"].shape,
               "canal_label_present": bool((case_data["mask"] == CANAL_LABEL).any())}
        row["passed"] = bool(largest_position_error < 1e-3 and same_values and spacing_kept and row["mask_same_shape_as_image"] and row["canal_label_present"])
        rows.append(row)
    return pd.DataFrame(rows)


def run_length(values, index):
    if not values[index]:
        return 0
    start, end = index, index
    while start > 0 and values[start - 1]:
        start -= 1
    while end < len(values) - 1 and values[end + 1]:
        end += 1
    return end - start + 1


def check_pixel_units(reference, images, masks):
    rows = []
    for case, lines in reference.groupby("case", sort=False):
        case_data = load_case(case, images, masks)
        spacing = case_data["spacing"][1:]
        for line in lines.itertuples():
            canal = case_data["mask"][line.slice_ref] == CANAL_LABEL
            canal_part, point, _ = canal_part_at_point(canal, np.array([line.mid_y, line.mid_z]), spacing)

            if canal_part is None:
                rows.append({"case": case, "level": line.level, "passed": None, "note": "no canal at the level"})
                continue
            j, k = np.rint(point / spacing).astype(int)
            if not canal_part[j, k]:
                rows.append({"case": case, "level": line.level, "passed": None, "note": "level point not on a canal pixel"})
                continue

            pixel_center = np.array([j, k]) * spacing
            whole_slice_mm = 1000.0                       # search the boundary over the entire slice
            along_row = chord(canal_part, pixel_center, (1, 0), spacing, whole_slice_mm)["diameter_mm"]
            along_column = chord(canal_part, pixel_center, (0, 1), spacing, whole_slice_mm)["diameter_mm"]
            pixels_in_row, pixels_in_column = run_length(canal_part[:, k], j), run_length(canal_part[j, :], k)
            rows.append({"case": case, "level": line.level, "dj_mm": spacing[0], "dk_mm": spacing[1],
                         "pixels_in_row": pixels_in_row, "chord_row_mm": along_row,
                         "expected_row_mm": pixels_in_row * spacing[0],
                         "pixels_in_column": pixels_in_column, "chord_column_mm": along_column,
                         "expected_column_mm": pixels_in_column * spacing[1],
                         "passed": bool(abs(along_row - pixels_in_row * spacing[0]) < TOLERANCE_MM and abs(along_column - pixels_in_column * spacing[1]) < TOLERANCE_MM),
                         "note": ""})
    return pd.DataFrame(rows)



def largest_gap_deg(points, center):
    angles = np.sort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))
    gaps = np.diff(np.concatenate([angles, angles[:1] + 2 * np.pi]))
    return float(np.degrees(gaps.max()))

def check_one_measurement(m, canal_part, spacing):
    p1, p2 = np.array([m.p1_y, m.p1_z]), np.array([m.p2_y, m.p2_z])
    if m.method in ("HZ", "CN", "DP"):
        endpoint_values = mask_value(canal_part, np.array([p1, p2]), spacing)
        result = {"length_error_mm": abs(np.linalg.norm(p2 - p1) - m.diameter_mm),
                  "endpoint_mask_deviation": float(np.abs(endpoint_values - BOUNDARY_VALUE).max())}
        passed = result["length_error_mm"] < TOLERANCE_MM and result["endpoint_mask_deviation"] < BOUNDARY_TOLERANCE
        if m.method == "HZ":
            passed = passed and abs(p2[1] - p1[1]) < TOLERANCE_MM        
        result["passed"] = passed
        return result

    boundary = boundary_points(canal_part, spacing)
    if m.method == "IC":
        center = np.array([m.center_y, m.center_z])
        _, distance_to_boundary = nearest_point(boundary, center)
        result = {"length_error_mm": abs(2 * m.radius_mm - m.diameter_mm),
                  "radius_vs_boundary_mm": abs(distance_to_boundary - m.radius_mm),
                  "center_inside": bool(mask_value(canal_part, center, spacing)[0] >= BOUNDARY_VALUE)}
        result["passed"] = (result["length_error_mm"] < TOLERANCE_MM 
                            and result["center_inside"]
                            and result["radius_vs_boundary_mm"] < TOLERANCE_MM)
        return result

    if m.method == "WD":
        a, b = np.array([m.a_y, m.a_z]), np.array([m.b_y, m.b_z])
        qa, qb = np.array([m.qa_y, m.qa_z]), np.array([m.qb_y, m.qb_z])
        spline, z_range = centerline(canal_part, spacing)
        center = point_on_centerline(spline, z_range, np.array([m.level_y, m.level_z]))
        tangent = centerline_direction(spline, center[1])
        result = {"length_error_mm": abs((np.linalg.norm(qa - a) + np.linalg.norm(qb - b)) / 2 - m.diameter_mm),
                  "wall_points_off_boundary_mm": max(nearest_point(boundary, p)[1] for p in (a, b, qa, qb)),
                  "a_b_distance_from_level_mm": max(abs((a - center) @ tangent), abs((b - center) @ tangent)),
                  "a_anterior_of_b": bool(a[0] < b[0])}
        result["passed"] = (result["length_error_mm"] < TOLERANCE_MM 
                            and result["a_anterior_of_b"]
                            and result["wall_points_off_boundary_mm"] < TOLERANCE_MM
                            and result["a_b_distance_from_level_mm"] <= 0.5)
        return result

    # CC
    center = np.array([m.center_y, m.center_z])
    spline, z_range = centerline(canal_part, spacing)
    line_point = point_on_centerline(spline, z_range, np.array([m.level_y, m.level_z]))
    tangent = centerline_direction(spline, line_point[1])
    in_band = ((np.abs((boundary - line_point) @ tangent) <= m.band_half_length_mm) & (np.linalg.norm(boundary - line_point, axis=1) <= 15.0))
    band = boundary[in_band]
    distances = np.linalg.norm(band - center, axis=1)
    on_circle = band[np.abs(distances - m.radius_mm) < 1e-6]
    support = np.array([[m.s1_y, m.s1_z], [m.s2_y, m.s2_z], [m.s3_y, m.s3_z]])
    support = support[np.isfinite(support[:, 0])]
    result = {"length_error_mm": abs(2 * m.radius_mm - m.diameter_mm),
              "band_outside_circle_mm": float(max(0.0, distances.max() - m.radius_mm)),
              "support_off_circle_mm": float(np.abs(np.linalg.norm(support - center, axis=1) - m.radius_mm).max()),
              "largest_gap_on_circle_deg": largest_gap_deg(on_circle, center) if len(on_circle) else np.nan}
    result["passed"] = (result["length_error_mm"] < TOLERANCE_MM 
                        and result["band_outside_circle_mm"] < TOLERANCE_MM
                        and result["support_off_circle_mm"] < TOLERANCE_MM 
                        and len(support) >= 2
                        and result["largest_gap_on_circle_deg"] <= 180 + 1e-6)
    return result


def check_measurements(measurements, images, masks):
    rows = []
    successful = measurements[measurements["status"] == "ok"]
    for case, of_case in successful.groupby("case", sort=False):
        case_data = load_case(case, images, masks)
        spacing = case_data["spacing"][1:]
        for m in of_case.itertuples():
            canal = case_data["mask"][int(m.slice)] == CANAL_LABEL
            canal_part, _, _ = canal_part_at_point(canal, np.array([m.level_y, m.level_z]), spacing)
            result = check_one_measurement(m, canal_part, spacing)
            rows.append({"case": case, "level": m.level, "slice_strategy": m.slice_strategy, "level_strategy": m.level_strategy, "method": m.method, **result})
    return pd.DataFrame(rows)


def check_locations(tables_folder, images, masks):
    locations = pd.read_csv(Path(tables_folder) / "locations.csv")
    rows = []
    for case, of_case in locations.groupby("case", sort=False):
        case_data = load_case(case, images, masks)
        mask, spacing = case_data["mask"], case_data["spacing"]
        canal = mask == CANAL_LABEL
        area = np.count_nonzero(canal, axis=(1, 2))
        n_slices = mask.shape[0]
        for loc in of_case[of_case["slice"].notna()].itertuples():
            s = int(loc.slice)
            if loc.slice_strategy == "radiologist":
                slice_ok = s == loc.slice_ref
            elif loc.slice_strategy == "middle":
                middle = [n_slices // 2] if n_slices % 2 else [n_slices // 2 - 1, n_slices // 2]
                slice_ok = s in middle and area[s] == max(area[m] for m in middle)
            elif loc.slice_strategy == "max_canal_area":
                slice_ok = area[s] == area.max()
            else:
                height = disc_level_height(mask, spacing, loc.level)
                window = DISC_SPACE_HEIGHT_MM[loc.level]
                k = np.arange(mask.shape[2]) * spacing[2]
                rows_in_window = (k >= height - window - 1e-9) & (k <= height + window + 1e-9)
                area_in_window = np.count_nonzero(canal[:, :, rows_in_window], axis=(1, 2))
                slice_ok = area_in_window[s] == area_in_window.max()

            row = {"case": case, "level": loc.level, "slice_strategy": loc.slice_strategy, "level_strategy": loc.level_strategy, "slice_ok": bool(slice_ok)}
            if loc.status == "ok":
                point = np.array([loc.level_y, loc.level_z])
                canal_part, _, _ = canal_part_at_point(canal[s], point, spacing[1:])
                spline, z_range = centerline(canal_part, spacing[1:])
                row["inside_canal"] = bool(mask_value(canal[s], point, spacing[1:])[0] >= BOUNDARY_VALUE)
                row["distance_from_centerline_mm"] = abs(float(spline(point[1])) - point[0])

                if loc.level_strategy == "radiologist":
                    row["height_error_mm"] = abs(point[1] - loc.z_ref)
                    point_ok = row["height_error_mm"] < 1e-6 or (row["inside_canal"] and row["height_error_mm"] <= 3)

                elif loc.level_strategy == "disc_plane":
                    normal = np.array([-loc.disc_axis_z, loc.disc_axis_y])
                    row["distance_from_disc_plane_mm"] = abs(normal @ (point - [loc.disc_center_y, loc.disc_center_z]))
                    point_ok = row["distance_from_disc_plane_mm"] < 0.01

                # narrowest, between the lowest and the highest line of the disc
                else:                    
                    normal = np.array([loc.disc_normal_y, loc.disc_normal_z])
                    offset = normal @ (point - [loc.disc_center_y, loc.disc_center_z])
                    row["offset_in_disc_mm"] = offset
                    point_ok = loc.disc_lowest_offset_mm - 0.01 <= offset <= loc.disc_highest_offset_mm + 0.01
                on_centerline = row["distance_from_centerline_mm"] < 1e-6 or loc.level_strategy == "radiologist"
                row["passed"] = bool(slice_ok and row["inside_canal"] and on_centerline and point_ok)
            else:
                row["passed"] = bool(slice_ok)
            rows.append(row)
    return pd.DataFrame(rows)


def check_three_band(tables_folder, images, masks):
    bands = pd.read_csv(Path(tables_folder) / "three_band_estimates.csv")
    bands = bands[bands["status"] == "ok"]
    order = {"L5-S1": 0, "L3-L4": 1, "L1-L2": 2}
    rows = []
    for case, of_case in bands.groupby("case", sort=False):
        case_data = load_case(case, images, masks)
        dj, dk = case_data["spacing"][1:]
        for band in of_case.itertuples():
            canal = case_data["mask"][int(band.slice)] == CANAL_LABEL
            canal_rows = [k for k in range(canal.shape[1]) if canal[:, k].any()]
            bottom, top = (canal_rows[0] - 0.5) * dk, (canal_rows[-1] + 0.5) * dk
            height = (top - bottom) / 3
            expected_low = bottom + order[band.level] * height
            widths = [np.count_nonzero(canal[:, k]) * dj for k in canal_rows if band.z_low <= k * dk < band.z_high]
            value = np.mean(widths) if band.statistic == "band_mean" else np.median(widths)
            passed = (abs(band.z_low - expected_low) < TOLERANCE_MM 
                      and abs(band.z_high - band.z_low - height) < TOLERANCE_MM
                      and len(widths) == band.n_rows 
                      and abs(value - band.diameter_mm) < TOLERANCE_MM)
            rows.append({"case": case, 
                         "level": band.level, 
                         "slice_strategy": band.slice_strategy,
                         "statistic": band.statistic, 
                         "recomputed_mm": value, 
                         "stored_mm": band.diameter_mm,
                         "passed": bool(passed)})
    return pd.DataFrame(rows)


def check_summary_tables(tables_folder):
    tables_folder = Path(tables_folder)
    df = read_measurements(tables_folder / "measurements.csv")
    reference = pd.read_csv(tables_folder / "reference_lines.csv")
    overall = pd.read_csv(tables_folder / "agreement_overall.csv")
    by_level = pd.read_csv(tables_folder / "agreement_by_level.csv")
    completeness = pd.read_csv(tables_folder / "completeness.csv")
    rows = []

    expected = reference[["case", "level"]].drop_duplicates()
    counts = df.groupby(["case", "level"] + CONDITION + ["method"]).size()
    n_conditions = df[CONDITION].drop_duplicates().shape[0]
    rows.append({"check": "every series-level-condition-method combination appears exactly once",
                 "passed": bool(len(counts) == len(expected) * n_conditions * len(METHODS) and (counts == 1).all())})
    merged = df.merge(reference, on=["case", "level"], suffixes=("", "_reference"))
    rows.append({"check": "measurements are matched to the radiologist by series and level",
                 "passed": bool(len(merged) == len(df) and np.allclose(merged["ref_diameter_mm"], merged["ref_diameter_mm_reference"]))})
    successful = df[df["status"] == "ok"]
    rows.append({"check": "signed error = diameter - radiologist; absolute error = |signed error|",
                 "passed": bool(np.allclose(successful["error_mm"],
                                            successful["diameter_mm"] - successful["ref_diameter_mm"])
                                and np.allclose(successful["abs_error_mm"], successful["error_mm"].abs()))})
    radiologist_slice = df[df["slice_strategy"] == "radiologist"].merge(reference, on=["case", "level"])
    rows.append({"check": "radiologist slice strategy: measured on the radiologist's slice",
                 "passed": bool((radiologist_slice["slice"] == radiologist_slice["slice_ref"]).all())})
    rows.append({"check": "failed and not measured rows have no diameter",
                 "passed": bool(df[df["status"] != "ok"]["diameter_mm"].isna().all())})

    for (slice_strategy, level_strategy, method), group in df.groupby(CONDITION + ["method"]):
        ok = group[group["status"] == "ok"]
        table_row = overall[(overall["sample"] == "all successful") & (overall["slice_strategy"] == slice_strategy)
                            & (overall["level_strategy"] == level_strategy) & (overall["method"] == method)]
        recomputed = {"n": len(ok), "mae_mm": ok["error_mm"].abs().mean(), "bias_mm": ok["error_mm"].mean(),
                      "rmse_mm": np.sqrt((ok["error_mm"] ** 2).mean()),
                      "within_1mm_pct": 100 * (ok["error_mm"].abs() <= 1).mean()}
        same = len(table_row) == 1 and all(abs(table_row.iloc[0][key] - value) < 1e-3 for key, value in recomputed.items())
        complete_row = completeness[(completeness["slice_strategy"] == slice_strategy)
                                    & (completeness["level_strategy"] == level_strategy)
                                    & (completeness["method"] == method)].iloc[0]
        same_counts = (complete_row["successful"] == len(ok)
                       and complete_row["failed"] == (group["status"] == "failed").sum()
                       and complete_row["not_measured"] == (group["status"] == "not measured").sum()
                       and complete_row["expected"] == len(expected))
        rows.append({"check": f"agreement and completeness of {method}, {slice_strategy} slice, {level_strategy} level",
                     "passed": bool(same and same_counts)})

    matched = overall[overall["sample"] == "matched"]
    rows.append({"check": "matched sample has the same number of levels for every method in a condition",
                 "passed": bool(matched.groupby(CONDITION)["n"].nunique().eq(1).all())})
    level_sums = by_level.groupby(["sample"] + CONDITION + ["method"])["n"].sum()
    overall_n = overall.set_index(["sample"] + CONDITION + ["method"])["n"]
    rows.append({"check": "per-level counts add up to the overall counts",
                 "passed": bool((level_sums.reindex(overall_n.index) == overall_n).all())})
    return pd.DataFrame(rows)



EXPECTED_TABLES = ["annotation_validation", "selected_images", "reference_lines", "measurements", "locations",
                   "three_band_estimates", "radiologist_line_on_mask", "disc_heights", "sensitivity_measurements",
                   "completeness", "agreement_overall", "agreement_by_level", "method_differences", "strategy_differences", 
                   "error_direction", "slice_selection", "level_localization", "three_band", "pipeline_summary", "failures", 
                   "direction_and_boundary", "disc_height_validation", "case_overview", "method_complexity", "largest_errors", 
                   "case_selection", "thesis_cases", "flagged_measurements", "sensitivity", "checks_geometry", "checks_pixel_units", 
                   "checks_measurements", "checks_locations", "checks_three_band", "checks_summary_tables"]
EXPECTED_PLOTS = ["measurement_methods_mae", "signed_error", "bland_altman_reference", "slice_selection",
                  "level_localization", "automatic_pipelines", "method_complexity"]


def png_is_valid(path):
    try:
        pixels = matplotlib.image.imread(path)
    except Exception:
        return False
    return pixels.ndim == 3 and pixels.shape[0] > 100 and pixels.shape[1] > 100 and pixels.std() > 0.01


def check_outputs(folders, img_cases):
    from scripts.visualization import FIGURE_CONDITIONS, methods_file_name
    rows = []
    for name in EXPECTED_TABLES:
        suffix = ".txt" if name == "selected_images" else ".csv"
        path = folders["tables"] / (name + suffix)
        rows.append({"kind": "table", "file": path.name, "passed": path.exists() and path.stat().st_size > 0})
    for name in EXPECTED_PLOTS:
        path = folders["plots"] / f"{name}.png"
        rows.append({"kind": "plot", "file": path.name, "passed": path.exists() and png_is_valid(path)})

    measurements = read_measurements(folders["tables"] / "measurements.csv")
    index_path = folders["figures"] / "index.csv"
    rows.append({"kind": "figure index", "file": "figures/index.csv", "passed": index_path.exists()})
    index = pd.read_csv(index_path) if index_path.exists() else pd.DataFrame(columns=["case", "file"])
    index = index.fillna("")
    for case in img_cases:
        expected = {f"{case}_radiologist.png", f"{case}_slice-selection.png", f"{case}_level-localization.png"}
        n_slices_drawn = 0
        for condition in FIGURE_CONDITIONS:
            successful = of_condition(measurements, *condition)
            successful = successful[(successful["case"] == case) & (successful["status"] == "ok")]
            for slice_index in sorted(successful["slice"].astype(int).unique()):
                n_slices_drawn += 1
                listed = index[(index["case"] == case) 
                               & (index["figure"] == "methods")
                               & (index["slice_strategy"] == condition[0]) 
                               & (index["level_strategy"] == condition[1])
                               & (pd.to_numeric(index["slice"], errors="coerce") == slice_index)]
                if len(listed) == 1 and listed.iloc[0]["identical_to_figure_of"] == "":
                    expected.add(methods_file_name(case, condition, slice_index))
                rows.append({"kind": "methods figure listed", 
                            "file": f"{case} {condition} slice {slice_index}",
                             "passed": len(listed) == 1 and listed.iloc[0]["file"] != ""})
        for file_name in sorted(expected):
            path = folders["figures"] / case / file_name
            rows.append({"kind": "MRI figure", "file": f"{case}/{file_name}",
                         "passed": path.exists() and png_is_valid(path)})
        found = {p.name for p in (folders["figures"] / case).glob("*.png")}
        rows.append({"kind": "MRI figure folder: exactly the expected files", "file": case,
                     "passed": found == expected})
    return pd.DataFrame(rows)
