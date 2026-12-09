import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage
from scripts import checks, evaluation, localization, visualization
from scripts.evaluation import read_measurements
from scripts.geometry import canal_part_at_point, centerline, chord, distance_to_canal_end, failed
from scripts.localization import LEVEL_STRATEGIES, SLICE_STRATEGIES
from scripts.methods import MEASURE, METHODS
from scripts.preprocess import (CANAL_LABEL, LEVELS, is_disc, load_case, nearest_disc_label, radiologist_lines, read_annotations, slice_point_to_lps)


def result_folders(results_final):
    folders = {name: Path(results_final) / name for name in ("figures", "tables", "plots")}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    return folders


def measure_at_point(case_data, slice_index, level_point, method_parameters=None, canal_shift=0, methods=METHODS):

    spacing = case_data["spacing"][1:]
    canal = case_data["mask"][slice_index] == CANAL_LABEL
    if canal_shift == -1:
        canal = ndimage.binary_erosion(canal)
    elif canal_shift == 1:
        canal = ndimage.binary_dilation(canal)
    discs = is_disc(case_data["mask"][slice_index])

    canal_part, point, moved_or_reason = canal_part_at_point(canal, level_point, spacing)
    if canal_part is None:
        return {"status": "not measured", "reason": moved_or_reason}, {}
    spline, z_range = centerline(canal_part, spacing)
    info = {"status": "ok", "point": point, "level_point_moved_mm": moved_or_reason,
            "distance_to_canal_end_mm": distance_to_canal_end(spline, z_range, point) if spline is not None else np.nan}
    results = {}
    for method in methods:
        start = time.perf_counter()
        results[method] = MEASURE[method](canal_part, point, spacing, discs, **(method_parameters or {}).get(method, {}))
        results[method]["seconds"] = time.perf_counter() - start
    return info, results


def measurement_rows(case_data, line, slice_strategy, level_strategy, slice_index, level_point, reason=""):
    about = {"case": line["case"], "patient": line["case"].split("_")[0], "level": line["level"],
             "slice_strategy": slice_strategy, "level_strategy": level_strategy, "slice": slice_index,
             "ref_diameter_mm": line["ref_diameter_mm"]}
    if not reason:
        info, results = measure_at_point(case_data, slice_index, level_point)
        reason = info.get("reason", "")
    if reason:
        return [{**about, "method": method, "status": "not measured", "failure_reason": reason} for method in METHODS]
    rows = []
    for method in METHODS:
        result = results[method]
        row = {**about, "method": method, "level_y": info["point"][0], "level_z": info["point"][1],
               "level_point_moved_mm": info["level_point_moved_mm"],
               "distance_to_canal_end_mm": info["distance_to_canal_end_mm"], **result}
        if result["status"] == "ok":
            row["error_mm"] = result["diameter_mm"] - line["ref_diameter_mm"]
            row["abs_error_mm"] = abs(row["error_mm"])
            if method in ("HZ", "CN", "DP"):    
                radiologist_angle = np.degrees(np.arctan2(line["p2_z"] - line["p1_z"], line["p2_y"] - line["p1_y"]))
                row["angle_to_radiologist_deg"] = float(evaluation.angle_between_lines(result["direction_deg"], radiologist_angle))
            for end in ("p1", "p2"):            
                x, y, z = slice_point_to_lps(case_data, slice_index, result[f"{end}_y"], result[f"{end}_z"])
                row[f"{end}_lps_x"], row[f"{end}_lps_y"], row[f"{end}_lps_z"] = x, y, z
        rows.append(row)
    return rows


def location_record(case_data, line, slice_strategy, level_strategy, slice_index, point, reason, frame):
    record = {"case": line["case"], "level": line["level"], "slice_strategy": slice_strategy,
              "level_strategy": level_strategy, "slice": slice_index, "slice_ref": int(line["slice_ref"]),
              "z_ref": line["mid_z"], "status": "ok" if point is not None else "failed", "failure_reason": reason}
    if slice_index is not None:
        record["slice_difference"] = int(slice_index) - int(line["slice_ref"])
        record["lateral_offset_mm"] = abs(record["slice_difference"]) * case_data["spacing"][0]
    if frame is not None:                      
        record.update(disc_source=frame["source"], disc_center_y=frame["center"][0], disc_center_z=frame["center"][1],
                      disc_axis_y=frame["axis"][0], disc_axis_z=frame["axis"][1], disc_normal_y=frame["normal"][0],
                      disc_normal_z=frame["normal"][1], disc_lowest_offset_mm=frame["lowest_offset"],
                      disc_highest_offset_mm=frame["highest_offset"])
    if point is not None:
        spacing_2d = case_data["spacing"][1:]
        record.update(level_y=point[0], level_z=point[1], height_difference_mm=point[1] - line["mid_z"])
        automatic_disc, _ = nearest_disc_label(case_data["mask"][int(slice_index)], point, spacing_2d)
        radiologist_disc, _ = nearest_disc_label(case_data["mask"][int(line["slice_ref"])], np.array([line["mid_y"], line["mid_z"]]), spacing_2d)
        record.update(nearest_disc=automatic_disc, 
                      nearest_disc_radiologist=radiologist_disc,
                      same_disc_as_radiologist=automatic_disc is not None and automatic_disc == radiologist_disc)
    return record


def radiologist_line_on_mask(case_data, line):
    spacing = case_data["spacing"][1:]
    canal = case_data["mask"][line["slice_ref"]] == CANAL_LABEL
    canal_part, point, moved_or_reason = canal_part_at_point(canal, np.array([line["mid_y"], line["mid_z"]]), spacing)
    if canal_part is None:
        result = failed(moved_or_reason)
    else:
        direction = np.array([line["p2_y"] - line["p1_y"], line["p2_z"] - line["p1_z"]])
        result = chord(canal_part, point, direction, spacing)
    return {"case": line["case"], "level": line["level"], "ref_diameter_mm": line["ref_diameter_mm"], **result}


def three_band_rows(case_data, lines, slice_strategy, slices_of_levels):
    rows = []
    for _, line in lines.iterrows():
        slice_index = slices_of_levels[line["level"]]
        bands = {} if slice_index is None else localization.three_band_split(
            case_data["mask"][slice_index] == CANAL_LABEL, case_data["spacing"][1:])
        for statistic in localization.BAND_STATISTICS:
            row = {"case": line["case"], "patient": line["case"].split("_")[0], "level": line["level"],
                   "slice_strategy": slice_strategy, "statistic": statistic, "slice": slice_index,
                   "ref_diameter_mm": line["ref_diameter_mm"], "z_ref": line["mid_z"]}
            if line["level"] in bands:
                band = bands[line["level"]]
                row.update(status="ok", diameter_mm=band[statistic], z_low=band["z_low"], z_high=band["z_high"],
                           height_difference_mm=(band["z_low"] + band["z_high"]) / 2 - line["mid_z"],
                           n_rows=band["n_rows"], error_mm=band[statistic] - line["ref_diameter_mm"])
                row["abs_error_mm"] = abs(row["error_mm"])
            else:
                row.update(status="not measured", diameter_mm=np.nan)
            rows.append(row)
    return rows


def run_measurements(annot, images, masks, tables_folder, img_cases, recompute=False):
    tables_folder = Path(tables_folder)
    if (tables_folder / "measurements.csv").exists() and not recompute:
        print("measurements.csv exists: loaded (set recompute_measurements = True to measure again)")
        return read_measurements(tables_folder / "measurements.csv")

    ann = read_annotations(annot)
    reference_rows, rows, locations, band_rows, lines_on_mask, disc_heights = [], [], [], [], [], []
    for case in img_cases:
        case_data = load_case(case, images, masks)
        mask, spacing = case_data["mask"], case_data["spacing"]
        lines = radiologist_lines(ann[ann["case"] == case], case_data)
        reference_rows.append(lines)
        for slice_strategy in SLICE_STRATEGIES:
            slices_of_levels = {}
            for _, line in lines.iterrows():
                slice_index, slice_reason = localization.choose_slice(slice_strategy, mask, spacing, line["level"], line["slice_ref"])
                slices_of_levels[line["level"]] = slice_index

                for level_strategy in LEVEL_STRATEGIES:
                    point, reason, frame = None, slice_reason, None

                    if slice_index is not None:
                        point, reason, frame = localization.find_level_point(level_strategy, mask, spacing, slice_index, line["level"], line["mid_z"])
                    locations.append(location_record(case_data, line, slice_strategy, level_strategy, slice_index,  point, reason, frame))
                    rows += measurement_rows(case_data, line, slice_strategy, level_strategy, slice_index, point,
                                             reason=("" if point is not None else "location failed: " + reason))
            band_rows += three_band_rows(case_data, lines, slice_strategy, slices_of_levels)
        for _, line in lines.iterrows():
            lines_on_mask.append(radiologist_line_on_mask(case_data, line))
        for level in LEVELS:
            disc_heights.append({"case": case, "level": level,
                                 "disc_height_mm": localization.measured_disc_height(mask, spacing, level),
                                 "literature_disc_space_height_mm": localization.DISC_SPACE_HEIGHT_MM[level]})
        print(f"{case}: measured", flush=True)

    pd.concat(reference_rows, ignore_index=True).to_csv(tables_folder / "reference_lines.csv", index=False)
    pd.DataFrame(locations).to_csv(tables_folder / "locations.csv", index=False)
    pd.DataFrame(band_rows).to_csv(tables_folder / "three_band_estimates.csv", index=False)
    pd.DataFrame(lines_on_mask).to_csv(tables_folder / "radiologist_line_on_mask.csv", index=False)
    pd.DataFrame(disc_heights).to_csv(tables_folder / "disc_heights.csv", index=False)
    measurements = evaluation.add_flags(pd.DataFrame(rows))
    measurements.to_csv(tables_folder / "measurements.csv", index=False)
    return measurements


def sensitivity_settings():
    settings = []
    for value in (0.5, 2.0, 4.0):
        settings.append(("CN centerline smoothing sigma (mm)", "CN", value, {"CN": {"sigma_mm": value}}, 0))
    for value in (1.0, 3.0, 5.0):
        settings.append(("IC search radius (mm)", "IC", value, {"IC": {"search_radius_mm": value}}, 0))
    for value in (10.0, 20.0, 30.0):
        settings.append(("WD wall window (mm)", "WD", value, {"WD": {"window_mm": value}}, 0))
    for value in (0.5, 2.0, 4.0):
        settings.append(("CC band half-length (mm)", "CC", value, {"CC": {"half_length_mm": value}}, 0))
    for shift in (-1, 1):
        for method in METHODS:
            settings.append(("canal mask eroded (-1) or dilated (+1) by one pixel", method, shift, None, shift))
    return settings


def run_sensitivity(annot, images, masks, tables_folder, img_cases):

    ann = read_annotations(annot)
    rows = []
    for case in img_cases:
        case_data = load_case(case, images, masks)
        lines = radiologist_lines(ann[ann["case"] == case], case_data)
        for _, line in lines.iterrows():
            slice_index = int(line["slice_ref"])
            point, _, _ = localization.find_level_point("radiologist", case_data["mask"], case_data["spacing"], slice_index, line["level"], line["mid_z"])
            for parameter, method, value, method_parameters, canal_shift in sensitivity_settings():
                result = {"status": "not measured", "diameter_mm": np.nan}
                if point is not None:
                    _, results = measure_at_point(case_data, slice_index, point, method_parameters, canal_shift, methods=[method])
                    result = results.get(method, result)
                rows.append({"case": case, "patient": case.split("_")[0], "level": line["level"],
                             "parameter": parameter, "method": method, "value": value,
                             "status": result["status"], "diameter_mm": result["diameter_mm"],
                             "ref_diameter_mm": line["ref_diameter_mm"],
                             "error_mm": result["diameter_mm"] - line["ref_diameter_mm"]})
            for factor in (0.5, 2.0):
                window_slice, _ = localization.max_canal_area_slice_near_level(case_data["mask"], case_data["spacing"], line["level"], factor)
                window_point = None
                if window_slice is not None:
                    window_point, _, _ = localization.find_level_point("radiologist", case_data["mask"], case_data["spacing"], window_slice, line["level"], line["mid_z"])
                results = {}
                if window_point is not None:
                    _, results = measure_at_point(case_data, window_slice, window_point)
                for method in METHODS:
                    result = results.get(method, {"status": "not measured", "diameter_mm": np.nan})
                    rows.append({"case": case, "patient": case.split("_")[0], "level": line["level"],
                                 "parameter": "slice window of max canal area per level (x literature disc height)",
                                 "method": method, "value": factor, "status": result["status"],
                                 "diameter_mm": result["diameter_mm"], "ref_diameter_mm": line["ref_diameter_mm"],
                                 "error_mm": result["diameter_mm"] - line["ref_diameter_mm"],
                                 "slice": window_slice, "slice_ref": slice_index})
    sensitivity = pd.DataFrame(rows)
    sensitivity.to_csv(Path(tables_folder) / "sensitivity_measurements.csv", index=False)
    return sensitivity


def evaluate(tables_folder):
    tables_folder = Path(tables_folder)
    sensitivity_file = tables_folder / "sensitivity_measurements.csv"
    return evaluation.write_evaluation_tables(
        df=read_measurements(tables_folder / "measurements.csv"),
        locations=pd.read_csv(tables_folder / "locations.csv"),
        bands=pd.read_csv(tables_folder / "three_band_estimates.csv"),
        line_on_mask=pd.read_csv(tables_folder / "radiologist_line_on_mask.csv"),
        disc_heights=pd.read_csv(tables_folder / "disc_heights.csv"),
        sensitivity=pd.read_csv(sensitivity_file) if sensitivity_file.exists() else None,
        reference=pd.read_csv(tables_folder / "reference_lines.csv"),
        tables_folder=tables_folder)


def run_checks(annot, images, masks, tables_folder, img_cases):

    tables_folder = Path(tables_folder)
    reference = pd.read_csv(tables_folder / "reference_lines.csv")
    measurements = read_measurements(tables_folder / "measurements.csv")
    results = {
        "checks_geometry": checks.check_geometry(img_cases, images, masks),
        "checks_pixel_units": checks.check_pixel_units(reference, images, masks),
        "checks_measurements": checks.check_measurements(measurements, images, masks),
        "checks_locations": checks.check_locations(tables_folder, images, masks),
        "checks_three_band": checks.check_three_band(tables_folder, images, masks),
        "checks_summary_tables": checks.check_summary_tables(tables_folder),
    }
    summary = {}
    for name, table in results.items():
        table.to_csv(tables_folder / f"{name}.csv", index=False)
        checked = table[table["passed"].notna()]
        summary[name] = f"{int(checked['passed'].astype(bool).sum())}/{len(checked)} passed"
        if len(checked) < len(table):
            summary[name] += f", {len(table) - len(checked)} not applicable"
    return summary


def make_plots(results_final):

    folders = result_folders(results_final)
    tables = folders["tables"]
    return visualization.make_plots(read_measurements(tables / "measurements.csv"),
                                    pd.read_csv(tables / "locations.csv"),
                                    pd.read_csv(tables / "three_band_estimates.csv"),
                                    pd.read_csv(tables / "radiologist_line_on_mask.csv"),
                                    pd.read_csv(tables / "method_complexity.csv"), folders["plots"])


def make_mri_figures(results_final, images, masks, img_cases):
    folders = result_folders(results_final)
    tables = folders["tables"]
    return visualization.make_case_figures(read_measurements(tables / "measurements.csv"),
                                           pd.read_csv(tables / "reference_lines.csv"),
                                           pd.read_csv(tables / "locations.csv"),
                                           pd.read_csv(tables / "three_band_estimates.csv"),
                                           images, masks, folders["figures"], img_cases)


def figures_of_case(results_final, case):

    index = pd.read_csv(Path(results_final) / "figures" / "index.csv").fillna("")
    of_case = index[(index["case"] == case) & (index["file"] != "") & (index["identical_to_figure_of"] == "")]

    return [Path(results_final) / "figures" / file for file in of_case["file"]]


def check_outputs(results_final, img_cases):

    folders = result_folders(results_final)
    table = checks.check_outputs(folders, img_cases)
    table.to_csv(folders["tables"] / "checks_outputs.csv", index=False)
    return f"{int(table['passed'].sum())}/{len(table)} passed"
