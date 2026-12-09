import numpy as np
import pandas as pd
from scripts.localization import DISC_SPACE_HEIGHT_MM, LEVEL_STRATEGIES, SLICE_STRATEGIES
from scripts.methods import METHODS
from scripts.preprocess import LEVELS

N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 2026
CONDITION = ["slice_strategy", "level_strategy"]
REFERENCE_CONDITION = ("radiologist", "radiologist")
DEFAULT_AUTOMATIC = ("max_canal_area_level", "disc_plane")   
PLAUSIBLE_RANGE_MM = (4.0, 25.0)      
NEAR_CANAL_END_MM = 5.0
MAX_DEVIATION_FROM_OTHER_METHODS_MM = 3.0


def read_measurements(path):
    df = pd.read_csv(path)
    df[["failure_reason", "flags"]] = df[["failure_reason", "flags"]].fillna("")
    return df

def of_condition(df, slice_strategy, level_strategy):
    return df[(df["slice_strategy"] == slice_strategy) & (df["level_strategy"] == level_strategy)]


def angle_between_lines(angle_a_deg, angle_b_deg):
    difference = (np.asarray(angle_a_deg) - np.asarray(angle_b_deg) + 90) % 180 - 90
    return np.abs(difference)


def add_flags(measurements):

    df = measurements.copy()
    keys = ["case", "level"] + CONDITION
    median_of_methods = df[df["status"] == "ok"].groupby(keys)["diameter_mm"].median()
    median = df.set_index(keys).index.map(median_of_methods)
    flags = []
    for row, median_value in zip(df.itertuples(), median):
        notes = []
        if row.level_point_moved_mm > 0:
            notes.append(f"level point moved {row.level_point_moved_mm:.1f} mm onto the canal mask")

        if row.distance_to_canal_end_mm < NEAR_CANAL_END_MM:
            notes.append(f"level point {row.distance_to_canal_end_mm:.1f} mm from the end of the canal mask")

        if row.status == "ok":
            if not PLAUSIBLE_RANGE_MM[0] <= row.diameter_mm <= PLAUSIBLE_RANGE_MM[1]:
                notes.append("diameter outside 4-25 mm")
            if abs(row.diameter_mm - median_value) > MAX_DEVIATION_FROM_OTHER_METHODS_MM:
                notes.append(f"{row.diameter_mm - median_value:+.1f} mm from the median of the six methods")
        flags.append("; ".join(notes))
    df["flags"] = flags

    return df



def bootstrap_ci(values, patients, n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):

    data = pd.DataFrame({"value": np.asarray(values, dtype=float), "patient": np.asarray(patients)}).dropna()
    per_patient = data.groupby("patient")["value"].agg(["sum", "count"])
    n_patients = len(per_patient)

    if n_patients < 3:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, n_patients, size=(n_bootstrap, n_patients))   # one row per bootstrap sample
    sums = per_patient["sum"].to_numpy()[drawn].sum(axis=1)
    counts = per_patient["count"].to_numpy()[drawn].sum(axis=1)
    low, high = np.percentile(sums / counts, [2.5, 97.5])
    return float(low), float(high)


def paired_difference(abs_error_a, abs_error_b, patients):
    difference = np.asarray(abs_error_a) - np.asarray(abs_error_b)
    low, high = bootstrap_ci(difference, patients)
    return {"n_levels": len(difference), 
        "mean_difference_mm": float(np.mean(difference)), 
        "ci_low": low,
        "ci_high": high, 
        "ci_excludes_zero": bool(high < 0 or low > 0)}

def agreement_metrics(rows):
    errors = rows["error_mm"].to_numpy()
    if len(errors) < 3:
        return {"n": len(errors)}
    sd = errors.std(ddof=1)
    metrics = {
        "n": len(errors),
        "mae_mm": np.mean(np.abs(errors)),
        "rmse_mm": np.sqrt(np.mean(errors ** 2)),
        "median_ae_mm": np.median(np.abs(errors)),
        "bias_mm": np.mean(errors),
        "sd_error_mm": sd,
        "loa_low_mm": np.mean(errors) - 1.96 * sd,          # Bland Altman 95% agreement
        "loa_high_mm": np.mean(errors) + 1.96 * sd,
        "within_1mm_pct": 100 * np.mean(np.abs(errors) <= 1),
        "within_2mm_pct": 100 * np.mean(np.abs(errors) <= 2),
    }
    metrics["mae_ci_low"], metrics["mae_ci_high"] = bootstrap_ci(np.abs(errors), rows["patient"])
    metrics["bias_ci_low"], metrics["bias_ci_high"] = bootstrap_ci(errors, rows["patient"])
    return metrics


def matched_rows(df):
    successful = df[df["status"] == "ok"]
    n_methods_ok = successful.groupby(["case", "level"] + CONDITION)["method"].transform("nunique")
    return successful[n_methods_ok == len(METHODS)]


def agreement_table(df, by_level=False):

    group_columns = CONDITION + (["level"] if by_level else []) + ["method"]
    rows = []
    for sample_name, sample in {"matched": matched_rows(df), "all successful": df[df["status"] == "ok"]}.items():
        for key, group in sample.groupby(group_columns, sort=False):
            rows.append({"sample": sample_name, **dict(zip(group_columns, key)), **agreement_metrics(group)})
    table = pd.DataFrame(rows)
    for column, order in (("slice_strategy", SLICE_STRATEGIES), 
                         ("level_strategy", LEVEL_STRATEGIES),
                          ("method", METHODS)):
        table[column] = pd.Categorical(table[column], order, ordered=True)

    return table.sort_values(["sample"] + group_columns).reset_index(drop=True)


def completeness_table(df, n_expected_levels):
    rows = []
    for (slice_strategy, level_strategy, method), group in df.groupby(CONDITION + ["method"], sort=False):
        n_ok = int((group["status"] == "ok").sum())
        n_failed = int((group["status"] == "failed").sum())
        n_not_measured = int((group["status"] == "not measured").sum())
        n_combinations = group[["case", "level"]].drop_duplicates().shape[0]
        rows.append({"slice_strategy": slice_strategy, 
                "level_strategy": level_strategy, 
                "method": method,
                "expected": n_expected_levels, 
                "attempted": n_ok + n_failed,
                "successful": n_ok,
                "failed": n_failed, 
                "not_measured": n_not_measured, 
                "success_pct": 100 * n_ok / n_expected_levels,
                "all_accounted_for": (len(group) == n_expected_levels and n_combinations == n_expected_levels and n_ok + n_failed + n_not_measured == n_expected_levels)
                })
    return pd.DataFrame(rows)


def method_difference_table(df):
    matched = matched_rows(of_condition(df, *REFERENCE_CONDITION))
    abs_errors = matched.pivot_table(index=["case", "level", "patient"], 
                                     columns="method",
                                     values="abs_error_mm").reset_index()
    rows = []
    for i, method_a in enumerate(METHODS):
        for method_b in METHODS[i + 1:]:
            result = paired_difference(abs_errors[method_a], abs_errors[method_b], abs_errors["patient"])
            rows.append({"method_a": method_a, "method_b": method_b, **result, "a_closer_pct": 100 * np.mean(abs_errors[method_a] < abs_errors[method_b])})
    return pd.DataFrame(rows)


def strategy_difference_table(df):
    successful = df[df["status"] == "ok"]
    comparisons = [("slice selection", (strategy, "radiologist"), REFERENCE_CONDITION) for strategy in SLICE_STRATEGIES[1:]]
    comparisons += [("level localization", ("radiologist", strategy), REFERENCE_CONDITION) for strategy in LEVEL_STRATEGIES[1:]]
    comparisons += [("fully automatic", (slice_strategy, level_strategy), REFERENCE_CONDITION) for slice_strategy in SLICE_STRATEGIES[1:] for level_strategy in LEVEL_STRATEGIES[1:]]
    rows = []

    for decision, condition, reference in comparisons:
        for method in METHODS:
            a = of_condition(successful, *condition)
            b = of_condition(successful, *reference)
            both = a[a["method"] == method].merge(b[b["method"] == method], on=["case", "level", "patient"], suffixes=("", "_reference"))
            result = paired_difference(both["abs_error_mm"], both["abs_error_mm_reference"], both["patient"])
            rows.append({"decision": decision, "slice_strategy": condition[0], "level_strategy": condition[1],
                         "method": method, "mae_mm": both["abs_error_mm"].mean(),
                         "mae_reference_mm": both["abs_error_mm_reference"].mean(), **result})
    return pd.DataFrame(rows)


def error_direction_table(df):

    rows = []
    for (slice_strategy, level_strategy, method), group in df[df["status"] == "ok"].groupby(CONDITION + ["method"], sort=False):
        error = group["error_mm"]
        narrow = group["ref_diameter_mm"] < 10
        rows.append({
            "slice_strategy": slice_strategy, 
            "level_strategy": level_strategy, 
            "method": method, 
            "n": len(group),
            "bias_mm": error.mean(),
            "overestimated_pct": 100 * np.mean(error > 0), 
            "underestimated_pct": 100 * np.mean(error < 0),
            "over_by_more_than_1mm_pct": 100 * np.mean(error > 1),
            "under_by_more_than_1mm_pct": 100 * np.mean(error < -1),
            "mean_overestimate_mm": error[error > 0].mean(), 
            "mean_underestimate_mm": error[error < 0].mean(),
            "bias_canal_below_10mm": error[narrow].mean(), 
            "n_canal_below_10mm": int(narrow.sum()),
            "bias_canal_10mm_or_more": error[~narrow].mean(), 
            "n_canal_10mm_or_more": int((~narrow).sum()),
        })
    return pd.DataFrame(rows)


def slice_selection_table(locations):
    slices = locations[locations["level_strategy"] == "radiologist"]       
    rows = []
    for strategy in SLICE_STRATEGIES:
        for level in LEVELS + ["all"]:
            group = slices[slices["slice_strategy"] == strategy]
            group = group if level == "all" else group[group["level"] == level]
            chosen = group[group["slice"].notna()]
            difference = chosen["slice_difference"]
            rows.append({"slice_strategy": strategy, 
                         "level": level, 
                         "expected": len(group), 
                         "chosen": len(chosen),
                         "same_slice_pct": 100 * np.mean(difference == 0),
                         "within_one_slice_pct": 100 * np.mean(difference.abs() <= 1),
                         "mean_abs_slice_difference": difference.abs().mean(),
                         "max_abs_slice_difference": difference.abs().max(),
                         "mean_lateral_offset_mm": chosen["lateral_offset_mm"].mean()})
    return pd.DataFrame(rows)


def level_localization_table(locations, bands):

    on_reference_slice = locations[locations["slice_strategy"] == "radiologist"]
    band_centers = bands[(bands["slice_strategy"] == "radiologist") & (bands["statistic"] == "band_mean")]
    band_centers = band_centers.assign(level_strategy="three_band_split", same_disc_as_radiologist=np.nan)
    rows = []
    for strategy in LEVEL_STRATEGIES + ["three_band_split"]:
        source = band_centers if strategy == "three_band_split" else on_reference_slice
        for level in LEVELS + ["all"]:
            group = source[source["level_strategy"] == strategy]
            group = group if level == "all" else group[group["level"] == level]
            found = group[group["status"] == "ok"]
            height = found["height_difference_mm"]
            rows.append({"level_strategy": strategy, 
                         "level": level, 
                         "expected": len(group), 
                         "located": len(found),
                         "failed": len(group) - len(found),
                         "median_abs_height_difference_mm": height.abs().median(),
                         "mean_abs_height_difference_mm": height.abs().mean(),
                         "mean_height_difference_mm": height.mean(),
                         "within_2mm_pct": 100 * np.mean(height.abs() <= 2),
                         "within_5mm_pct": 100 * np.mean(height.abs() <= 5),
                         "same_disc_pct": (100 * np.mean(found["same_disc_as_radiologist"].astype(bool)) if strategy != "three_band_split" else np.nan)})
    return pd.DataFrame(rows)


def three_band_table(bands):

    rows = []
    for (strategy, statistic), group in bands.groupby(["slice_strategy", "statistic"], sort=False):
        for level in LEVELS + ["all"]:
            rows_of_level = group if level == "all" else group[group["level"] == level]
            successful = rows_of_level[rows_of_level["status"] == "ok"]
            rows.append({"slice_strategy": strategy, 
                         "statistic": statistic, 
                         "level": level,
                         "expected": len(rows_of_level), **agreement_metrics(successful),
                         "median_abs_height_difference_mm": successful["height_difference_mm"].abs().median()})
    return pd.DataFrame(rows)


def pipeline_summary(df, bands):

    rows = []
    successful = df[df["status"] == "ok"]
    for slice_strategy in SLICE_STRATEGIES:
        for level_strategy in LEVEL_STRATEGIES:
            rows_of_condition = of_condition(successful, slice_strategy, level_strategy)
            row = {"slice_strategy": slice_strategy, "level_strategy": level_strategy, "fully_automatic": slice_strategy != "radiologist" and level_strategy != "radiologist"}
            for method in METHODS:
                errors = rows_of_condition[rows_of_condition["method"] == method]["abs_error_mm"]
                row[f"mae_{method}"], row[f"n_{method}"] = errors.mean(), len(errors)
            rows.append(row)
    for (slice_strategy, statistic), group in bands[bands["status"] == "ok"].groupby(["slice_strategy", "statistic"], sort=False):
        rows.append({"slice_strategy": slice_strategy, "level_strategy": "three_band_split",
                     "fully_automatic": slice_strategy != "radiologist", f"mae_{statistic}": group["abs_error_mm"].mean(),
                     f"n_{statistic}": len(group)})
    return pd.DataFrame(rows)


def failure_table(df):
    not_ok = df[df["status"] != "ok"]
    rows = []
    for (slice_strategy, level_strategy, status, reason), group in not_ok.groupby(CONDITION + ["status", "failure_reason"]):
        rows.append({"slice_strategy": slice_strategy, "level_strategy": level_strategy, "status": status,
                     "failure_reason": reason, "methods": ", ".join(m for m in METHODS if m in set(group["method"])),
                     "n_measurements": len(group), "levels": ", ".join(sorted(set(group["case"] + " " + group["level"])))})
    return pd.DataFrame(rows, columns=CONDITION + ["status", "failure_reason", "methods", "n_measurements", "levels"])


def direction_and_boundary_table(df, line_on_mask):

    reference = of_condition(df[df["status"] == "ok"], *REFERENCE_CONDITION)
    along_line = line_on_mask[line_on_mask["status"] == "ok"]
    mask_along_line = along_line.set_index(["case", "level"])["diameter_mm"]
    line_errors = along_line["diameter_mm"] - along_line["ref_diameter_mm"]
    rows = [{"method": "radiologist's line on the mask", "level": "all", "n": len(along_line),
             "mean_error_mm": line_errors.mean(), "mae_mm": line_errors.abs().mean()}]
    for level in LEVELS:
        of_level = along_line["level"] == level
        rows.append({"method": "radiologist's line on the mask", "level": level, "n": int(of_level.sum()),
                     "mean_error_mm": line_errors[of_level].mean(), "mae_mm": line_errors[of_level].abs().mean()})
    for method in METHODS:
        rows_of_method = reference[reference["method"] == method].set_index(["case", "level"])
        difference = (rows_of_method["diameter_mm"] - mask_along_line).dropna()
        rows.append({"method": method, "level": "all", "n": len(rows_of_method),
                     "mean_error_mm": rows_of_method["error_mm"].mean(),
                     "mae_mm": rows_of_method["abs_error_mm"].mean(),
                     "mean_difference_from_line_on_mask_mm": difference.mean(),
                     "mean_abs_difference_from_line_on_mask_mm": difference.abs().mean(),
                     "median_angle_to_radiologist_line_deg": rows_of_method["angle_to_radiologist_deg"].median(),
                     "lines_within_5deg_pct": (100 * np.mean(rows_of_method["angle_to_radiologist_deg"] <= 5) if method in ("HZ", "CN", "DP") else np.nan)})
    return pd.DataFrame(rows)


def sensitivity_table(sensitivity, df):
    reference = of_condition(df[df["status"] == "ok"], *REFERENCE_CONDITION)
    rows = []
    for method in METHODS:
        errors = reference[reference["method"] == method]["error_mm"]
        rows.append({"parameter": "none (as used)", 
                     "method": method, 
                     "value": np.nan, 
                     "n": len(errors),
                     "mae_mm": errors.abs().mean(), 
                     "bias_mm": errors.mean()})
    for (parameter, method, value), group in sensitivity.groupby(["parameter", "method", "value"], sort=False):
        errors = group[group["status"] == "ok"]["error_mm"]
        row = {"parameter": parameter, 
               "method": method, 
               "value": value, 
               "n": len(errors),
               "mae_mm": errors.abs().mean(), 
               "bias_mm": errors.mean()}
        if "slice" in group and group["slice"].notna().any():     
            difference = (group["slice"] - group["slice_ref"]).dropna().abs()
            row.update(same_slice_pct=100 * np.mean(difference == 0), within_one_slice_pct=100 * np.mean(difference <= 1))
        rows.append(row)
    return pd.DataFrame(rows)


def disc_height_table(disc_heights):
    rows = []
    for level in LEVELS:
        heights = disc_heights[disc_heights["level"] == level]["disc_height_mm"].dropna()
        rows.append({"level": level, 
                     "n": len(heights), 
                     "mean_mm": heights.mean(), 
                     "sd_mm": heights.std(ddof=1),
                     "median_mm": heights.median(), 
                     "min_mm": heights.min(), 
                     "max_mm": heights.max(),
                     "literature_mm": DISC_SPACE_HEIGHT_MM[level],
                     "mean_minus_literature_mm": heights.mean() - DISC_SPACE_HEIGHT_MM[level]})
    return pd.DataFrame(rows)


def case_overview(df, locations, bands):

    overview = df[["case", "level", "ref_diameter_mm"]].drop_duplicates(["case", "level"]).copy()
    for name, condition in (("reference", REFERENCE_CONDITION), ("automatic", DEFAULT_AUTOMATIC)):
        errors = of_condition(df, *condition).pivot_table(index=["case", "level"], columns="method", values="error_mm")
        errors = errors.reindex(columns=METHODS)
        errors.columns = [f"error_{method}_{name}" for method in METHODS]

        overview = overview.merge(errors.reset_index(), on=["case", "level"], how="left")

    slices = locations[locations["level_strategy"] == "radiologist"].pivot_table(index=["case", "level"], columns="slice_strategy", values="slice")
    slices.columns = [f"slice_{strategy}" for strategy in slices.columns]
    overview = overview.merge(slices.reset_index(), on=["case", "level"], how="left")
    heights = locations[locations["slice_strategy"] == "radiologist"].pivot_table(index=["case", "level"], columns="level_strategy", values="height_difference_mm")
    heights.columns = [f"height_difference_{strategy}_mm" for strategy in heights.columns]
    overview = overview.merge(heights.reset_index(), on=["case", "level"], how="left")
    flags = df[df["flags"] != ""].groupby(["case", "level"])["flags"].apply(lambda notes: " | ".join(sorted(set("; ".join(notes).split("; ")))))
    overview["flags"] = overview.set_index(["case", "level"]).index.map(flags).fillna("")
    overview["series_number"] = overview["case"].str.split("_").str[0].astype(int)
    return overview.sort_values(["series_number", "level"]).drop(columns="series_number")


METHOD_INPUTS = {
                "HZ": "canal mask", 
                "CN": "canal mask, centerline", 
                "DP": "canal mask, disc mask",
                "IC": "canal boundary, centerline", 
                "WD": "canal boundary, centerline",
                "CC": "canal boundary, centerline"
                 }
METHOD_PARAMETERS = {
                "HZ": [], 
                "CN": ["centerline smoothing 1 mm"],
                "DP": ["nearest disc within 15 mm", "disc section at least 20 mm2"],
                "IC": ["centerline smoothing 1 mm", "search radius 2 mm", "grid 0.1 mm"],
                "WD": ["centerline smoothing 1 mm", "wall window 15 mm", "wall point within 0.5 mm of the level"],
                "CC": ["centerline smoothing 1 mm", "band half-length 1 mm"]
                }


def method_complexity_table(df):
    reference = of_condition(df, *REFERENCE_CONDITION)
    matched = matched_rows(reference)
    abs_errors = matched.pivot_table(index=["case", "level", "patient"], columns="method",values="abs_error_mm").reset_index()
    rows = []
    for method in METHODS:
        of_method = reference[reference["method"] == method]
        successful = of_method[of_method["status"] == "ok"]
        row = {"method": method, "inputs": METHOD_INPUTS[method],
               "parameters": "; ".join(METHOD_PARAMETERS[method]) or "none",
               "n_parameters": len(METHOD_PARAMETERS[method]), "successful": len(successful),
               "attempted": int(of_method["status"].isin(["ok", "failed"]).sum()),
               "median_time_ms": 1000 * successful["seconds"].median()}
        metrics = agreement_metrics(matched[matched["method"] == method])
        row.update(mae_mm=metrics["mae_mm"], mae_ci_low=metrics["mae_ci_low"], mae_ci_high=metrics["mae_ci_high"])
        for baseline in ("HZ", "CN"):
            if method != baseline:
                result = paired_difference(abs_errors[method], abs_errors[baseline], abs_errors["patient"])
                row.update({f"difference_from_{baseline}_mm": result["mean_difference_mm"],
                            f"difference_from_{baseline}_ci_low": result["ci_low"],
                            f"difference_from_{baseline}_ci_high": result["ci_high"]})
        rows.append(row)
    return pd.DataFrame(rows)


def largest_errors_table(df, n_per_method=5):
    
    rows = []
    for condition in (REFERENCE_CONDITION, DEFAULT_AUTOMATIC):
        successful = of_condition(df[df["status"] == "ok"], *condition)
        for method in METHODS:
            worst = successful[successful["method"] == method].nlargest(n_per_method, "abs_error_mm")
            rows.append(worst[["case", "level"] + CONDITION + ["slice", "method", "diameter_mm", "ref_diameter_mm",
                                                               "error_mm", "flags"]])
    return pd.concat(rows, ignore_index=True)


def case_selection_table(df, reference):
    reference_rows = of_condition(df, *REFERENCE_CONDITION)
    automatic_rows = of_condition(df, *DEFAULT_AUTOMATIC)
    overall_mae = reference_rows[reference_rows["status"] == "ok"].groupby("method")["abs_error_mm"].mean()
    rows = []
    for case, lines in reference.groupby("case", sort=False):
        of_case = reference_rows[reference_rows["case"] == case]
        automatic = automatic_rows[automatic_rows["case"] == case]
        successful = of_case[of_case["status"] == "ok"]
        mae = successful.groupby("method")["abs_error_mm"].mean().reindex(METHODS)
        tilt = lines[lines["level"] == "L5-S1"]["ref_tilt_deg"]
        with_reference_slice = automatic.merge(lines[["level", "slice_ref"]], on="level")
        slice_differences = with_reference_slice["slice"] - with_reference_slice["slice_ref"]
        rows.append({
            "case": case, "n_levels": len(lines), "n_radiologist_slices": lines["slice_ref"].nunique(),
            "complete_reference": bool((of_case["status"] == "ok").sum() == len(lines) * len(METHODS)),
            "complete_automatic": bool((automatic["status"] == "ok").sum() == len(lines) * len(METHODS)),
            "mae_reference_mm": successful["abs_error_mm"].mean(),
            "max_abs_error_reference_mm": successful["abs_error_mm"].max(),
            "mae_automatic_mm": automatic[automatic["status"] == "ok"]["abs_error_mm"].mean(),
            "typicality_mm": (mae - overall_mae.reindex(METHODS)).abs().mean(),
            "max_automatic_slice_difference": slice_differences.abs().max(),
            "radiologist_diameters_mm": ", ".join(f"{l.level} {l.ref_diameter_mm:.1f}" for l in lines.itertuples()),
            "l5_s1_line_tilt_deg": tilt.iloc[0] if len(tilt) else np.nan,
            "n_flagged_measurements": int((pd.concat([of_case, automatic])["flags"] != "").sum())})
    table = pd.DataFrame(rows)
    complete = table["complete_reference"] & table["complete_automatic"] & (table["n_levels"] == len(LEVELS))
    table["typicality_rank"] = table["typicality_mm"].where(complete).rank(method="first")
    return table.sort_values(["typicality_rank", "case"], na_position="last").reset_index(drop=True)


def thesis_cases_table(df, case_selection):

    reference = matched_rows(of_condition(df, *REFERENCE_CONDITION)).copy()
    rows = []

    candidates = case_selection[case_selection["typicality_rank"].notna() & (case_selection["n_radiologist_slices"] == 1)]
    best = candidates.sort_values("typicality_rank").iloc[0]
    rows.append({"role": "representative", "case": best["case"], "level": "all", "method": "all",
                 "rule": "most typical complete series measured on one slice (case_selection.csv)",
                 "evidence": f"typicality rank {int(best['typicality_rank'])}, typicality {best['typicality_mm']:.2f} mm, "
                             f"MAE {best['mae_reference_mm']:.2f} mm, {int(best['n_flagged_measurements'])} flagged"})

    reference["deviation_mm"] = reference["error_mm"] - reference.groupby(["case", "level"])["error_mm"].transform("median")
    worst = reference.loc[reference["deviation_mm"].abs().idxmax()]
    rows.append({"role": "limitation of a method", "case": worst["case"], "level": worst["level"],
                 "method": worst["method"], "rule": "largest deviation of one method from the median of the six",
                 "evidence": f"{worst['method']} error {worst['error_mm']:+.1f} mm, median of the six methods "
                             f"{worst['error_mm'] - worst['deviation_mm']:+.1f} mm"})

    per_level = reference.groupby(["case", "level"])["error_mm"].agg(["min", "max"])
    per_level["closest_mm"] = reference.groupby(["case", "level"])["abs_error_mm"].min()
    same_direction = per_level[(per_level["max"] < 0) | (per_level["min"] > 0)]
    (case, level), level_row = same_direction["closest_mm"].idxmax(), same_direction.loc[same_direction["closest_mm"].idxmax()]
    rows.append({"role": "limitation of the data", 
                 "case": case, 
                 "level": level, 
                 "method": "all",
                 "rule": "all six methods err in the same direction; largest error of the closest method",
                 "evidence": f"errors of the six methods {level_row['min']:+.1f} to {level_row['max']:+.1f} mm"})
    return pd.DataFrame(rows)


def write_evaluation_tables(df, locations, bands, line_on_mask, disc_heights, sensitivity, reference, tables_folder):
    n_expected_levels = len(reference[["case", "level"]].drop_duplicates())
    tables = {
        "completeness": completeness_table(df, n_expected_levels),
        "agreement_overall": agreement_table(df),
        "agreement_by_level": agreement_table(df, by_level=True),
        "method_differences": method_difference_table(df),
        "strategy_differences": strategy_difference_table(df),
        "error_direction": error_direction_table(df),
        "slice_selection": slice_selection_table(locations),
        "level_localization": level_localization_table(locations, bands),
        "three_band": three_band_table(bands),
        "pipeline_summary": pipeline_summary(df, bands),
        "failures": failure_table(df),
        "direction_and_boundary": direction_and_boundary_table(df, line_on_mask),
        "disc_height_validation": disc_height_table(disc_heights),
        "case_overview": case_overview(df, locations, bands),
        "method_complexity": method_complexity_table(df),
        "largest_errors": largest_errors_table(df),
        "case_selection": case_selection_table(df, reference),
        "flagged_measurements": df[df["flags"] != ""][["case", "level"] + CONDITION + ["method", "status", "diameter_mm", "ref_diameter_mm", "error_mm", "flags"]],
    }
    tables["thesis_cases"] = thesis_cases_table(df, tables["case_selection"])
    if sensitivity is not None:
        tables["sensitivity"] = sensitivity_table(sensitivity, df)
    for name, table in tables.items():
        table.round(4).to_csv(tables_folder / f"{name}.csv", index=False)
    return tables
