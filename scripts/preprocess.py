import json
from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk

LEVELS = ["L1-L2", "L3-L4", "L5-S1"]
CANAL_LABEL = 100
DISC_LABEL_OF_LEVEL = {"L5-S1": 201, "L3-L4": 203, "L1-L2": 205}   # SPIDER disc labels, counted from the sacrum


def is_disc(label_array):
    return (label_array > 200) & (label_array < 300)

def read_annotations(annot_path):
    ann = pd.read_csv(annot_path, sep=None, engine="python")      
    ann.columns = [column.strip() for column in ann.columns]
    ann["case"] = ann["mri_image_filename"].str.strip().str.replace(".mha", "", regex=False)
    ann["level"] = ann["measurement_level"].astype(str).str.strip().str.replace("–", "-")
    return ann

def selected_cases(ann):
    return sorted(ann["case"].unique(), key=lambda case: int(case.split("_")[0]))


def write_selected_images(ann, path):
    file_names = [case + ".mha" for case in selected_cases(ann)]
    Path(path).write_text("\n".join(file_names) + "\n")


def to_array(image):
    return sitk.GetArrayFromImage(image).transpose(2, 1, 0)


def same_grid(image_a, image_b):

    return (image_a.GetSize() == image_b.GetSize()
            and np.allclose(image_a.GetOrigin(), image_b.GetOrigin(), atol=1e-3)
            and np.allclose(image_a.GetSpacing(), image_b.GetSpacing(), atol=1e-4)
            and np.allclose(image_a.GetDirection(), image_b.GetDirection(), atol=1e-4))


def load_case(case, images, masks=None):
    image_disk = sitk.ReadImage(str(Path(images) / f"{case}.mha"))
    image_lps = sitk.DICOMOrient(image_disk, "LPS")        
    case_data = {
        "case": case,
        "image_disk": image_disk,
        "image_lps": image_lps,
        "image": to_array(image_lps).astype(np.float32),
        "spacing": np.array(image_lps.GetSpacing(), dtype=float),
        "orientation_on_disk": sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(image_disk.GetDirection()),
        "mask": None,
        "mask_resampled": False,
    }
    if masks is not None:
        mask_disk = sitk.ReadImage(str(Path(masks) / f"{case}.mha"))
        if not same_grid(mask_disk, image_disk):
            mask_disk = sitk.Resample(mask_disk, image_disk, sitk.Transform(), sitk.sitkNearestNeighbor, 0, mask_disk.GetPixelID())
            case_data["mask_resampled"] = True
        case_data["mask"] = to_array(sitk.DICOMOrient(mask_disk, "LPS")).astype(np.int16)
    return case_data


def disk_index_to_lps_index(case_data, ijk):
    physical_point = case_data["image_disk"].TransformContinuousIndexToPhysicalPoint([float(v) for v in ijk])
    return np.array(case_data["image_lps"].TransformPhysicalPointToContinuousIndex(physical_point))


def slice_point_to_lps(case_data, slice_index, y_mm, z_mm):
    _, dj, dk = case_data["spacing"]
    index = [float(slice_index), float(y_mm) / dj, float(z_mm) / dk]
    return np.array(case_data["image_lps"].TransformContinuousIndexToPhysicalPoint(index))


def radiologist_lines(ann_of_case, case_data):
    _, dj, dk = case_data["spacing"]
    rows = []
    for _, line in ann_of_case.iterrows():
        end1 = disk_index_to_lps_index(case_data, [line["p1_ijk_i"], line["p1_ijk_j"], line["p1_ijk_k"]])
        end2 = disk_index_to_lps_index(case_data, [line["p2_ijk_i"], line["p2_ijk_j"], line["p2_ijk_k"]])
        midpoint_slice = (end1[0] + end2[0]) / 2
        slice_ref = int(round(midpoint_slice))
        # voxel index to mm
        p1_y, p1_z = end1[1] * dj, end1[2] * dk                 
        p2_y, p2_z = end2[1] * dj, end2[2] * dk
        rows.append({
            "case": line["case"], "level": line["level"], "line_id": line["line_id"],
            "ref_diameter_mm": float(line["line_length_mm"]),
            "slice_ref": slice_ref,
            "slice_offset": float(midpoint_slice - slice_ref),
            "endpoint_slice_gap": float(abs(end1[0] - end2[0])),
            "p1_y": p1_y, "p1_z": p1_z, "p2_y": p2_y, "p2_z": p2_z,
            "mid_y": (p1_y + p2_y) / 2, "mid_z": (p1_z + p2_z) / 2,
            "inplane_length_mm": float(np.hypot(p2_y - p1_y, p2_z - p1_z)),
            "ref_tilt_deg": float(np.degrees(np.arctan2(abs(p2_z - p1_z), abs(p2_y - p1_y)))),
        })
    return pd.DataFrame(rows)


def reference_table(annot, images, img_cases):
    ann = read_annotations(annot)
    tables = [radiologist_lines(ann[ann["case"] == case], load_case(case, images)) for case in img_cases]
    return pd.concat(tables, ignore_index=True)

def nearest_disc_label(mask_slice, point_mm, spacing_2d):
    best_label, best_distance = None, np.inf
    for label in np.unique(mask_slice[is_disc(mask_slice)]):
        pixels_mm = np.argwhere(mask_slice == label) * spacing_2d
        distance = np.min(np.linalg.norm(pixels_mm - point_mm, axis=1))
        if distance < best_distance:
            best_label, best_distance = int(label), float(distance)
    return best_label, best_distance


def validate_dataset(annot, images, masks, tables_folder):

    ann = read_annotations(annot)
    summary = {
        "n_lines": int(len(ann)),
        "n_series": int(ann["case"].nunique()),
        "levels": sorted(ann["level"].unique()),
        "n_lines_per_level": ann.groupby("level").size().to_dict(),
        "n_duplicate_series_level": int(ann.duplicated(["case", "level"]).sum()),
        "n_missing_values": int(ann.isna().sum().sum()),
        "annotators": sorted(ann["annotator_name"].unique()),
    }
    rows = []
    for case in selected_cases(ann):
        case_data = load_case(case, images, masks)
        ann_of_case = ann[ann["case"] == case]
        lines = radiologist_lines(ann_of_case, case_data)
        image_disk = case_data["image_disk"]
        spacing_disk = np.array(image_disk.GetSpacing())
        for (_, line), (_, converted) in zip(ann_of_case.iterrows(), lines.iterrows()):
            conversion_error, ras_lps_error = 0.0, 0.0
            for end in ("p1", "p2"):
                ijk = [float(line[f"{end}_ijk_i"]), float(line[f"{end}_ijk_j"]), float(line[f"{end}_ijk_k"])]
                physical = np.array(image_disk.TransformContinuousIndexToPhysicalPoint(ijk))
                exported_lps = np.array([line[f"{end}_lps_x"], line[f"{end}_lps_y"], line[f"{end}_lps_z"]])
                exported_ras = np.array([line[f"{end}_ras_x"], line[f"{end}_ras_y"], line[f"{end}_ras_z"]])
                conversion_error = max(conversion_error, float(np.abs(physical - exported_lps).max()))
                ras_lps_error = max(ras_lps_error, float(np.abs(exported_ras * [-1, -1, 1] - exported_lps).max()))
            ijk_difference = np.array([line["p2_ijk_i"] - line["p1_ijk_i"], line["p2_ijk_j"] - line["p1_ijk_j"],
                                       line["p2_ijk_k"] - line["p1_ijk_k"]])
            length_from_ijk = float(np.linalg.norm(ijk_difference * spacing_disk))

            mask_slice = case_data["mask"][converted["slice_ref"]]
            spacing_2d = case_data["spacing"][1:]
            midpoint = np.array([converted["mid_y"], converted["mid_z"]])
            j, k = np.rint(midpoint / spacing_2d).astype(int)
            disc_label, disc_distance = nearest_disc_label(mask_slice, midpoint, spacing_2d)

            record = converted.to_dict()
            record.update({
                "lps_conversion_error_mm": conversion_error,
                "ras_vs_lps_error_mm": ras_lps_error,
                "length_from_ijk_mm": length_from_ijk,
                "length_residual_mm": length_from_ijk - converted["ref_diameter_mm"],
                "spacing_matches_file": bool(np.allclose(
                    spacing_disk, [line["spacing_i_mm"], line["spacing_j_mm"], line["spacing_k_mm"]], atol=1e-3)),
                "size_matches_file": tuple(image_disk.GetSize()) == (line["dim_i"], line["dim_j"], line["dim_k"]),
                "orientation_on_disk": case_data["orientation_on_disk"],
                "mask_resampled": case_data["mask_resampled"],
                "n_sagittal_slices": int(case_data["image"].shape[0]),
                "slice_thickness_mm": float(case_data["spacing"][0]),
                "pixel_spacing_ap_mm": float(case_data["spacing"][1]),
                "pixel_spacing_si_mm": float(case_data["spacing"][2]),
                "midpoint_label": int(mask_slice[j, k]),
                "nearest_disc_label": disc_label,
                "nearest_disc_distance_mm": disc_distance,
                "disc_label_of_level": DISC_LABEL_OF_LEVEL.get(converted["level"]),
            })
            rows.append(record)

    table = pd.DataFrame(rows)
    disc_not_of_level = table["nearest_disc_label"] != table["disc_label_of_level"]
    summary.update({
        "max_lps_conversion_error_mm": float(table["lps_conversion_error_mm"].max()),
        "max_ras_vs_lps_error_mm": float(table["ras_vs_lps_error_mm"].max()),
        "max_length_residual_mm": float(table["length_residual_mm"].abs().max()),
        "all_spacings_match_file": bool(table["spacing_matches_file"].all()),
        "all_sizes_match_file": bool(table["size_matches_file"].all()),
        "max_endpoint_slice_gap": float(table["endpoint_slice_gap"].max()),
        "max_midpoint_slice_offset": float(table["slice_offset"].abs().max()),
        "n_series_per_orientation_on_disk": table.groupby("orientation_on_disk")["case"].nunique().to_dict(),
        "n_masks_resampled": int(table.groupby("case")["mask_resampled"].first().sum()),
        "n_series_with_levels_on_different_slices": int((table.groupby("case")["slice_ref"].nunique() > 1).sum()),
        "ref_diameter_range_mm": [float(table["ref_diameter_mm"].min()), float(table["ref_diameter_mm"].max())],
        "slice_thickness_range_mm": [float(table["slice_thickness_mm"].min()),
                                     float(table["slice_thickness_mm"].max())],
        "pixel_spacing_range_mm": [float(table[["pixel_spacing_ap_mm", "pixel_spacing_si_mm"]].min().min()),
                                   float(table[["pixel_spacing_ap_mm", "pixel_spacing_si_mm"]].max().max())],
        "n_sagittal_slices_range": [int(table["n_sagittal_slices"].min()), int(table["n_sagittal_slices"].max())],
        "n_midpoints_outside_canal_label": int((table["midpoint_label"] != CANAL_LABEL).sum()),
        "lines_with_midpoint_outside_canal": [f"{r.case} {r.level}" for r in
                                              table[table["midpoint_label"] != CANAL_LABEL].itertuples()],
        "n_lines_nearest_disc_not_of_level": int(disc_not_of_level.sum()),
        "lines_nearest_disc_not_of_level": [f"{r.case} {r.level}" for r in table[disc_not_of_level].itertuples()],
    })
    table.to_csv(Path(tables_folder) / "annotation_validation.csv", index=False)
    (Path(tables_folder) / "annotation_validation_summary.json").write_text(json.dumps(summary, indent=2))
    return table, summary
