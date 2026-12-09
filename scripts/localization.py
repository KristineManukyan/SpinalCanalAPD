import numpy as np
from scipy import ndimage
from scripts.geometry import (BOUNDARY_VALUE, EIGHT_NEIGHBOURS, STEP_MM, canal_part_at_point, centerline, chord, mask_value, principal_axis)
from scripts.preprocess import CANAL_LABEL, DISC_LABEL_OF_LEVEL

SLICE_STRATEGIES = ["radiologist", "middle", "max_canal_area", "max_canal_area_level"]
LEVEL_STRATEGIES = ["radiologist", "disc_plane", "narrowest"]
BAND_STATISTICS = ["band_mean", "band_median"]
DISC_SPACE_HEIGHT_MM = {"L1-L2": 8.62, "L3-L4": 10.36, "L5-S1": 10.15}
THIN_SECTION_FRACTION = 0.5    
MIN_DISC_AREA_MM2 = 20.0


def disc_level_height(mask, spacing, level):
    voxels = np.argwhere(mask == DISC_LABEL_OF_LEVEL[level])          # rows of (i, j, k)
    if len(voxels) == 0:
        return None
    most_posterior = voxels[voxels[:, 1] >= np.percentile(voxels[:, 1], 75)]
    return float(most_posterior[:, 2].mean() * spacing[2])


def disc_frame_on_slice(mask, spacing, slice_index, level):
    disc = mask == DISC_LABEL_OF_LEVEL[level]
    area_per_slice = disc.sum(axis=(1, 2))
    if area_per_slice.max() == 0:
        return None, f"disc label {DISC_LABEL_OF_LEVEL[level]} not in the mask"
    spacing_2d = spacing[1:]
    pixels_mm = np.argwhere(disc[slice_index]) * spacing_2d
    section_area_mm2 = len(pixels_mm) * spacing_2d[0] * spacing_2d[1]
    thick_enough = area_per_slice[slice_index] >= THIN_SECTION_FRACTION * area_per_slice.max()
    if thick_enough and section_area_mm2 >= MIN_DISC_AREA_MM2:
        center = pixels_mm.mean(axis=0)
        axis = principal_axis(pixels_mm)
        normal = np.array([-axis[1], axis[0]])
        offsets = (pixels_mm - center) @ normal
        return {"center": center, "axis": axis, "normal": normal, "source": "slice",
                "lowest_offset": offsets.min(), "highest_offset": offsets.max()}, ""

    voxels_mm = np.argwhere(disc) * spacing
    center_3d = voxels_mm.mean(axis=0)
    _, _, axes = np.linalg.svd(voxels_mm - center_3d, full_matrices=False)
    normal_3d = axes[2]                                   
    in_slice = normal_3d[1:]                              
    if np.linalg.norm(in_slice) < 1e-6:
        return None, "disc plane parallel to the sagittal slice"
    distance_from_slice = normal_3d[0] * (slice_index * spacing[0] - center_3d[0])
    normal = in_slice / np.linalg.norm(in_slice)
    center = center_3d[1:] - distance_from_slice / np.linalg.norm(in_slice) * normal
    axis = np.array([normal[1], -normal[0]])
    direction = 1.0
    if axis[0] < 0:                                       
        axis, normal, direction = -axis, -normal, -1.0
    offsets = (voxels_mm - center_3d) @ normal_3d * direction   
    return {"center": center, "axis": axis, "normal": normal, "source": "3-D disc",
            "lowest_offset": offsets.min(), "highest_offset": offsets.max()}, ""


def measured_disc_height(mask, spacing, level):
    disc = mask == DISC_LABEL_OF_LEVEL[level]
    if not disc.any():
        return np.nan
    largest = int(np.argmax(disc.sum(axis=(1, 2))))
    pixels_mm = np.argwhere(disc[largest]) * spacing[1:]
    along_axis = (pixels_mm - pixels_mm.mean(axis=0)) @ principal_axis(pixels_mm)
    length_mm = along_axis.max() - along_axis.min() + spacing[1]
    return float(len(pixels_mm) * spacing[1] * spacing[2] / length_mm)

def canal_area_per_slice(mask, k_range=None):
    canal = mask == CANAL_LABEL
    if k_range is not None:
        canal = canal[:, :, k_range[0]:k_range[1] + 1]
    return canal.sum(axis=(1, 2))


def middle_slice(mask):
    n_slices = mask.shape[0]
    if n_slices % 2 == 1:
        return n_slices // 2, ""
    lower, upper = n_slices // 2 - 1, n_slices // 2
    area = canal_area_per_slice(mask)
    return (upper if area[upper] > area[lower] else lower), ""


def max_canal_area_slice(mask):
    area = canal_area_per_slice(mask)
    if area.max() == 0:
        return None, "no canal in the mask"
    return int(np.argmax(area)), ""


def max_canal_area_slice_near_level(mask, spacing, level, window_factor=1.0):
    height = disc_level_height(mask, spacing, level)
    if height is None:
        return None, f"disc label {DISC_LABEL_OF_LEVEL[level]} not in the mask"
    window = DISC_SPACE_HEIGHT_MM[level] * window_factor
    k_low = max(0, int(np.ceil((height - window) / spacing[2])))
    k_high = min(mask.shape[2] - 1, int(np.floor((height + window) / spacing[2])))
    area = canal_area_per_slice(mask, (k_low, k_high))
    if area.max() == 0:
        return None, f"no canal within {window:.1f} mm of the level"
    return int(np.argmax(area)), ""


def choose_slice(strategy, mask, spacing, level, radiologist_slice):
    if strategy == "radiologist":
        return int(radiologist_slice), ""
    if strategy == "middle":
        return middle_slice(mask)
    if strategy == "max_canal_area":
        return max_canal_area_slice(mask)
    return max_canal_area_slice_near_level(mask, spacing, level)


def canal_part_at_height(canal, spacing_2d, z_mm):
    k = int(round(z_mm / spacing_2d[1]))
    if not 0 <= k < canal.shape[1] or not canal[:, k].any():
        return None
    parts, _ = ndimage.label(canal, structure=EIGHT_NEIGHBOURS)
    in_row = np.unique(parts[:, k][parts[:, k] > 0])
    sizes = [(parts == number).sum() for number in in_row]
    return parts == in_row[int(np.argmax(sizes))]


def canal_part_nearest(canal, spacing_2d, point_mm):
    if not canal.any():
        return None
    parts, _ = ndimage.label(canal, structure=EIGHT_NEIGHBOURS)
    pixels = np.argwhere(canal)
    nearest = pixels[np.argmin(np.linalg.norm(pixels * spacing_2d - point_mm, axis=1))]
    return parts == parts[nearest[0], nearest[1]]


def centerline_crossing(spline, z_range, frame, offset=0.0):


    z = np.arange(z_range[0], z_range[1] + STEP_MM / 2, STEP_MM)
    curve = np.column_stack([spline(z), z])
    g = (curve - frame["center"]) @ frame["normal"] - offset         
    sign_change = np.nonzero(np.sign(g[:-1]) * np.sign(g[1:]) < 0)[0]
    exact = np.nonzero(g == 0)[0]
    candidates = list(z[exact])
    for i in sign_change:                                  
        candidates.append(z[i] + g[i] / (g[i] - g[i + 1]) * STEP_MM)
    if not candidates:
        return None
    candidates = np.array(candidates)
    points = np.column_stack([spline(candidates), candidates])
    return float(candidates[np.argmin(np.linalg.norm(points - frame["center"], axis=1))])


def point_on_canal(canal_part, spline, z, spacing_2d):
    point = np.array([float(spline(z)), z])
    if mask_value(canal_part, point, spacing_2d)[0] < BOUNDARY_VALUE:
        return None
    return point


def radiologist_level_point(canal, spacing_2d, z_reference):
    canal_part = canal_part_at_height(canal, spacing_2d, z_reference)
    if canal_part is None:
        return None, "no canal at the radiologist's height on the slice"
    spline, z_range = centerline(canal_part, spacing_2d)
    if spline is None:
        return None, z_range
    point = point_on_canal(canal_part, spline, z_reference, spacing_2d)
    if point is None:                     
        moved_part, point, _ = canal_part_at_point(canal, np.array([float(spline(z_reference)), z_reference]),
                                                       spacing_2d)
        if moved_part is None:
            return None, "centerline point at the radiologist's height outside the canal"
    return point, ""


def disc_plane_level_point(mask, spacing, slice_index, level):
    frame, reason = disc_frame_on_slice(mask, spacing, slice_index, level)
    if frame is None:
        return None, reason, None
    canal = mask[slice_index] == CANAL_LABEL
    canal_part = canal_part_nearest(canal, spacing[1:], frame["center"])
    if canal_part is None:
        return None, "no canal on the slice", frame
    spline, z_range = centerline(canal_part, spacing[1:])
    if spline is None:
        return None, z_range, frame
    z = centerline_crossing(spline, z_range, frame)
    if z is None:
        return None, "disc plane does not cross the canal centerline", frame
    point = point_on_canal(canal_part, spline, z, spacing[1:])
    if point is None:
        return None, "crossing point outside the canal", frame
    return point, "", frame


def narrowest_level_point(mask, spacing, slice_index, level, step_mm=0.25):

    frame, reason = disc_frame_on_slice(mask, spacing, slice_index, level)
    if frame is None:
        return None, reason, None
    canal = mask[slice_index] == CANAL_LABEL
    canal_part = canal_part_nearest(canal, spacing[1:], frame["center"])
    if canal_part is None:
        return None, "no canal on the slice", frame
    spline, z_range = centerline(canal_part, spacing[1:])
    if spline is None:
        return None, z_range, frame
    best_point, best_width = None, np.inf
    offsets = np.append(np.arange(frame["lowest_offset"], frame["highest_offset"], step_mm), frame["highest_offset"])
    for offset in offsets:
        z = centerline_crossing(spline, z_range, frame, offset)
        if z is None:
            continue
        point = point_on_canal(canal_part, spline, z, spacing[1:])
        if point is None:
            continue
        width = chord(canal_part, point, frame["axis"], spacing[1:])["diameter_mm"]
        if np.isfinite(width) and width < best_width:
            best_point, best_width = point, width
    if best_point is None:
        return None, "the lines through the disc do not cross the canal", frame
    return best_point, "", frame


def find_level_point(strategy, mask, spacing, slice_index, level, z_reference):
    if strategy == "radiologist":
        point, reason = radiologist_level_point(mask[slice_index] == CANAL_LABEL, spacing[1:], z_reference)
        return point, reason, None
    if strategy == "disc_plane":
        return disc_plane_level_point(mask, spacing, slice_index, level)
    return narrowest_level_point(mask, spacing, slice_index, level)


def three_band_split(canal, spacing_2d):

    rows = np.nonzero(canal.any(axis=0))[0]
    if len(rows) == 0:
        return {}

    z_bottom, z_top = (rows[0] - 0.5) * spacing_2d[1], (rows[-1] + 0.5) * spacing_2d[1]
    limits = np.linspace(z_bottom, z_top, 4)               # three equal bands, from bottom to top
    row_heights = np.arange(canal.shape[1]) * spacing_2d[1]
    widths = canal.sum(axis=0) * spacing_2d[0]
    bands = {}
    for level, (z_low, z_high) in zip(["L5-S1", "L3-L4", "L1-L2"], zip(limits[:-1], limits[1:])):
        in_band = (row_heights >= z_low) & (row_heights < z_high) & (widths > 0)
        bands[level] = {"band_mean": float(widths[in_band].mean()), "band_median": float(np.median(widths[in_band])),
                        "z_low": float(z_low), "z_high": float(z_high), "n_rows": int(in_band.sum())}
    return bands
