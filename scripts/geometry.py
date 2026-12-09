import numpy as np
from scipy import ndimage
from scipy.interpolate import UnivariateSpline
from scipy.spatial import cKDTree
from skimage import measure

STEP_MM = 0.05                 # step when walking along a measurement line
MAX_SEARCH_MM = 40.0           # how far the boundary is searched on each side of the level point
BOUNDARY_VALUE = 0.5           # value of the interpolated mask on the canal boundary
MAX_POINT_MOVE_MM = 3.0        # a level point just outside the mask may be moved this far onto it
CENTRELINE_SIGMA_MM = 1.0      # allowed RMS distance of the smoothed centerline from the row centers
EIGHT_NEIGHBOURS = np.ones((3, 3))


def failed(reason):
    return {"status": "failed", "failure_reason": reason, "diameter_mm": np.nan,
            "p1_y": np.nan, "p1_z": np.nan, "p2_y": np.nan, "p2_z": np.nan, "direction_deg": np.nan}


def succeeded(diameter, p1, p2):

    if p1[0] > p2[0]:
        p1, p2 = p2, p1
    return {"status": "ok", "failure_reason": "", "diameter_mm": float(diameter),
            "p1_y": float(p1[0]), "p1_z": float(p1[1]), "p2_y": float(p2[0]), "p2_z": float(p2[1]),
            "direction_deg": line_angle(np.subtract(p2, p1))}


def line_angle(direction):

    dy, dz = direction
    if dy < 0:
        dy, dz = -dy, -dz
    return float(np.degrees(np.arctan2(dz, dy)))

def unit_vector(vector):
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def mask_value(mask, points_mm, spacing):
    points_mm = np.atleast_2d(points_mm)
    j = points_mm[:, 0] / spacing[0]
    k = points_mm[:, 1] / spacing[1]
    return ndimage.map_coordinates(mask.astype(np.float32), [j, k], order=1, mode="grid-constant", cval=0.0)


def canal_part_at_point(canal, point_mm, spacing):

    point_mm = np.asarray(point_mm, dtype=float)
    if not canal.any():
        return None, None, "no canal on the slice"
    labels, _ = ndimage.label(canal, structure=EIGHT_NEIGHBOURS)
    j, k = np.rint(point_mm / spacing).astype(int)
    inside_image = 0 <= j < canal.shape[0] and 0 <= k < canal.shape[1]

    if inside_image and labels[j, k] > 0 and mask_value(canal, point_mm, spacing)[0] >= BOUNDARY_VALUE:
        return labels == labels[j, k], point_mm, 0.0

    canal_pixels = np.argwhere(canal)
    distances = np.linalg.norm(canal_pixels * spacing - point_mm, axis=1)
    nearest_pixel = canal_pixels[np.argmin(distances)]

    if distances.min() > MAX_POINT_MOVE_MM:
        return None, None, f"level point {distances.min():.1f} mm from the canal mask"
    part = labels == labels[nearest_pixel[0], nearest_pixel[1]]
    return part, nearest_pixel * spacing, float(distances.min())


def distance_to_boundary(canal_part, point_mm, direction, spacing, max_search_mm=MAX_SEARCH_MM):
    t = np.arange(0.0, max_search_mm + STEP_MM, STEP_MM)
    values = mask_value(canal_part, point_mm + t[:, None] * direction, spacing)
    outside = np.nonzero(values < BOUNDARY_VALUE)[0]

    if len(outside) == 0:
        return None
    i = outside[0]
    fraction = (values[i - 1] - BOUNDARY_VALUE) / (values[i - 1] - values[i])
    return t[i - 1] + fraction * STEP_MM


def chord(canal_part, point_mm, direction, spacing, max_search_mm=MAX_SEARCH_MM):

    direction = unit_vector(direction)
    if mask_value(canal_part, point_mm, spacing)[0] < BOUNDARY_VALUE:
        return failed("level point outside the canal")

    forward = distance_to_boundary(canal_part, point_mm, direction, spacing, max_search_mm)
    backward = distance_to_boundary(canal_part, point_mm, -direction, spacing, max_search_mm)

    if forward is None or backward is None:
        return failed(f"canal boundary not found within {max_search_mm:.0f} mm")

    end_forward = point_mm + forward * direction
    end_backward = point_mm - backward * direction
    return succeeded(forward + backward, end_backward, end_forward)


def centerline(canal_part, spacing, sigma_mm=CENTRELINE_SIGMA_MM):
    rows = np.nonzero(canal_part.any(axis=0))[0]
    if len(rows) < 6 or (rows[-1] - rows[0]) * spacing[1] < 10.0:
        return None, "canal on the slice shorter than 10 mm"
    z = rows * spacing[1]
    y = np.array([np.nonzero(canal_part[:, k])[0].mean() * spacing[0] for k in rows])
    spline = UnivariateSpline(z, y, k=3, s=len(z) * sigma_mm ** 2)
    return spline, (float(z[0]), float(z[-1]))


def point_on_centerline(spline, z_range, point_mm):
    z = np.arange(z_range[0], z_range[1] + STEP_MM, STEP_MM)
    curve = np.column_stack([spline(z), z])
    return curve[np.argmin(np.linalg.norm(curve - point_mm, axis=1))]


def centerline_direction(spline, z):
    return unit_vector([float(spline.derivative()(z)), 1.0])


def distance_to_canal_end(spline, z_range, point_mm):
    center = point_on_centerline(spline, z_range, point_mm)
    z_down = np.arange(z_range[0], center[1] + STEP_MM / 2, STEP_MM)
    z_up = np.arange(center[1], z_range[1] + STEP_MM / 2, STEP_MM)
    length_down = np.sum(np.hypot(np.diff(spline(z_down)), np.diff(z_down)))
    length_up = np.sum(np.hypot(np.diff(spline(z_up)), np.diff(z_up)))
    return float(min(length_down, length_up))

def side_of_centerline(points_mm, spline):
    return points_mm[:, 0] - spline(points_mm[:, 1])


def boundary_points(canal_part, spacing, max_gap_mm=0.1):

    padded = np.pad(canal_part.astype(float), 1)           
    points = []
    for contour in measure.find_contours(padded, BOUNDARY_VALUE):
        contour_mm = (contour - 1) * spacing                 
        for start, end in zip(contour_mm[:-1], contour_mm[1:]):
            n_pieces = max(1, int(np.ceil(np.linalg.norm(end - start) / max_gap_mm)))
            fractions = np.arange(n_pieces) / n_pieces
            points.append(start + fractions[:, None] * (end - start))
        points.append(contour_mm[-1:])
    return np.vstack(points)


def nearest_point(points_mm, query_mm):
    distance, index = cKDTree(points_mm).query(query_mm)
    return points_mm[index], float(distance)


def principal_axis(points_mm):
    centerd = points_mm - points_mm.mean(axis=0)
    _, _, axes = np.linalg.svd(centerd, full_matrices=False)
    axis = axes[0]
    return axis if axis[0] >= 0 else -axis
