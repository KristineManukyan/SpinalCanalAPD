import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scripts.geometry import (BOUNDARY_VALUE, EIGHT_NEIGHBOURS, boundary_points, 
    centerline, centerline_direction, chord, failed, mask_value, nearest_point, 
    point_on_centerline, principal_axis, side_of_centerline, succeeded)

METHODS = ["HZ", "CN", "DP", "IC", "WD", "CC"]
METHOD_NAMES = {
    "HZ": "Horizontal chord", 
    "CN": "Centerline-normal chord", 
    "DP": "Disc-parallel chord",
    "IC": "Inscribed circle", 
    "WD": "Wall distance", 
    "CC": "Circumscribed circle"
    }
MAX_WALL_OFFSET_MM = 0.5 

def horizontal_chord(canal_part, point, spacing, discs=None):
    image_ap_axis = np.array([1.0, 0.0])
    return chord(canal_part, point, image_ap_axis, spacing)


def centerline_normal_chord(canal_part, point, spacing, discs=None, sigma_mm=1.0):
    spline, z_range = centerline(canal_part, spacing, sigma_mm)
    if spline is None:
        return failed(z_range)                     
    slope = float(spline.derivative()(point[1]))
    normal = np.array([1.0, -slope])
    return chord(canal_part, point, normal, spacing)


def disc_parallel_chord(canal_part, point, spacing, discs=None, max_disc_distance_mm=15.0, min_disc_area_mm2=20.0):
    if discs is None or not discs.any():
        return failed("no disc on the slice")
    sections, n_sections = ndimage.label(discs, structure=EIGHT_NEIGHBOURS)
    closest_section, closest_distance = None, np.inf
    for number in range(1, n_sections + 1):
        pixels_mm = np.argwhere(sections == number) * spacing
        if len(pixels_mm) * spacing[0] * spacing[1] < min_disc_area_mm2:
            continue                               
        distance = np.min(np.linalg.norm(pixels_mm - point, axis=1))
        if distance < closest_distance:
            closest_section, closest_distance = pixels_mm, distance
    if closest_section is None:
        return failed("no disc section of at least 20 mm2 on the slice")
    if closest_distance > max_disc_distance_mm:
        return failed(f"nearest disc {closest_distance:.1f} mm from the level point")
    result = chord(canal_part, point, principal_axis(closest_section), spacing)
    result["disc_distance_mm"] = closest_distance
    return result


def inscribed_circle(canal_part, point, spacing, discs=None, search_radius_mm=2.0, grid_mm=0.1):

    spline, z_range = centerline(canal_part, spacing)
    if spline is None:
        return failed(z_range)
    search_center = point_on_centerline(spline, z_range, point)

    offsets = np.arange(-search_radius_mm, search_radius_mm + grid_mm / 2, grid_mm)
    dy, dz = np.meshgrid(offsets, offsets, indexing="ij")
    within_radius = np.hypot(dy, dz).ravel() <= search_radius_mm
    candidates = search_center + np.column_stack([dy.ravel(), dz.ravel()])[within_radius]
    candidates = candidates[mask_value(canal_part, candidates, spacing) >= BOUNDARY_VALUE]
    if len(candidates) == 0:
        return failed("no circle center inside the canal near the level")

    boundary = boundary_points(canal_part, spacing)
    radii, touching = cKDTree(boundary).query(candidates)   
    best = np.argmax(radii)
    center, radius = candidates[best], radii[best]
    touch_point = boundary[touching[best]]
    result = succeeded(2 * radius, touch_point, 2 * center - touch_point)
    result.update(center_y=float(center[0]), center_z=float(center[1]), radius_mm=float(radius))

    return result
     

def wall_distance(canal_part, point, spacing, discs=None, window_mm=15.0):
    spline, z_range = centerline(canal_part, spacing)
    if spline is None:
        return failed(z_range)
    center = point_on_centerline(spline, z_range, point)
    tangent = centerline_direction(spline, center[1])

    boundary = boundary_points(canal_part, spacing)
    boundary = boundary[np.linalg.norm(boundary - center, axis=1) <= window_mm]
    side = side_of_centerline(boundary, spline)
    anterior_wall, posterior_wall = boundary[side < 0], boundary[side > 0]
    if len(anterior_wall) < 5 or len(posterior_wall) < 5:
        return failed("anterior or posterior wall not found near the level")

    along_anterior = np.abs((anterior_wall - center) @ tangent)
    along_posterior = np.abs((posterior_wall - center) @ tangent)
    if max(along_anterior.min(), along_posterior.min()) > MAX_WALL_OFFSET_MM:
        return failed("no wall point at the level (end of the canal mask)")
    a = anterior_wall[np.argmin(along_anterior)]
    b = posterior_wall[np.argmin(along_posterior)]
    qa, d_anterior = nearest_point(posterior_wall, a)      
    qb, d_posterior = nearest_point(anterior_wall, b)      
    result = succeeded((d_anterior + d_posterior) / 2, a, b)
    result.update(d_anterior_mm=d_anterior, d_posterior_mm=d_posterior, a_y=a[0], a_z=a[1], qa_y=qa[0], qa_z=qa[1], b_y=b[0], b_z=b[1], qb_y=qb[0], qb_z=qb[1])
    return result


def circle_from_two_points(p, q):
    center = (p + q) / 2
    return center, np.linalg.norm(p - center)


def circle_from_three_points(p, q, r):
    d = 2 * (p[0] * (q[1] - r[1]) + q[0] * (r[1] - p[1]) + r[0] * (p[1] - q[1]))
    if abs(d) < 1e-12:
        pairs = [(p, q), (p, r), (q, r)]
        farthest = max(pairs, key=lambda pair: np.linalg.norm(pair[0] - pair[1]))
        return circle_from_two_points(*farthest)
    pp, qq, rr = p @ p, q @ q, r @ r
    center_y = (pp * (q[1] - r[1]) + qq * (r[1] - p[1]) + rr * (p[1] - q[1])) / d
    center_z = (pp * (r[0] - q[0]) + qq * (p[0] - r[0]) + rr * (q[0] - p[0])) / d
    center = np.array([center_y, center_z])
    return center, np.linalg.norm(p - center)


def smallest_enclosing_circle(points, seed=0):

    points = np.asarray(points, dtype=float)
    points = points[np.random.default_rng(seed).permutation(len(points))]

    def is_outside(p, center, radius):
        return np.linalg.norm(p - center) > radius + 1e-9

    center, radius = points[0], 0.0
    for i in range(1, len(points)):
        if is_outside(points[i], center, radius):
            center, radius = points[i], 0.0
            for j in range(i):
                if is_outside(points[j], center, radius):
                    center, radius = circle_from_two_points(points[i], points[j])
                    for k in range(j):
                        if is_outside(points[k], center, radius):
                            center, radius = circle_from_three_points(points[i], points[j], points[k])
    return center, radius


def boundary_band(canal_part, point, spacing, half_length_mm=1.0, window_mm=15.0):

    spline, z_range = centerline(canal_part, spacing)
    if spline is None:
        return None, z_range, None
    center = point_on_centerline(spline, z_range, point)
    tangent = centerline_direction(spline, center[1])
    boundary = boundary_points(canal_part, spacing)
    near_level = np.linalg.norm(boundary - center, axis=1) <= window_mm
    in_band = np.abs((boundary - center) @ tangent) <= half_length_mm
    band = boundary[near_level & in_band]
    side = side_of_centerline(band, spline)
    if (side < 0).sum() < 2 or (side > 0).sum() < 2:
        return None, "the band does not reach both canal walls", None
    return band, center, tangent


def circumscribed_circle(canal_part, point, spacing, discs=None, half_length_mm=1.0):

    band, center_on_line, tangent = boundary_band(canal_part, point, spacing, half_length_mm)
    if band is None:
        return failed(center_on_line)              
    center, radius = smallest_enclosing_circle(band)
    on_circle = band[np.abs(np.linalg.norm(band - center, axis=1) - radius) < 1e-6]
    support = on_circle[np.argsort(on_circle[:, 1])][:3]

    normal = np.array([tangent[1], -tangent[0]])
    result = succeeded(2 * radius, center - radius * normal, center + radius * normal)
    result.update(center_y=float(center[0]), center_z=float(center[1]), radius_mm=float(radius),
                  band_half_length_mm=float(half_length_mm), n_band_points=len(band))
    for number in range(3):
        has_point = number < len(support)
        result[f"s{number + 1}_y"] = float(support[number][0]) if has_point else np.nan
        result[f"s{number + 1}_z"] = float(support[number][1]) if has_point else np.nan
    return result


MEASURE = {
    "HZ": horizontal_chord, 
    "CN": centerline_normal_chord, 
    "DP": disc_parallel_chord,
    "IC": inscribed_circle, 
    "WD": wall_distance, 
    "CC": circumscribed_circle
    }
