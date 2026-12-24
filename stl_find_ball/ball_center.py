import math
import os

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree
import trimesh
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - tqdm is only used for progress display
    def tqdm(iterable, **_kwargs):
        return iterable


# -------------------
# Upgrade: Curvature Radius + Normal → Direct Sphere Center Calculation
# -------------------
def estimate_sphere_center(points, center_idx=0):
    pts = np.asarray(points, dtype=np.float64)
    p0 = pts[center_idx]
    neighbors = np.delete(pts, center_idx, 0)
    q = neighbors - p0

    # PCA for normal vector
    cov = q.T @ q / q.shape[0]
    eig_vals, eig_vecs = np.linalg.eigh(cov)
    n = eig_vecs[:, 0]
    n = n / np.linalg.norm(n)

    # Coordinate system
    if np.abs(n[0]) < 0.9:
        u = np.cross(n, [1, 0, 0])
    else:
        u = np.cross(n, [0, 1, 0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)

    u_coords = q @ u
    v_coords = q @ v
    z_coords = q @ n

    A = np.column_stack([u_coords**2, u_coords*v_coords, v_coords**2])
    z = z_coords
    abc, *_ = np.linalg.lstsq(A, z, rcond=None)
    a, b, c = abc

    S = np.array([[2*a, b], [b, 2*c]])
    k1, k2 = np.linalg.eigvalsh(S)
    eps = 1e-8
    R_mean = 2.0 / (np.abs(k1) + np.abs(k2) + eps)

    sign = np.sign(z_coords.mean())
    sphere_center = p0 + sign * n * R_mean
    return sphere_center, R_mean

# -------------------
# Union-Find
# -------------------
class UnionFind:
    def __init__(self, size):
        self.parent = np.arange(size)
    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x
    def union(self, x, y):
        fx, fy = self.find(x), self.find(y)
        if fx != fy:
            self.parent[fy] = fx

# -------------------
# Subfunctions after Splitting
# -------------------
def load_stl_points(stl_path):
    if not os.path.isfile(stl_path):
        raise FileNotFoundError(f"{stl_path}")
    
    mesh = trimesh.load(stl_path)
    pts = np.unique(mesh.vertices, axis=0).astype(np.float32) # type:ignore
    return mesh, pts


def _indexed_stl(stl_path):
    """Weld identical STL corners without retaining a float64 triangle soup."""
    with open(stl_path, "rb") as stream:
        data = trimesh.exchange.stl.load_stl(stream)
    if "vertices" not in data:
        # Multi-solid ASCII files can contain several named geometries.
        mesh = trimesh.load_mesh(stl_path, process=True)
        return np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int32)
    corners = np.require(data["vertices"], dtype=np.float32, requirements=["C", "W"])
    del data
    if not np.isfinite(corners).all():
        raise ValueError(f"Non-finite coordinates in {stl_path}")
    # Compare all three float32 values at once, with identical bits for +/-0.
    corners[corners == 0] = 0
    keys = corners.view(np.dtype((np.void, 3 * corners.itemsize))).ravel()
    unique, inverse = np.unique(keys, return_inverse=True)
    return unique.view(np.float32).reshape(-1, 3), inverse.reshape(-1, 3).astype(np.int32)


def _reversed_components(points, normals, labels, closed):
    """Infer winding per component from unnormalized area-weighted normals."""
    # On a closed surface the signed volume is independent of the origin.
    flux = np.einsum("ij,ij->i", points, normals)
    reverse = np.bincount(labels, weights=flux, minlength=len(closed)) < 0
    if closed.all():
        return reverse

    # On a cut scan the origin matters. Measure inward vs outward contributions
    # relative to each open component's own area-weighted centroid.
    mask = ~closed[labels]
    ids, p, n = labels[mask], points[mask], normals[mask]

    def totals(values):
        return np.bincount(ids, weights=values, minlength=len(closed))

    weights = np.linalg.norm(n, axis=1)
    area = totals(weights)
    centroid = np.column_stack(
        [totals(weights * p[:, axis]) / np.maximum(area, 1e-12) for axis in range(3)]
    )
    radial = np.einsum("ij,ij->i", p - centroid[ids], n)
    radial_sum = totals(radial)
    radial_absolute_sum = totals(np.abs(radial))
    normal_sum = np.column_stack([totals(n[:, axis]) for axis in range(3)])
    net_area = np.linalg.norm(normal_sum, axis=1)

    # A single sheet has a large net normal. Leave such sheets and components
    # with mixed evidence alone, even if they bend slightly inward.
    wraps = net_area < 0.75 * area
    inward = radial_sum < -0.25 * radial_absolute_sum
    reverse[~closed] = (wraps & inward)[~closed]
    return reverse


def _load_mesh_data(stl_path):
    """Compute area-weighted normals and orient each mesh component independently."""
    if not os.path.isfile(stl_path):
        raise FileNotFoundError(stl_path)
    points, faces = _indexed_stl(stl_path)
    if not len(points):
        raise ValueError(f"No triangular mesh data found in {stl_path}")

    # Each directed edge on a consistently wound closed component has a
    # reverse edge. Sparse adjacency avoids building a full face adjacency map.
    edges = csr_matrix(
        (np.ones(faces.size, dtype=np.int8), (faces.ravel(), faces[:, [1, 2, 0]].ravel())),
        shape=(len(points), len(points)),
    )
    components, labels = connected_components(edges, directed=False)
    unbalanced = (edges != edges.T).nonzero()[0]
    closed = np.ones(components, dtype=bool)
    closed[labels[unbalanced]] = False
    del edges

    a, b, c = faces.T
    cross = np.cross(points[b] - points[a], points[c] - points[a])
    normals = np.zeros_like(points)
    for axis in range(3):
        for corner in faces.T:
            normals[:, axis] += np.bincount(corner, weights=cross[:, axis], minlength=len(points))
    del cross
    reverse = _reversed_components(points, normals, labels, closed)
    normals[reverse[labels]] *= -1
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return faces, points, normals


def _sample_indices(points, max_points):
    """Select a deterministic, low-memory subset of vertices."""
    n = len(points)
    if max_points is None or max_points <= 0 or n <= max_points:
        return np.arange(n, dtype=np.int64)
    # Random sampling avoids spatial bias from vertex arrays sorted by coordinate.
    # A fixed seed makes runs reproducible without storing a permutation of all
    # vertices or touching the full point cloud with extra temporary arrays.
    rng = np.random.default_rng(0)
    return rng.choice(n, size=max_points, replace=False)


def _vote_peaks(points, normals, radius, min_votes, limit):
    """Accumulate center votes only in occupied cells, without a dense 3-D grid."""
    votes = points - radius * normals
    width = 0.35 * radius
    cells = np.floor((votes - votes.min(axis=0)) / width).astype(np.int64)
    # Compare the occupied triples directly, even if a dense grid would exceed
    # the range of a platform index (very small markers in a large scene).
    keys = cells.view(np.dtype((np.void, 3 * cells.itemsize))).ravel()
    _, group, counts = np.unique(keys, return_inverse=True, return_counts=True)

    def sums(values):
        return np.column_stack([np.bincount(group, weights=v) for v in values.T])

    # A plane sends many parallel votes. A sphere's normals span multiple
    # directions, so their vector sum is small relative to the number of votes.
    strength = counts - np.linalg.norm(sums(normals), axis=1)
    valid = np.flatnonzero((counts >= min_votes) & (strength >= 0.15 * counts))
    if not len(valid):
        return []
    centers = sums(votes)[valid] / counts[valid, None]
    order = np.argsort(-strength[valid])
    # Suppress neighboring cells without chaining distant peaks together.
    suppressed = np.zeros(len(valid), dtype=bool)
    peaks = []
    for i in order:
        if suppressed[i]:
            continue
        peaks.append((centers[i], radius, strength[valid[i]]))
        if len(peaks) >= limit:
            break
        delta = centers - centers[i]
        suppressed |= np.einsum("ij,ij->i", delta, delta) < (0.7 * radius) ** 2
    return peaks


def _estimate_surface_candidates(
    points, normals, sample_indices, tree, k, max_ball_size, min_ball_size,
    batch_size=4096, min_votes=3, peak_limit=32,
):
    """Vote behind smoothed outward normals at the requested radius scales."""
    sampled = points[sample_indices]
    smoothed = np.empty_like(sampled)
    k = min(k, len(points))
    for start in range(0, len(sample_indices), batch_size):
        batch = slice(start, start + batch_size)
        _, nn = tree.query(sampled[batch], k=k, workers=4)
        neighbors = normals[nn]
        # Exclude the opposite wall of thin structures from the average.
        reference = normals[sample_indices[batch]]
        aligned = np.einsum("ijk,ik->ij", neighbors, reference) > 0
        smoothed[batch] = np.einsum("ijk,ij->ik", neighbors, aligned)
    lengths = np.linalg.norm(smoothed, axis=1)
    valid = lengths > 1e-6
    sampled = sampled[valid]
    smoothed = smoothed[valid] / lengths[valid, None]

    peaks = []
    if len(sampled):
        # Logarithmic bins keep the radius mismatch below about 15% at every scale.
        steps = max(1, math.ceil(math.log(max_ball_size / min_ball_size, 1.3)))
        edges = np.geomspace(min_ball_size, max_ball_size, steps + 1)
        for radius in np.sqrt(edges[1:] * edges[:-1]):
            peaks.extend(_vote_peaks(sampled, smoothed, radius, min_votes, peak_limit))
    if not peaks:
        return np.empty((0, 3)), np.empty(0), np.empty(0)
    centers, radii, strengths = zip(*peaks)
    return np.asarray(centers), np.asarray(radii), np.asarray(strengths)


def _angular_coverage(directions):
    """Smallest directional variance, near zero for a cap or a thin ring."""
    spread = directions - directions.mean(axis=0)
    return np.linalg.eigvalsh(spread.T @ spread / len(directions))[0]


def _refine_exterior_sphere(points, normals, tree, center, radius, dist_tol_ratio):
    """Fit the full-resolution shell with a robust geometric least-squares loss."""
    ids = tree.query_ball_point(center, radius * 1.65)
    if len(ids) < 8:
        return None
    local, local_normals = points[ids], normals[ids]
    c, r = center.astype(np.float64), float(radius)
    for iteration in range(35):
        if iteration == 6:
            # A center near the edge of the vote cell can initially miss part
            # of the shell. Re-query around the current fit before converging.
            ids = tree.query_ball_point(c, r * 1.5)
            local, local_normals = points[ids], normals[ids]
        delta = local - c
        distances = np.linalg.norm(delta, axis=1)
        directions = delta / np.maximum(distances[:, None], 1e-12)
        agreement = np.einsum("ij,ij->i", local_normals, directions)
        residual = distances - r
        # Start wide enough to recover from a coarse vote, then downweight
        # the attachment and stray surface points outside the reconstructed ball.
        band = r * (0.32 if iteration < 2 else 0.16)
        keep = (np.abs(residual) < band) & (agreement > 0.60)
        if np.count_nonzero(keep) < 8:
            return None
        weights = (1 - (residual[keep] / band) ** 2) * agreement[keep]
        design = np.column_stack((directions[keep], np.ones(len(weights))))
        step, _, rank, _ = np.linalg.lstsq(
            design * weights[:, None], residual[keep] * weights, rcond=None
        )
        if rank < 4:
            return None
        c += step[:3]
        r += step[3]
        if not 0.7 * radius <= r <= 1.3 * radius or np.linalg.norm(c - center) > radius * 0.5:
            return None
        if iteration == 5:
            # Avoid spending the remaining iterations on flat patches or ridges.
            if _angular_coverage(directions[keep]) < 0.08:
                return None
        if iteration >= 6 and np.linalg.norm(step) < 1e-5 * r:
            break

    delta = local - c
    distances = np.linalg.norm(delta, axis=1)
    directions = delta / np.maximum(distances[:, None], 1e-12)
    agreement = np.einsum("ij,ij->i", local_normals, directions)
    error = np.abs(distances - r) / r
    covered = (error < 0.18) & (agreement > 0.65)
    if np.count_nonzero(covered) < 8:
        return None
    # Centering the directions makes narrow caps and cylindrical bands fail
    # even if they have many vertices close to a nominal sphere.
    coverage = _angular_coverage(directions[covered])
    rms = np.sqrt(np.mean(error[covered] ** 2))
    support = np.count_nonzero(covered & (error <= dist_tol_ratio))
    if np.mean(agreement[covered]) < 0.89:
        return None
    return c, r, support, coverage, rms


def _visible_from_outside(points, faces, center, radius):
    """Check the front and back depth through the fitted center in three views."""
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        # Only triangles that straddle this scan line need an intersection test.
        side = points[:, u] < center[u]
        a, b, c = faces.T
        crossing = (side[a] != side[b]) | (side[a] != side[c])
        tri = points[faces[crossing]] - center
        # Barycentric coordinates of the projected center, before normalization.
        x, y = tri[:, :, u], tri[:, :, v]
        weights = np.cross(x, y)
        inside = (weights.min(axis=1) >= 0) | (weights.max(axis=1) <= 0)
        area = weights.sum(axis=1)
        hit = inside & (area != 0)
        if not hit.any():
            continue
        depth = np.einsum("ij,ij->i", weights[hit], tri[hit, :, axis]) / area[hit]
        if any(0.8 * radius <= d <= 1.2 * radius for d in (depth.max(), -depth.min())):
            return True
    return False


def compute_sphere_centers_and_radii(pts, indices, k):
    n = len(pts)
    sphere_centers = np.zeros((n, 3), dtype=np.float32)
    radii = np.zeros(n, dtype=np.float32)
    for i in tqdm(range(n)):
        nb_pts = pts[indices[i]]
        c, r = estimate_sphere_center(nb_pts, center_idx=0)
        sphere_centers[i] = c
        radii[i] = r
    return sphere_centers, radii

def cluster_by_sphere_center(pts, sphere_centers, radii, indices, dist_tol_ratio):
    n = len(pts)
    uf = UnionFind(n)
    for i in tqdm(range(n)):
        r_i = radii[i]
        c_i = sphere_centers[i]
        max_dist = r_i * dist_tol_ratio
        for j in indices[i]:
            if i == j: continue
            c_j = sphere_centers[j]
            dist = np.linalg.norm(c_i - c_j)
            if dist < max_dist:
                uf.union(i, j)
    return uf

def extract_clusters(uf, min_cluster_size):
    components = {}
    for i in tqdm(range(len(uf.parent))):
        r = uf.find(i)
        if r not in components:
            components[r] = []
        components[r].append(i)
    return [comp for comp in components.values() if len(comp) >= min_cluster_size]

def generate_initial_spheres(clusters, sphere_centers, radii, max_dist, max_ball_siz):
    spheres = []
    for idx in tqdm(range(len(clusters))):
        comp = clusters[idx]
        avg_center = sphere_centers[comp].mean(axis=0)
        avg_radius = np.median(radii[comp])
        if avg_radius <= 0.3 * max_dist and avg_radius <= max_ball_siz:
            spheres.append((avg_center, avg_radius))
    return spheres

# ---------------------------
# SVD Sphere Fitting
# ---------------------------
def fit_sphere_from_points(merge_pts):
    pts = np.asarray(merge_pts, dtype=np.float64)
    n = pts.shape[0]
    if n < 4:
        return None, None

    # Centering improves conditioning for STL files with large world offsets.
    origin = pts.mean(axis=0)
    q = pts - origin
    A = np.empty((n, 4), dtype=np.float64)
    A[:, :3] = 2.0 * q
    A[:, 3] = 1.0
    b = np.einsum("ij,ij->i", q, q)

    try:
        coef, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None, None
    if rank < 4:
        return None, None
    local_center = coef[:3]
    r_sq = float(np.dot(local_center, local_center) + coef[3])
    if not np.isfinite(r_sq) or r_sq <= 1e-12:
        return None, None
    r = np.sqrt(r_sq)
    return origin + local_center, r

def get_shell_point_mask(pts, center, r, dist_tol_ratio):
    d = np.linalg.norm(pts - center, axis=1)
    return (d >= (1 - dist_tol_ratio)*r) & (d <= (1 + dist_tol_ratio)*r)

# ========================
# Spherical Shell Point Count Statistics
# ========================
def count_shell_points(pts, center, r, dist_tol_ratio):
    """Count points within the spherical shell range (1±ratio)*r"""
    mask = get_shell_point_mask(pts, center, r, dist_tol_ratio)
    return int(np.sum(mask))

# ---------------------------
# Sphere Merging
# ---------------------------
def merge_overlapping_spheres(pts, spheres_now, dist_tol_ratio, merge_ball_tol_ratio):
    while True:
        spheres_nxt = []
        for idx_now in tqdm(range(len(spheres_now))):
            c, r = spheres_now[idx_now]
            merged = False
            for i in range(len(spheres_nxt)):
                fc, fr = spheres_nxt[i]
                dist = np.linalg.norm(c - fc)
                if dist < max(fr, r):
                    if dist / max(fr, r) <= merge_ball_tol_ratio:
                        # Get point set using abstract function
                        mask1 = get_shell_point_mask(pts, fc, fr, dist_tol_ratio)
                        mask2 = get_shell_point_mask(pts, c, r, dist_tol_ratio)
                        merge_pts = pts[mask1 | mask2]
                        if len(merge_pts) < 10:
                            continue
                        new_c, new_r = fit_sphere_from_points(merge_pts)
                        if new_c is None:
                            continue
                        spheres_nxt[i] = (new_c, new_r)
                        merged = True
                        break
            if not merged:
                spheres_nxt.append((c, r))
        if len(spheres_now) == len(spheres_nxt):
            break
        spheres_now = sorted(spheres_nxt, key=lambda x: -x[1])
    return spheres_now

# ---------------------------
# Sphere Iterative Optimization
# ---------------------------
def refine_spheres(pts, spheres, dist_tol_ratio, max_iter=20):
    optimized = []
    for idx_now in tqdm(range(len(spheres))):
        c0, r0  = spheres[idx_now]
        c, r = np.copy(c0), r0
        for _ in range(max_iter):
            # Count using abstract function
            cnt_now = count_shell_points(pts, c, r, dist_tol_ratio)
            score_now = cnt_now / (r ** 2)
            shell_pts = pts[get_shell_point_mask(pts, c, r, dist_tol_ratio)]

            new_c, new_r = fit_sphere_from_points(shell_pts)
            if new_c is None or (new_r is None or new_r < 1e-6):
                break

            # Count using abstract function
            cnt_nxt = count_shell_points(pts, new_c, new_r, dist_tol_ratio)
            score_nxt = cnt_nxt / (new_r ** 2)

            if score_nxt > score_now:
                c, r = new_c, new_r
            else:
                break
        optimized.append((c, r))
    return optimized

# Calculate the farthest point pair of the point cloud
def compute_max_point_distance(pts):
    # Find extreme points of each axis and calculate the distance between them
    if len(pts) == 0:
        return 0.0
    # Max/min points of each axis
    x_min = pts[np.argmin(pts[:,0])]
    x_max = pts[np.argmax(pts[:,0])]
    y_min = pts[np.argmin(pts[:,1])]
    y_max = pts[np.argmax(pts[:,1])]
    z_min = pts[np.argmin(pts[:,2])]
    z_max = pts[np.argmax(pts[:,2])]
    
    # Only calculate distances between these 6 points to get the approximate farthest point pair (sufficient precision and never out of memory)
    candidates = np.array([x_min, x_max, y_min, y_max, z_min, z_max])
    max_dist = 0.0
    for i in range(len(candidates)):
        for j in range(i+1, len(candidates)):
            d = np.linalg.norm(candidates[i] - candidates[j])
            if d > max_dist:
                max_dist = d
    return max_dist

# -------------------
# Main Function
# -------------------
def locate_sphere_in_stl(
    stl_path: str,
    k: int = 20, # Number of neighborhood points
    dist_tol_ratio: float = 0.05, # Distance tolerance ratio
    merge_ball_tol_ratio: float = 0.2, # Sphere merging condition
    min_cluster_size: int = 15, # Minimum cluster size
    max_ball_siz: float = 10.0, # Maximum sphere radius
    max_ball_cnt: int = 8,
    max_sample_points: int = 200_000,
    min_ball_size: float = 1.0,
    batch_size: int = 4096,
) -> list[tuple[tuple[float, float, float], float, float]]:
    """Return exterior markers as (center, fitted radius, score) in descending score order.

    Both radius bounds use STL coordinates. The result count is an upper limit.
    """
    if k < 4:
        raise ValueError("k must be at least 4")
    if not 0 < dist_tol_ratio < 1:
        raise ValueError("dist_tol_ratio must be between 0 and 1")
    if not 0 < min_ball_size <= max_ball_siz < math.inf:
        raise ValueError("ball radius limits must satisfy 0 < min_ball_size <= max_ball_siz")
    if min_cluster_size < 1 or max_ball_cnt < 1 or batch_size < 1:
        raise ValueError("cluster size, result count, and batch size must be positive")
    if max_sample_points < 0:
        raise ValueError("max_sample_points must be zero or greater")
    if not np.isfinite(merge_ball_tol_ratio) or merge_ball_tol_ratio <= 0:
        raise ValueError("merge_ball_tol_ratio must be finite and greater than 0")

    print(f"Loading model {stl_path} ...")
    faces, pts, normals = _load_mesh_data(stl_path)
    if len(pts) < 4:
        return []
    print(f"Number of vertices: {len(pts)}")
    sample_indices = _sample_indices(pts, max_sample_points)
    print(f"Voting for sphere centers using {len(sample_indices)} vertices ...")
    tree = KDTree(pts)
    min_votes = max(3, round(min_cluster_size * len(sample_indices) / len(pts) / 4))
    centers, radii, _ = _estimate_surface_candidates(
        pts, normals, sample_indices, tree, k, max_ball_siz, min_ball_size,
        batch_size=batch_size, min_votes=min_votes, peak_limit=max(32, max_ball_cnt * 4),
    )
    print(f"Candidate peaks: {len(centers)}")
    refined = []
    for center, radius in zip(centers, radii):
        result = _refine_exterior_sphere(pts, normals, tree, center, radius, dist_tol_ratio)
        if result is None:
            continue
        c, r, support, angular_coverage, fit_error = result
        # Allow for float32 STL roundoff at an inclusive radius boundary.
        if not min_ball_size * (1 - 1e-6) <= r <= max_ball_siz * (1 + 1e-6):
            continue
        r = min(max_ball_siz, max(min_ball_size, r))
        if support < max(8, min_cluster_size):
            continue
        if angular_coverage < 0.16 or fit_error > 0.085:
            continue
        score = support / (4.0 * math.pi * r * r)
        score *= min(1.0, angular_coverage / 0.20) / (1.0 + 5.0 * fit_error)
        refined.append((c, r, score))

    # Check visibility only for distinct, high-scoring fits.
    refined.sort(key=lambda item: -item[2])
    selected = []
    for candidate in refined:
        c, r, score = candidate
        if any(np.linalg.norm(c - other_c) < merge_ball_tol_ratio * max(r, other_r)
               for other_c, other_r, _ in selected):
            continue
        if not _visible_from_outside(pts, faces, c, r):
            continue
        selected.append(candidate)
        if len(selected) >= max_ball_cnt:
            break
    print(f"Final number of spheres: {len(selected)}")
    return [
        ((float(c[0]), float(c[1]), float(c[2])), float(r), float(score))
        for c, r, score in selected
    ]

# -------------------
# VTK Visualization and Segmentation
# -------------------
def _require_vtk():
    try:
        import vtk
    except ImportError as exc:
        raise ImportError(
            "VTK is required for visualization. Run 'uv sync --extra visualization' "
            "or install 'stl-find-ball[visualization]'."
        ) from exc
    return vtk


def color_points_by_shell(polydata, spheres, dist_tol_ratio):
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    points = vtk_to_numpy(polydata.GetPoints().GetData())
    colors = np.full((len(points), 3), 255, dtype=np.uint8)
    for center, radius, _ in spheres:
        colors[get_shell_point_mask(points, center, radius, dist_tol_ratio), 2] = 0
    scalars = numpy_to_vtk(colors, deep=True)
    scalars.SetName("Colors")
    polydata.GetPointData().SetScalars(scalars)


def create_sphere_actor(c, r, alpha:float):
    vtk = _require_vtk()
    src = vtk.vtkSphereSource()
    src.SetCenter(*c)
    src.SetRadius(r)
    src.SetThetaResolution(30)
    src.SetPhiResolution(30)
    m = vtk.vtkPolyDataMapper()
    m.SetInputConnection(src.GetOutputPort())
    a = vtk.vtkActor()
    a.SetMapper(m)
    a.GetProperty().SetColor(1,0.2,0.2)
    a.GetProperty().SetOpacity(alpha)
    return a

def vtk_visualization(stl_path: str, spheres: list, dist_tol_ratio: float = 0.1):
    """Display saved (center, radius) pairs or scored detector results on an STL."""
    vtk = _require_vtk()
    if not os.path.isfile(stl_path):
        raise FileNotFoundError(stl_path)
    print("\nStarting VTK 3D visualization...")

    renWin = vtk.vtkRenderWindow()
    renWin.SetSize(1000, 800)
    ren = vtk.vtkRenderer()
    renWin.AddRenderer(ren)
    iren = vtk.vtkRenderWindowInteractor()
    iren.SetRenderWindow(renWin)

    reader = vtk.vtkSTLReader()
    reader.SetFileName(stl_path)
    reader.Update()
    polydata = reader.GetOutput()
    if not polydata.GetNumberOfPolys():
        raise ValueError(f"No triangles found in STL file: {stl_path}")

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(polydata)
    if spheres and len(spheres[0]) == 3:
        color_points_by_shell(polydata, spheres, dist_tol_ratio)
        mapper.ScalarVisibilityOn()
        mapper.SetScalarModeToUsePointData()
        print("Fitted exterior spheres:")
        max_score = max(score for _, _, score in spheres)
        for i, (c, r, score) in enumerate(spheres, start=1):
            print(f"Sphere {i:2d} | Center {np.round(c, 3)} | Radius {r:6.3f} | Score {score:6.2f} |")
            ren.AddActor(create_sphere_actor(c, r, score / max_score * 0.8))
    else:
        # Keep the original mesh uncolored for visual comparison with saved spheres.
        mapper.ScalarVisibilityOff()
        print(f"Showing {len(spheres)} sphere(s).")
        for c, r in spheres:
            ren.AddActor(create_sphere_actor(c, r, 0.65))

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetOpacity(0.5)
    ren.AddActor(actor)

    # Start face-on to the markers when they lie approximately in one plane.
    if len(spheres) >= 3:
        centers = np.array([sphere[0] for sphere in spheres], dtype=float)
        target = centers.mean(axis=0)
        _, spread, axes = np.linalg.svd(centers - target, full_matrices=False)
        if spread[1] > 1e-6 and spread[2] < 0.4 * spread[1]:
            view = axes[-1]
            if np.dot(view, target - polydata.GetCenter()) < 0:
                view = -view
            camera = ren.GetActiveCamera()
            camera.SetFocalPoint(*target)
            camera.SetPosition(*(target + view))
            camera.SetViewUp((0, 0, 1) if abs(view[2]) < 0.9 else (0, 1, 0))
    ren.ResetCamera()
    ren.SetBackground(0.1,0.1,0.1)
    renWin.Render()
    iren.Start()

# -------------------
# Main Program
# -------------------
if __name__ == "__main__":
    import os
    DIRNOW = os.path.dirname(os.path.abspath(__file__))
    ROOT_DIR = os.path.dirname(DIRNOW)
    TEST_DATA_PATH = os.path.join(ROOT_DIR, "test_data")

    for filename in os.listdir(TEST_DATA_PATH):
        if not filename.endswith(".stl"):
            continue
        print("=" * 60)
        stl_path = os.path.join(TEST_DATA_PATH, filename)
        detected_spheres = locate_sphere_in_stl(
            stl_path=stl_path,
            k=30,
            max_ball_cnt= 8 if filename.find("XH-") != -1 else 4
        )
        vtk_visualization(stl_path, detected_spheres)
