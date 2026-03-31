from dataclasses import dataclass

import numpy as np
import trimesh


@dataclass
class RepairStats:
    vertices_before: int = 0
    vertices_after: int = 0
    faces_before: int = 0
    faces_after: int = 0
    holes_filled: int = 0
    degenerate_removed: int = 0
    is_watertight: bool = False


class MeshProcessor:
    def __init__(self):
        self.original_mesh: trimesh.Trimesh | None = None
        self.repaired_mesh: trimesh.Trimesh | None = None
        self.hollowed_mesh: trimesh.Trimesh | None = None

    @property
    def current_mesh(self) -> trimesh.Trimesh | None:
        if self.hollowed_mesh is not None:
            return self.hollowed_mesh
        if self.repaired_mesh is not None:
            return self.repaired_mesh
        return self.original_mesh

    def load(self, filepath: str) -> trimesh.Trimesh:
        loaded = trimesh.load(filepath, force="mesh", process=False)
        if not isinstance(loaded, trimesh.Trimesh):
            raise ValueError(
                f"Datei enthält kein einzelnes Mesh (Typ: {type(loaded).__name__})"
            )
        self.original_mesh = loaded
        self.repaired_mesh = None
        self.hollowed_mesh = None
        return self.original_mesh

    def repair(self) -> RepairStats:
        if self.original_mesh is None:
            raise RuntimeError("Kein Mesh geladen")

        mesh = self.original_mesh.copy()
        stats = RepairStats(
            vertices_before=len(mesh.vertices),
            faces_before=len(mesh.faces),
        )

        mesh.merge_vertices()

        unique_mask = mesh.unique_faces()
        dup_count = len(mesh.faces) - len(unique_mask)
        if dup_count > 0:
            mesh.update_faces(unique_mask)

        non_degen = mesh.nondegenerate_faces()
        if not non_degen.all():
            stats.degenerate_removed = int((~non_degen).sum())
            mesh.update_faces(non_degen)

        trimesh.repair.fix_normals(mesh)
        trimesh.repair.fix_winding(mesh)

        holes_before = _count_boundary_loops(mesh)
        trimesh.repair.fill_holes(mesh)
        if not mesh.is_watertight:
            _cap_boundary_loops(mesh)
        holes_after = _count_boundary_loops(mesh)
        stats.holes_filled = max(0, holes_before - holes_after)

        stats.vertices_after = len(mesh.vertices)
        stats.faces_after = len(mesh.faces)
        stats.is_watertight = mesh.is_watertight

        self.repaired_mesh = mesh
        self.hollowed_mesh = None
        return stats

    def hollow(self, wall_thickness: float) -> trimesh.Trimesh:
        source = self.repaired_mesh if self.repaired_mesh is not None else self.original_mesh
        if source is None:
            raise RuntimeError("Kein Mesh geladen")

        outer = source.copy()
        n_verts = len(outer.vertices)

        vertex_normals = outer.vertex_normals.copy()
        norms = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
        norms[norms < 1e-10] = 1.0
        vertex_normals = vertex_normals / norms

        inner_vertices = outer.vertices - wall_thickness * vertex_normals

        inner_vertices = _laplacian_smooth(
            inner_vertices, outer.faces, iterations=5, lam=0.3
        )

        inner_vertices = _fix_penetrations(outer, inner_vertices, vertex_normals, wall_thickness)

        inner_faces_offset = outer.faces[:, ::-1] + n_verts

        combined_vertices = np.vstack([outer.vertices, inner_vertices])
        combined_faces = np.vstack([outer.faces, inner_faces_offset])

        boundary_edges = _find_boundary_edges(outer)
        if len(boundary_edges) > 0:
            stitch_faces = _stitch_boundaries(boundary_edges, n_verts)
            combined_faces = np.vstack([combined_faces, stitch_faces])

        hollowed = trimesh.Trimesh(
            vertices=combined_vertices,
            faces=combined_faces,
            process=True,
        )
        trimesh.repair.fix_normals(hollowed)

        self.hollowed_mesh = hollowed
        return hollowed

    def simplify(self, target_faces: int) -> trimesh.Trimesh:
        mesh = self.current_mesh
        if mesh is None:
            raise RuntimeError("Kein Mesh geladen")

        import fast_simplification

        target_faces = max(4, min(target_faces, len(mesh.faces)))
        target_reduction = 1.0 - (target_faces / len(mesh.faces))
        target_reduction = max(0.0, min(target_reduction, 1.0))

        verts_out, faces_out = fast_simplification.simplify(
            mesh.vertices.view(np.ndarray),
            mesh.faces.view(np.ndarray),
            target_reduction=target_reduction,
        )
        simplified = trimesh.Trimesh(vertices=verts_out, faces=faces_out, process=True)
        trimesh.repair.fix_normals(simplified)

        if self.hollowed_mesh is not None:
            self.hollowed_mesh = simplified
        elif self.repaired_mesh is not None:
            self.repaired_mesh = simplified
        else:
            self.original_mesh = simplified
        return simplified

    def process_all(self, wall_thickness: float) -> dict:
        """Reparieren + Löcher schließen + Aushöhlen in einem Schritt."""
        if self.original_mesh is None:
            raise RuntimeError("Kein Mesh geladen")

        repair_stats = self.repair()
        hollowed = self.hollow(wall_thickness)

        return {
            "repair_stats": repair_stats,
            "vertices": len(hollowed.vertices),
            "faces": len(hollowed.faces),
        }

    def export_stl(self, filepath: str) -> None:
        mesh = self.current_mesh
        if mesh is None:
            raise RuntimeError("Kein Mesh zum Exportieren")
        mesh.export(filepath, file_type="stl")


def _count_boundary_loops(mesh: trimesh.Trimesh) -> int:
    if mesh.is_watertight:
        return 0
    try:
        return len(mesh.outline().entities)
    except Exception:
        boundary = _find_boundary_edges(mesh)
        return len(boundary) // 3 if len(boundary) > 0 else 0


def _find_boundary_edges(mesh: trimesh.Trimesh) -> np.ndarray:
    edges = mesh.edges_sorted
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    return unique[counts == 1]


def _stitch_boundaries(boundary_edges: np.ndarray, vertex_offset: int) -> np.ndarray:
    faces = []
    for edge in boundary_edges:
        v0, v1 = edge
        v0_inner = v0 + vertex_offset
        v1_inner = v1 + vertex_offset
        faces.append([v0, v1, v1_inner])
        faces.append([v0, v1_inner, v0_inner])
    return np.array(faces, dtype=np.int64)


def _cap_boundary_loops(mesh: trimesh.Trimesh) -> None:
    """Close open boundaries by fan-triangulating each loop from its centroid."""
    from collections import defaultdict

    edges = mesh.edges_sorted
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = unique[counts == 1]
    if len(boundary) == 0:
        return

    adj: dict[int, list[int]] = defaultdict(list)
    for e in boundary:
        adj[e[0]].append(e[1])
        adj[e[1]].append(e[0])

    visited: set[int] = set()
    loops: list[list[int]] = []
    for start in adj:
        if start in visited:
            continue
        loop = [start]
        visited.add(start)
        cur = start
        while True:
            nexts = [n for n in adj[cur] if n not in visited]
            if not nexts:
                break
            cur = nexts[0]
            visited.add(cur)
            loop.append(cur)
        if len(loop) >= 3:
            loops.append(loop)

    if not loops:
        return

    verts_list = list(mesh.vertices)
    new_faces = []
    for loop in loops:
        centroid = np.mean(mesh.vertices[loop], axis=0)
        ci = len(verts_list)
        verts_list.append(centroid)
        for i in range(len(loop)):
            v0 = loop[i]
            v1 = loop[(i + 1) % len(loop)]
            new_faces.append([v0, v1, ci])

    all_verts = np.array(verts_list)
    all_faces = np.vstack([mesh.faces, np.array(new_faces, dtype=np.int64)])
    mesh.vertices = all_verts
    mesh.faces = all_faces
    trimesh.repair.fix_normals(mesh)


def _compute_safe_offset(mesh: trimesh.Trimesh, desired: float) -> np.ndarray:
    """Per-vertex offset using KD-tree to estimate local mesh thickness."""
    from scipy.spatial import cKDTree

    verts = mesh.vertices
    tree = cKDTree(verts)

    k = min(25, len(verts) - 1)
    dists, _ = tree.query(verts, k=k + 1)
    far_neighbor_dist = dists[:, -1]

    safe = np.minimum(desired, far_neighbor_dist * 0.4)
    return np.clip(safe, desired * 0.05, desired)


def _laplacian_smooth(
    vertices: np.ndarray,
    faces: np.ndarray,
    iterations: int = 10,
    lam: float = 0.5,
) -> np.ndarray:
    """Smooth vertex positions using uniform Laplacian, preserving topology."""
    from scipy.sparse import coo_matrix

    n = len(vertices)
    row = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2],
                          faces[:, 1], faces[:, 2], faces[:, 0]])
    col = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0],
                          faces[:, 0], faces[:, 1], faces[:, 2]])
    data = np.ones(len(row), dtype=np.float64)
    adj = coo_matrix((data, (row, col)), shape=(n, n)).tocsr()

    smoothed = vertices.copy()
    for _ in range(iterations):
        neighbor_sum = adj.dot(smoothed)
        counts = np.array(adj.sum(axis=1)).flatten()
        counts[counts == 0] = 1.0
        avg = neighbor_sum / counts[:, np.newaxis]
        smoothed = smoothed + lam * (avg - smoothed)

    return smoothed


def _fix_penetrations(
    outer: trimesh.Trimesh,
    inner_vertices: np.ndarray,
    normals: np.ndarray,
    wall_thickness: float,
) -> np.ndarray:
    """Ensure inner vertices are inside the outer surface with minimum wall thickness."""
    fixed = inner_vertices.copy()
    min_gap = wall_thickness * 0.15

    closest_pts, distances, face_ids = trimesh.proximity.closest_point(outer, fixed)

    face_normals = outer.face_normals[face_ids]
    to_inner = fixed - closest_pts
    dots = np.sum(to_inner * face_normals, axis=1)

    penetrated = dots > 0
    if penetrated.any():
        pen_idx = np.where(penetrated)[0]
        fixed[pen_idx] = closest_pts[pen_idx] - face_normals[pen_idx] * min_gap

    closest_pts2, distances2, face_ids2 = trimesh.proximity.closest_point(outer, fixed)
    too_close = distances2 < min_gap
    if too_close.any():
        tc_idx = np.where(too_close)[0]
        fn2 = outer.face_normals[face_ids2[tc_idx]]
        fixed[tc_idx] = closest_pts2[tc_idx] - fn2 * min_gap

    return fixed
