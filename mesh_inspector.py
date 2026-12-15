"""Independent triangle-mesh topology inspector (no GPU required)."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh


def inspect_mesh(mesh, weld=True):
    # Work on geometry only: do not modify source or its UV seams.
    m = trimesh.Trimesh(vertices=np.asarray(mesh.vertices).copy(),
                       faces=np.asarray(mesh.faces).copy(), process=False)
    if weld:
        m.merge_vertices()
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    if not len(f) or not np.isfinite(v).all():
        raise ValueError("Mesh must contain triangles and finite vertices")
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = unique[counts == 1]
    nonmanifold = unique[counts > 2]
    graph = defaultdict(set)
    for a, b in boundary.tolist():
        graph[a].add(b)
        graph[b].add(a)
    unseen = set(graph)
    regions = []
    while unseen:
        start = min(unseen)
        stack = [start]
        component = set()
        unseen.remove(start)
        while stack:
            a = stack.pop()
            component.add(a)
            for q in graph[a]:
                if q in unseen:
                    unseen.remove(q)
                    stack.append(q)
        ids = sorted(component)
        pairs = [(a, q) for a in ids for q in sorted(graph[a]) if a < q]
        perimeter = sum(float(np.linalg.norm(v[a] - v[q])) for a, q in pairs)
        regions.append(dict(vertex_ids=ids, edges=pairs,
                            closed_loop=all(len(graph[a]) == 2 for a in ids),
                            perimeter=perimeter, center=v[ids].mean(axis=0).tolist()))
    scale = float(np.linalg.norm(np.ptp(v, axis=0)))
    areas = m.area_faces
    degenerate = int(np.count_nonzero(areas <= max(scale**2 * 1e-12, 0.0)))
    duplicates = int(len(f) - len(np.unique(np.sort(f, axis=1), axis=0)))
    report = dict(vertices=int(len(v)), faces=int(len(f)), edges=int(len(unique)),
                  boundary_edges=int(len(boundary)), non_manifold_edges=int(len(nonmanifold)),
                  boundary_regions=len(regions),
                  boundary_loops=sum(x["closed_loop"] for x in regions),
                  boundary_edge_ratio=float(len(boundary)/len(unique)),
                  edge_closed=bool(np.all(counts == 2)),
                  winding_consistent=bool(m.is_winding_consistent),
                  degenerate_faces=degenerate, duplicate_faces=duplicates,
                  vertex_welding=weld, regions=regions)
    # Edge closure alone does not certify a valid solid.
    report["basic_checks_pass"] = bool(report["edge_closed"] and report["winding_consistent"]
                                       and not degenerate and not duplicates)
    return report, m, boundary, nonmanifold


def export_diagnostics(mesh, boundary, nonmanifold, path):
    """PLY copy with red boundary vertices, orange non-manifold vertices."""
    colors = np.tile([180, 180, 180, 255], (len(mesh.vertices), 1))
    colors[boundary.ravel()] = [255, 30, 30, 255]
    colors[nonmanifold.ravel()] = [255, 150, 0, 255]
    mesh.visual.vertex_colors = colors
    mesh.export(str(path))


def inspect_to_directory(mesh, output_dir, weld=True):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report, geometry, boundary, nonmanifold = inspect_mesh(mesh, weld)
    (out / "mesh_quality.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    export_diagnostics(geometry, boundary, nonmanifold, out / "mesh_diagnostics.ply")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", help="OBJ, PLY, STL or GLB triangle mesh")
    parser.add_argument("--output-dir", default="mesh_inspection")
    parser.add_argument("--no-weld", action="store_true")
    args = parser.parse_args()
    mesh = trimesh.load(args.mesh, force="mesh", process=False)
    report = inspect_to_directory(mesh, args.output_dir, not args.no_weld)
    print(json.dumps({k: v for k, v in report.items() if k != "regions"}, indent=2))


if __name__ == "__main__":
    main()
