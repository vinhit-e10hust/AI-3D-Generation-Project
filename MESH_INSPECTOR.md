# Project 3 — Mesh quality inspection

## Run
Install the existing project dependencies, or for standalone inspection install
`numpy trimesh==4.0.5`. No GPU or TripoSR weights are needed for the inspector.

```sh
python -m unittest test_mesh_inspector -v
python mesh_inspector.py output/0/mesh.obj --output-dir inspection
python run.py examples/chair.png --output-dir output --inspect-mesh
python gradio_app.py
```

In Gradio, generate an object, then click Inspect generated mesh. Download the
JSON and diagnostic PLY. Original OBJ/GLB are not modified. CLI inspection
during generation runs before UV baking; standalone inspection welds vertices
using Trimesh default precision unless --no-weld is supplied. Report indices
refer to the diagnostic geometry, not necessarily to the original file.

## MeshLab comparison
1. Import mesh_diagnostics.ply and inspect the red boundary vertices and orange
   non-manifold vertices (enable vertex colors). Colors mark vertices, not exact
   missing faces; orange takes precedence.
2. Use the filter search to find Compute Topological Measures and compare
   boundary edges and non-manifold edges, using the same welded geometry.
3. Search for Select Border or Select non Manifold Edges to inspect the location
   of defects. Filter names may vary by MeshLab version.
4. Save comparison screenshots and record counts, resolution, and runtime.

## Interpretation
A boundary edge has exactly one incident triangle. A non-manifold edge has
more than two. Boundary connected components with degree two at every vertex
are closed loops. A loop may be intentional (e.g. a sheet); it is not proof
of a missing surface. Perimeters and centers are in mesh coordinates.
Basic checks are not certification of a valid solid: vertex manifoldness,
self-intersection, shell nesting and geometry accuracy are not checked.
Degeneracy uses a scale-relative area threshold of 1e-12 times bounding box
diagonal squared. Welding can merge near-coincident vertices; compare with
--no-weld when diagnosing seams. PLY colors replace original material on the
diagnostic copy only.

## Research plan
- Generate synthetic closed and damaged meshes and compare counts with MeshLab.
- Run the same images at marching cubes resolutions 128, 192, 256, 320.
- Record topology metrics, extraction time and inspection time separately.
- Add vertex-manifold and self-intersection checks next.
- Add selective small-hole filling with before/after validation, retaining
  original models. Do not fill intentional openings automatically.
- Evaluate surface fidelity separately; closed topology does not imply
  accurate reconstruction.
