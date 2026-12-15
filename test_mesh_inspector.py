import unittest
import numpy as np
import trimesh
from mesh_inspector import inspect_mesh


class MeshInspectorTests(unittest.TestCase):
    def test_closed_box(self):
        report, *_ = inspect_mesh(trimesh.creation.box())
        self.assertTrue(report["basic_checks_pass"])
        self.assertEqual(report["boundary_edges"], 0)

    def test_missing_triangle(self):
        mesh = trimesh.creation.box()
        mesh.update_faces(np.arange(len(mesh.faces)) != 0)
        report, *_ = inspect_mesh(mesh)
        self.assertEqual(report["boundary_edges"], 3)
        self.assertEqual(report["boundary_loops"], 1)
        self.assertFalse(report["edge_closed"])

    def test_nonmanifold(self):
        mesh = trimesh.Trimesh(vertices=[[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,-1,0]],
            faces=[[0,1,2],[1,0,3],[0,1,4]], process=False)
        report, *_ = inspect_mesh(mesh)
        self.assertEqual(report["non_manifold_edges"], 1)

    def test_duplicate(self):
        mesh = trimesh.creation.box()
        mesh = trimesh.Trimesh(vertices=mesh.vertices,
            faces=np.vstack([mesh.faces, mesh.faces[0]]), process=False)
        report, *_ = inspect_mesh(mesh)
        self.assertEqual(report["duplicate_faces"], 1)

    def test_two_open_regions(self):
        meshes = []
        for x in (0, 3):
            m = trimesh.creation.box()
            m.apply_translation([x,0,0])
            m.update_faces(np.arange(len(m.faces)) != 0)
            meshes.append(m)
        report, *_ = inspect_mesh(trimesh.util.concatenate(meshes))
        self.assertEqual(report["boundary_loops"], 2)
        self.assertEqual(report["boundary_edges"], 6)


if __name__ == "__main__":
    unittest.main()
