import trimesh

from spine_seg.imaris import load_mesh


def test_wrl_reader(tmp_path):
    b = trimesh.creation.box((2, 2, 2))
    points = ",".join(" ".join(map(str, v)) for v in b.vertices)
    faces = ",".join(f"{a},{c},{d},-1" for a, c, d in b.faces)
    path = tmp_path / "box.wrl"
    path.write_text(f"#VRML V2.0 utf8\nShape {{ geometry IndexedFaceSet {{ coord Coordinate {{ point [{points}] }} "
                    f"coordIndex [{faces}] }} }}")
    assert abs(load_mesh(str(path)).volume - 8.0) < 1e-6
