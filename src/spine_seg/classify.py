"""Rule-based branch classification."""


def classify_branch(free_ends, m, params):
    ok = (
        free_ends >= 1
        and params["min_branch_length_um"] <= m["length_um"] <= params["spine_max_length_um"]
        and m["head_radius_um"] >= params["spine_head_neck_ratio"] * 0 + params["spine_min_head_radius_um"]
        and m["head_neck_ratio"] >= params["spine_head_neck_ratio"]
    )
    return "spine" if ok else "dendrite"
