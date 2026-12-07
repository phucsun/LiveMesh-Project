import numpy as np

REGION_NAMES = ("brow", "eye", "nose", "cheek", "mouth")

_LMK_GROUPS = {
    "brow": list(range(17, 27)),
    "eye": list(range(36, 48)),
    "nose": list(range(27, 36)),
    "mouth": list(range(48, 68)),
}

_CHEEK_PAIRS = [
    (36, 48),
    (45, 54),
    (41, 48),
    (46, 54),
    (31, 3),
    (35, 13),
    (48, 4),
    (54, 12),
]

_MAX_DIST_IOD = 0.55


def build_regions(flame, shape=None, max_dist_iod=_MAX_DIST_IOD):
    if shape is None:
        shape = np.zeros(flame.n_shape, dtype=np.float32)
    verts = flame.neutral(shape)
    lmk = flame.landmarks(verts)
    iod = flame.interocular(verts)

    anchors, owners = [], []
    for name, ids in _LMK_GROUPS.items():
        for i in ids:
            anchors.append(lmk[i])
            owners.append(name)
    for a, b in _CHEEK_PAIRS:
        anchors.append(0.5 * (lmk[a] + lmk[b]))
        owners.append("cheek")

    anchors = np.stack(anchors)
    owners = np.array(owners)

    d2 = ((verts[:, None, :] - anchors[None, :, :]) ** 2).sum(-1)
    nearest = d2.argmin(axis=1)
    dist = np.sqrt(d2[np.arange(verts.shape[0]), nearest])

    keep = dist <= (max_dist_iod * iod)
    assigned = owners[nearest]

    regions = {}
    for name in REGION_NAMES:
        idx = np.where(keep & (assigned == name))[0]
        regions[name] = idx.astype(np.int64)
    return regions


def region_summary(regions, n_verts):
    total = sum(len(v) for v in regions.values())
    parts = " ".join(f"{k}={len(v)}" for k, v in regions.items())
    return f"{parts} | tổng={total}/{n_verts} ({100.0 * total / n_verts:.0f}% mesh)"


def export_region_obj(flame, regions, out_path, shape=None):
    if shape is None:
        shape = np.zeros(flame.n_shape, dtype=np.float32)
    verts = flame.neutral(shape)

    palette = {
        "brow": (0.95, 0.30, 0.30),
        "eye": (0.30, 0.60, 0.95),
        "nose": (0.95, 0.80, 0.25),
        "cheek": (0.35, 0.85, 0.45),
        "mouth": (0.80, 0.35, 0.90),
    }
    colors = np.full((verts.shape[0], 3), 0.55, dtype=np.float32)
    for name, idx in regions.items():
        colors[idx] = palette[name]

    with open(str(out_path), "w") as f:
        f.write("# FLAME regions — xám: không thuộc vùng nào\n")
        for v, c in zip(verts, colors):
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {c[0]:.3f} {c[1]:.3f} {c[2]:.3f}\n")
        for tri in flame.faces:
            f.write(f"f {tri[0] + 1} {tri[1] + 1} {tri[2] + 1}\n")
    return out_path
