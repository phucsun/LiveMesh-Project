import numpy as np

JAW_JOINT = 2


def rodrigues(r):
    r = np.asarray(r, dtype=np.float32)
    theta = np.linalg.norm(r, axis=-1, keepdims=True)
    theta_safe = np.where(theta < 1e-8, 1.0, theta)
    k = r / theta_safe

    K = np.zeros(r.shape[:-1] + (3, 3), dtype=np.float32)
    K[..., 0, 1] = -k[..., 2]
    K[..., 0, 2] = k[..., 1]
    K[..., 1, 0] = k[..., 2]
    K[..., 1, 2] = -k[..., 0]
    K[..., 2, 0] = -k[..., 1]
    K[..., 2, 1] = k[..., 0]

    eye = np.broadcast_to(np.eye(3, dtype=np.float32), K.shape)
    s = np.sin(theta)[..., None]
    c = np.cos(theta)[..., None]
    R = eye + s * K + (1.0 - c) * (K @ K)

    R[theta[..., 0] < 1e-8] = np.eye(3, dtype=np.float32)
    return R


def _rigid_transform_chain(rot_mats, J, parents):
    N, K = rot_mats.shape[:2]

    rel_J = J.copy()
    rel_J[:, 1:] = J[:, 1:] - J[:, parents[1:]]

    T = np.zeros((N, K, 4, 4), dtype=np.float32)
    T[..., :3, :3] = rot_mats
    T[..., :3, 3] = rel_J
    T[..., 3, 3] = 1.0

    chain = [None] * K
    chain[0] = T[:, 0]
    for k in range(1, K):
        chain[k] = chain[int(parents[k])] @ T[:, k]
    A = np.stack(chain, axis=1)

    J_h = np.concatenate([J, np.zeros((N, K, 1), dtype=np.float32)], axis=-1)
    offset = np.einsum("nkij,nkj->nki", A, J_h)
    A = A.copy()
    A[..., 3] -= offset
    return A


class FlameNumpy:

    def __init__(self, npz_path):
        d = np.load(str(npz_path))
        self.v_template = d["v_template"].astype(np.float32)
        self.shapedirs_id = d["shapedirs_id"].astype(np.float32)
        self.shapedirs_exp = d["shapedirs_exp"].astype(np.float32)
        self.posedirs = d["posedirs"].astype(np.float32)
        self.J_regressor = d["J_regressor"].astype(np.float32)
        self.lbs_weights = d["lbs_weights"].astype(np.float32)
        self.parents = d["parents"].astype(np.int64)
        self.faces = d["faces"].astype(np.int64)
        self.lmk_faces_idx = (
            d["lmk_faces_idx"].astype(np.int64) if "lmk_faces_idx" in d.files else None
        )
        self.lmk_bary = (
            d["lmk_bary"].astype(np.float32) if "lmk_bary" in d.files else None
        )

        self.n_verts = self.v_template.shape[0]
        self.n_shape = self.shapedirs_id.shape[2]
        self.n_exp = self.shapedirs_exp.shape[2]
        self.n_joints = int(self.parents.shape[0])


    def _decode_chunk(self, v_id, exp, pose, zero_global):
        n = exp.shape[0]
        V, K = self.n_verts, self.n_joints

        v_shaped = v_id[None] + np.einsum("vdk,nk->nvd", self.shapedirs_exp, exp)
        J = np.einsum("kv,nvd->nkd", self.J_regressor, v_shaped)

        full_pose = np.zeros((n, K, 3), dtype=np.float32)
        if not zero_global:
            full_pose[:, 0] = pose[:, 0:3]
        full_pose[:, JAW_JOINT] = pose[:, 3:6]

        rot = rodrigues(full_pose.reshape(-1, 3)).reshape(n, K, 3, 3)

        eye3 = np.eye(3, dtype=np.float32)
        pose_feature = (rot[:, 1:] - eye3).reshape(n, -1)
        v_posed = v_shaped + (pose_feature @ self.posedirs).reshape(n, V, 3)

        A = _rigid_transform_chain(rot, J, self.parents)
        T = np.einsum("vk,nkij->nvij", self.lbs_weights, A)
        v_h = np.concatenate([v_posed, np.ones((n, V, 1), np.float32)], axis=-1)
        return np.einsum("nvij,nvj->nvi", T, v_h)[..., :3]


    def decode(self, shape, exp, pose, zero_global=True, chunk=64):
        shape = np.asarray(shape, dtype=np.float32).reshape(-1)
        exp = np.atleast_2d(np.asarray(exp, dtype=np.float32))
        pose = np.atleast_2d(np.asarray(pose, dtype=np.float32))

        if shape.shape[0] < self.n_shape:
            shape = np.pad(shape, (0, self.n_shape - shape.shape[0]))
        shape = shape[: self.n_shape]

        if exp.shape[1] < self.n_exp:
            exp = np.pad(exp, ((0, 0), (0, self.n_exp - exp.shape[1])))
        exp = exp[:, : self.n_exp]

        if pose.shape[1] < 6:
            pose = np.pad(pose, ((0, 0), (0, 6 - pose.shape[1])))
        pose = pose[:, :6]

        if exp.shape[0] != pose.shape[0]:
            raise ValueError(
                f"exp có {exp.shape[0]} frame nhưng pose có {pose.shape[0]} frame"
            )

        v_id = self.v_template + self.shapedirs_id @ shape

        N = exp.shape[0]
        out = np.empty((N, self.n_verts, 3), dtype=np.float32)
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            out[s:e] = self._decode_chunk(v_id, exp[s:e], pose[s:e], zero_global)
        return out

    def neutral(self, shape):
        return self.decode(
            shape,
            np.zeros((1, self.n_exp), np.float32),
            np.zeros((1, 6), np.float32),
            zero_global=True,
        )[0]

    def landmarks(self, verts):
        if self.lmk_faces_idx is None or self.lmk_bary is None:
            raise RuntimeError(
                "File .npz thiếu lmk_faces_idx/lmk_bary — chạy lại export_flame_npz"
            )
        tri = self.faces[self.lmk_faces_idx]
        if verts.ndim == 2:
            corners = verts[tri]
            return np.einsum("lcd,lc->ld", corners, self.lmk_bary)
        corners = verts[:, tri]
        return np.einsum("nlcd,lc->nld", corners, self.lmk_bary)

    def interocular(self, verts):
        if self.lmk_faces_idx is None:
            return float(np.ptp(verts[:, 0])) * 0.45
        lmk = self.landmarks(verts)
        d = float(np.linalg.norm(lmk[LMK_EYE_OUTER_L] - lmk[LMK_EYE_OUTER_R]))
        return d if d > 1e-6 else 1.0


LMK_EYE_OUTER_L = 36
LMK_EYE_OUTER_R = 45
