import math

import numpy as np

from .scoring import build_clip

SPEC_VERSION = "stage3-spec-v3"
N_SAMPLES = 32
EPS = 1e-12
REGIONS_2D = ("brow", "eye", "cheek", "mouth")
LMK_LIP_L, LMK_LIP_R, LMK_LIP_UP, LMK_LIP_LO = 48, 54, 62, 66

DEFAULT_PARAMS = {
    "tolerance_sec": 3.0,
    "timing_full_sec": 0.5,
    "offset_max_sec": 5.0,
    "offset_step_sec": 0.1,
    "beta": 2.0,
    "flow_floor_px": 0.1,
    "deform_floor_iod": 0.01,
    "rhythm_dmax": 0.25,
    "rhythm_band": 4,
    "plateau_eta": 0.05,
    "lip_scale_iod": 0.25,
    "lip_width_weight": 0.5,
    "pose_tol_deg": 45.0,
    "min_coverage": 0.5,
    "w_motion_amount": 1.0, "w_rhythm": 1.0,
    "w_region_mix": 1.0, "w_lip_aperture": 1.0, "w_head_pose": 1.0,
}
_PARAM_RANGE = {
    "tolerance_sec": (0.5, 10.0), "timing_full_sec": (0.0, 5.0),
    "offset_max_sec": (0.0, 30.0), "offset_step_sec": (0.02, 1.0), "beta": (0.1, 10.0),
    "flow_floor_px": (1e-4, 10.0), "deform_floor_iod": (1e-5, 1.0),
    "rhythm_dmax": (0.01, 1.0), "rhythm_band": (0, 16),
    "plateau_eta": (0.0, 0.5), "lip_scale_iod": (0.02, 2.0), "lip_width_weight": (0.0, 5.0),
    "pose_tol_deg": (1.0, 180.0), "min_coverage": (0.05, 1.0),
}
_WEIGHT_GROUPS = (("w_motion_amount", "w_rhythm"), ("w_region_mix", "w_lip_aperture", "w_head_pose"))


def resolve_params(params=None):
    out = dict(DEFAULT_PARAMS)
    for k, v in (params or {}).items():
        if k not in out or v is None or v == "":
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(v):
            continue
        lo, hi = _PARAM_RANGE.get(k, (0.0, 100.0))
        out[k] = float(min(hi, max(lo, v)))
    out["rhythm_band"] = int(round(out["rhythm_band"]))
    if out["timing_full_sec"] >= out["tolerance_sec"]:
        out["timing_full_sec"] = 0.5 * out["tolerance_sec"]
    for grp in _WEIGHT_GROUPS:
        if sum(out[k] for k in grp) <= 0:
            for k in grp:
                out[k] = 1.0
    return out


def _on(seg):
    return float(seg.get("start_sec", 0.0))


def _off(seg):
    return float(seg.get("end_sec", _on(seg)))


def _apex(seg):
    return float(seg.get("apex_sec", 0.5 * (_on(seg) + _off(seg))))


def timing_score(dt, tau, tau_f):
    return max(0.0, 1.0 - max(0.0, abs(dt) - tau_f) / tau)


def fbeta(precision, coverage, beta):
    b2 = beta * beta
    den = b2 * precision + coverage
    return 0.0 if den <= 0 else (1.0 + b2) * precision * coverage / den


def match_segments(ref, stu, delta, tau, tau_f):
    o_r = sorted(range(len(ref)), key=lambda j: (_apex(ref[j]), _on(ref[j]), j))
    o_s = sorted(range(len(stu)), key=lambda k: (_apex(stu[k]), _on(stu[k]), k))
    n, m = len(o_r), len(o_s)
    val = [[(0, 0.0, 0.0)] * (m + 1) for _ in range(n + 1)]
    move = [[None] * (m + 1) for _ in range(n + 1)]
    key = lambda v: (v[0], round(v[1], 9), -round(v[2], 9))
    for a in range(1, n + 1):
        rj = ref[o_r[a - 1]]
        for b in range(1, m + 1):
            sk = stu[o_s[b - 1]]
            cands = []
            dt = _apex(sk) - delta - _apex(rj)
            if rj.get("emotion") == sk.get("emotion") and abs(dt) <= tau + 1e-9:
                p = val[a - 1][b - 1]
                cands.append(((p[0] + 1, p[1] + timing_score(dt, tau, tau_f), p[2] + abs(dt)), "m"))
            cands.append((val[a][b - 1], "s"))
            cands.append((val[a - 1][b], "r"))
            best = cands[0]
            for c in cands[1:]:
                if key(c[0]) > key(best[0]):
                    best = c
            val[a][b], move[a][b] = best
    pairs, a, b = [], n, m
    while a > 0 and b > 0:
        mv = move[a][b]
        if mv == "m":
            j, k = o_r[a - 1], o_s[b - 1]
            pairs.append((j, k, _apex(stu[k]) - delta - _apex(ref[j])))
            a, b = a - 1, b - 1
        elif mv == "s":
            b -= 1
        else:
            a -= 1
    return sorted(pairs)


def estimate_offset(ref, stu, prm):
    if not ref or not stu:
        return 0.0, 0, 1
    tau, tau_f, step = prm["tolerance_sec"], prm["timing_full_sec"], prm["offset_step_sec"]
    K = int(round(prm["offset_max_sec"] / step))
    best, best_key, scores = 0.0, None, []
    for i in range(-K, K + 1):
        d = round(i * step, 6)
        pairs = match_segments(ref, stu, d, tau, tau_f)
        nq = (len(pairs), round(sum(timing_score(dt, tau, tau_f) for _, _, dt in pairs), 9),
              -round(sum(abs(dt) for _, _, dt in pairs), 9))
        scores.append(nq)
        k = nq + (-abs(d), -d)
        if best_key is None or k > best_key:
            best, best_key = d, k
    ties = sum(1 for s in scores if s == best_key[:3])
    return best, best_key[0], ties


def _windows(ref_seg, shift, dur_r, dur_p):
    a, b = _on(ref_seg), _off(ref_seg)
    L = b - a
    if L <= 0:
        return (a, b), (a + shift, b + shift), 0.0
    lo = max(0.0, -(a + shift), -a)
    hi = max(0.0, (b + shift) - dur_p, b - dur_r)
    a2, b2 = a + lo, b - hi
    cov = max(0.0, b2 - a2) / L
    return (a2, b2), (a2 + shift, b2 + shift), cov


class FlowTrack:

    def __init__(self, payload):
        self.fps = float(payload.get("fps") or 25.0)
        bands = payload.get("bands") or {}
        self.mu = {z: np.asarray(bands[z], np.float64) for z in REGIONS_2D if z in bands}
        if len(self.mu) != len(REGIONS_2D):
            raise ValueError("flow payload lacks a region")
        self.n = len(next(iter(self.mu.values())))
        v = payload.get("valid")
        self.valid_known = v is not None and len(v) == self.n
        self.valid = np.asarray(v, bool) if self.valid_known else np.ones(self.n, bool)
        self.t = np.arange(self.n) / self.fps

    @property
    def duration(self):
        return self.n / self.fps

    def frames(self, a, b):
        i0 = max(0, int(math.ceil(a * self.fps - 1e-9)))
        i1 = min(self.n - 1, int(math.floor(b * self.fps + 1e-9)))
        return np.arange(i0, i1 + 1) if i1 >= i0 else np.arange(0)

    def valid_frac(self, a, b):
        idx = self.frames(a, b)
        return float(self.valid[idx].mean()) if idx.size else 0.0

    def amounts(self, a, b):
        idx = self.frames(a, b)
        v = self.valid[idx]
        if idx.size == 0 or not v.any():
            return None, 0
        scale = idx.size / float(v.sum())
        return {z: scale * float(self.mu[z][idx][v].sum()) for z in REGIONS_2D}, int(idx.size)

    def curve(self, a, b, weights):
        idx = self.frames(a, b)
        idx = idx[self.valid[idx]] if idx.size else idx
        tt = np.linspace(a, b, N_SAMPLES)
        if idx.size == 0 or not weights:
            return np.zeros(N_SAMPLES)
        g = sum(w * self.mu[z][idx] for z, w in weights.items())
        return np.interp(tt, self.t[idx], g)


def motion_amount_score(A_r, n_r, A_p, n_p, floor):
    E_r, E_p = n_r * floor, n_p * floor
    act_r = {z: A_r[z] > E_r for z in REGIONS_2D}
    act_p = {z: A_p[z] > E_p for z in REGIONS_2D}
    if not any(act_r.values()):
        return None
    zs = [z for z in REGIONS_2D if act_r[z] or act_p[z]]
    raw = {z: max(A_r[z], A_p[z]) for z in zs}
    tot = sum(raw.values())
    w = {z: raw[z] / tot for z in zs}
    q = 0.0
    for z in zs:
        if A_r[z] > EPS and A_p[z] > EPS:
            rho = A_p[z] / A_r[z]
            q += w[z] * math.sqrt(min(rho, 1.0 / rho))
    return min(1.0, q), w, act_r, act_p


def dtw_distance(a, b, band):
    n = len(a)
    D = np.full((n + 1, n + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(n, i + band) + 1):
            D[i, j] = abs(a[i - 1] - b[j - 1]) + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[n, n]) / n


def rhythm_score(g_r, g_p, student_active, dmax, band):
    if not student_active:
        return 0.0, None
    mr, mp = float(np.max(g_r)), float(np.max(g_p))
    if mr <= EPS or mp <= EPS:
        return 0.0, None
    d = dtw_distance(g_r / mr, g_p / mp, band)
    return max(0.0, 1.0 - d / dmax), d


def _status(entry, status, reason=None):
    entry["status"] = status
    if reason:
        entry["reason"] = reason
    return entry


def _aggregate_counts(entries):
    c = {"scored": 0, "unperformed": 0, "missing": 0, "ref_invalid": 0}
    for e in entries:
        c[e["status"]] += 1
    return c


def _sufficient(counts, prm):
    if counts["scored"] + counts["unperformed"] == 0:
        return False, "no reference segment could be assessed"
    return True, None


def score_2d(ref, stu, pairs, delta, flow_r, flow_p, prm):
    by_ref = {j: (k, dt) for j, k, dt in pairs}
    tau, tau_f, cmin = prm["tolerance_sec"], prm["timing_full_sec"], prm["min_coverage"]
    w_ma, w_rhy = prm["w_motion_amount"], prm["w_rhythm"]
    entries = []
    for j, rs in enumerate(ref):
        e = {"r_idx": j, "ref_emotion": rs.get("emotion"), "ref_apex_sec": round(_apex(rs), 2)}
        entries.append(e)
        a, b = _on(rs), _off(rs)
        if flow_r.valid_frac(a, b) < cmin:
            _status(e, "ref_invalid", "reference face not tracked")
            continue
        A_r_full, n_r_full = flow_r.amounts(a, b)
        if A_r_full is None or not any(A_r_full[z] > n_r_full * prm["flow_floor_px"] for z in REGIONS_2D):
            _status(e, "ref_invalid", "no reference motion above the floor")
            continue
        matched = j in by_ref
        k, dt = by_ref[j] if matched else (None, 0.0)
        wr, wp, cov = _windows(rs, delta + dt, flow_r.duration, flow_p.duration)
        if cov < cmin:
            _status(e, "unperformed", "not_recorded")
            continue
        if flow_p.valid_frac(*wp) < cmin:
            _status(e, "missing", "student face not tracked")
            continue
        if not matched:
            _status(e, "unperformed", "unmatched")
            e["score"] = 0.0
            continue
        sk = stu[k]
        A_p, n_p = flow_p.amounts(_on(sk), _off(sk))
        if A_p is None:
            _status(e, "missing", "student face not tracked")
            continue
        q_ma, w, act_r, act_p = motion_amount_score(A_r_full, n_r_full, A_p, n_p, prm["flow_floor_px"])
        both = {z: w[z] for z in w if act_r[z] and act_p[z]}
        tot_b = sum(both.values())
        w_b = {z: v / tot_b for z, v in both.items()} if tot_b > 0 else {}
        g_r = flow_r.curve(*wr, w_b)
        g_p = flow_p.curve(*wp, w_b)
        q_rhy, d = rhythm_score(g_r, g_p, bool(w_b), prm["rhythm_dmax"], prm["rhythm_band"])
        q_tim = timing_score(dt, tau, tau_f)
        s = q_tim * (w_ma * q_ma + w_rhy * q_rhy) / (w_ma + w_rhy)
        pct, flags = {}, {}
        for z in REGIONS_2D:
            if act_r[z]:
                pct[z] = round(100.0 * A_p[z] / max(A_r_full[z], EPS), 1)
            else:
                pct[z] = None
                flags[z] = "excess" if act_p[z] else "ref_static"
        _status(e, "scored")
        e.update(s_idx=k, student_emotion=sk.get("emotion"), student_apex_sec=round(_apex(sk), 2),
                 time_delta_sec=round(dt, 3), timing=round(q_tim, 4), motion_amount=round(q_ma, 4),
                 rhythm=round(q_rhy, 4), rhythm_distance=None if d is None else round(d, 4),
                 score=round(s, 4), region_pct=pct, region_flags=flags,
                 region_weight={z: round(v, 4) for z, v in w.items()})
    counts = _aggregate_counts(entries)
    ok, why = _sufficient(counts, prm)
    J = [e for e in entries if e["status"] in ("scored", "unperformed")]
    n_s, n_m = len(stu), len(pairs)
    cover = sum(e.get("score", 0.0) for e in J) / len(J) if J else None
    P = n_m / n_s if n_s else 0.0
    scored = [e for e in entries if e["status"] == "scored"]
    mean = lambda k: round(float(np.mean([e[k] for e in scored])), 4) if scored else None
    pct = {}
    for e in scored:
        for z, v in e["region_pct"].items():
            if v is not None:
                pct.setdefault(z, []).append(v)
    summary = {
        "status": "ok" if ok else "insufficient", "reason": why,
        "score": round(fbeta(P, cover, prm["beta"]), 4) if ok else None,
        "coverage": None if cover is None else round(cover, 4), "precision": round(P, 4),
        "n_reference": len(ref), "n_student": n_s, "n_matched": n_m,
        "n_additional": n_s - n_m, "counts": counts,
        "avg_timing": mean("timing"), "avg_motion_amount": mean("motion_amount"), "avg_rhythm": mean("rhythm"),
        "region_pct": {z: round(float(np.median(v)), 1) for z, v in pct.items()},
        "validity_known": bool(flow_p.valid_known),
    }
    used = {k for _, k, _ in pairs}
    extra = [{"s_idx": k, "emotion": s.get("emotion"), "apex_sec": round(_apex(s), 2)}
             for k, s in enumerate(stu) if k not in used]
    return summary, entries, extra


class Seq3D:

    def __init__(self, verts, head_rot, fps, iod, regions, lip_open, lip_width, valid_fn=None):
        self.verts = np.asarray(verts, np.float64)
        self.head_rot = np.asarray(head_rot, np.float64)
        self.fps, self.iod = float(fps), float(iod)
        self.regions = {r: np.asarray(ix, np.int64) for r, ix in regions.items()}
        self.face = np.unique(np.concatenate([ix for ix in self.regions.values() if ix.size]))
        self.lip_open = np.asarray(lip_open, np.float64)
        self.lip_width = np.asarray(lip_width, np.float64)
        self.valid_fn = valid_fn

    @property
    def n(self):
        return self.verts.shape[0]

    @property
    def duration(self):
        return self.n / self.fps

    def idx(self, t):
        return int(min(max(int(round(t * self.fps)), 0), self.n - 1))

    def valid_frac(self, a, b):
        return 1.0 if self.valid_fn is None else self.valid_fn(a, b)


def build_seq3d(flame, regions, codes, valid_fn=None):
    clip = build_clip(flame, regions, codes)
    shape = np.asarray(codes["shape"], np.float32)
    L = flame.landmarks(clip.verts)
    L0 = flame.landmarks(flame.neutral(shape)[None])[0]
    o0 = np.linalg.norm(L0[LMK_LIP_UP] - L0[LMK_LIP_LO])
    w0 = np.linalg.norm(L0[LMK_LIP_L] - L0[LMK_LIP_R])
    lip_open = (np.linalg.norm(L[:, LMK_LIP_UP] - L[:, LMK_LIP_LO], axis=1) - o0) / clip.iod
    lip_width = (np.linalg.norm(L[:, LMK_LIP_L] - L[:, LMK_LIP_R], axis=1) - w0) / clip.iod
    return Seq3D(clip.verts, clip.head_rot, clip.fps, clip.iod, regions, lip_open, lip_width, valid_fn)


def deformation(seq, i0, i1, eta):
    Y = seq.verts[i0:i1 + 1]
    Y0 = Y[0]
    a = np.linalg.norm(Y[:, seq.face] - Y0[seq.face], axis=2).mean(axis=1) / seq.iod
    top = int(np.argmax(a))
    thr = (1.0 - eta) * a[top]
    lo = hi = top
    while lo > 0 and a[lo - 1] >= thr:
        lo -= 1
    while hi < len(a) - 1 and a[hi + 1] >= thr:
        hi += 1
    D = (Y[lo:hi + 1].mean(axis=0) - Y0) / seq.iod
    return D, (i0 + lo, i0 + hi)


def region_magnitudes(seq, D):
    return {r: float(np.linalg.norm(D[ix], axis=1).mean()) if ix.size else 0.0
            for r, ix in seq.regions.items()}


def direction_score(D_r, D_p, m_r, m_p, regions, floor):
    zr = [r for r in regions if m_r[r] > floor]
    tot = sum(m_r[r] for r in zr)
    cos, q = {}, 0.0
    for r in zr:
        a, b = D_r[regions[r]].ravel(), D_p[regions[r]].ravel()
        c = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), EPS))
        cos[r] = round(c, 4)
        q += (m_r[r] / tot) * max(0.0, c)
    return min(1.0, q), cos


def region_mix_score(m_r, m_p, floor):
    tr = {r: (v if v > floor else 0.0) for r, v in m_r.items()}
    tp = {r: (v if v > floor else 0.0) for r, v in m_p.items()}
    sr, sp = sum(tr.values()), sum(tp.values())
    if sr <= EPS or sp <= EPS:
        return 0.0
    return max(0.0, 1.0 - 0.5 * sum(abs(tr[r] / sr - tp[r] / sp) for r in tr))


def _sample(seq, a, b):
    return np.linspace(a, b, N_SAMPLES)


def lip_score(seq_r, wr, seq_p, wp, scale, lam):
    tr, tp = _sample(seq_r, *wr), _sample(seq_p, *wp)
    t_r, t_p = np.arange(seq_r.n) / seq_r.fps, np.arange(seq_p.n) / seq_p.fps
    do = np.abs(np.interp(tr, t_r, seq_r.lip_open) - np.interp(tp, t_p, seq_p.lip_open))
    dl = np.abs(np.interp(tr, t_r, seq_r.lip_width) - np.interp(tp, t_p, seq_p.lip_width))
    return max(0.0, 1.0 - float(np.mean(do + lam * dl)) / scale)


def relative_rotations(seq, a, b):
    R_on = seq.head_rot[seq.idx(a)]
    return np.stack([R_on.T @ seq.head_rot[seq.idx(t)] for t in _sample(seq, a, b)])


def geodesic_deg(Ra, Rb):
    cos = (np.trace(Ra @ np.swapaxes(Rb, -1, -2), axis1=-2, axis2=-1) - 1.0) * 0.5
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def pose_score(seq_r, wr, seq_p, wp, tol_deg):
    ang = geodesic_deg(relative_rotations(seq_r, *wr), relative_rotations(seq_p, *wp))
    mean = float(np.mean(ang))
    return max(0.0, 1.0 - mean / tol_deg), mean


def score_3d(ref, pairs, delta, seq_r, seq_p, prm):
    by_ref = {j: dt for j, _, dt in pairs}
    cmin, floor = prm["min_coverage"], prm["deform_floor_iod"]
    wm, wl, wpz = prm["w_region_mix"], prm["w_lip_aperture"], prm["w_head_pose"]
    entries = []
    for j, rs in enumerate(ref):
        e = {"r_idx": j, "ref_emotion": rs.get("emotion"), "ref_apex_sec": round(_apex(rs), 2)}
        entries.append(e)
        a, b = _on(rs), _off(rs)
        if seq_r.valid_frac(a, b) < cmin or seq_r.idx(b) - seq_r.idx(a) < 1:
            _status(e, "ref_invalid", "reference mesh not valid in the window")
            continue
        D_full, _ = deformation(seq_r, seq_r.idx(a), seq_r.idx(b), prm["plateau_eta"])
        if not any(v > floor for v in region_magnitudes(seq_r, D_full).values()):
            _status(e, "ref_invalid", "no reference deformation above the floor")
            continue
        shift = delta + by_ref.get(j, 0.0)
        wr, wp, cov = _windows(rs, shift, seq_r.duration, seq_p.duration)
        e["student_window_sec"] = [round(wp[0], 2), round(wp[1], 2)]
        e["window_alignment"] = "matched_apex" if j in by_ref else "global_offset"
        if cov < cmin:
            _status(e, "unperformed", "not_recorded")
            e["score"] = 0.0
            continue
        if seq_p.valid_frac(*wp) < cmin:
            _status(e, "missing", "student face not tracked")
            continue
        r0, r1, p0, p1 = seq_r.idx(wr[0]), seq_r.idx(wr[1]), seq_p.idx(wp[0]), seq_p.idx(wp[1])
        if r1 - r0 < 1 or p1 - p0 < 1:
            _status(e, "missing", "window shorter than two frames")
            continue
        D_r, pl_r = deformation(seq_r, r0, r1, prm["plateau_eta"])
        D_p, pl_p = deformation(seq_p, p0, p1, prm["plateau_eta"])
        m_r, m_p = region_magnitudes(seq_r, D_r), region_magnitudes(seq_p, D_p)
        if not any(v > floor for v in m_r.values()):
            _status(e, "ref_invalid", "no reference deformation in the covered window")
            continue
        if not any(v > floor for v in m_p.values()):
            _status(e, "unperformed", "no_deformation")
            e["score"] = 0.0
            continue
        q_dir, cos = direction_score(D_r, D_p, m_r, m_p, seq_r.regions, floor)
        q_mix = region_mix_score(m_r, m_p, floor)
        q_lip = lip_score(seq_r, wr, seq_p, wp, prm["lip_scale_iod"], prm["lip_width_weight"])
        q_pose, pose_deg = pose_score(seq_r, wr, seq_p, wp, prm["pose_tol_deg"])
        root = math.sqrt(q_dir)
        score = root * (wm * q_mix + wl * q_lip + wpz * q_pose) / (wm + wl + wpz)
        face = root * (wm * q_mix + wl * q_lip) / (wm + wl) if wm + wl > 0 else root
        _status(e, "scored")
        e.update(axes={"direction": round(q_dir, 4), "region_mix": round(q_mix, 4),
                       "lip_aperture": round(q_lip, 4), "head_pose": round(q_pose, 4)},
                 head_pose_deg=round(pose_deg, 2), region_direction=cos,
                 score=round(score, 4), score_without_pose=round(face, 4),
                 plateau_sec={"reference": [round(pl_r[0] / seq_r.fps, 2), round(pl_r[1] / seq_r.fps, 2)],
                              "student": [round(pl_p[0] / seq_p.fps, 2), round(pl_p[1] / seq_p.fps, 2)]})
    counts = _aggregate_counts(entries)
    ok, why = _sufficient(counts, prm)
    K = [e for e in entries if e["status"] in ("scored", "unperformed")]
    scored = [e for e in entries if e["status"] == "scored"]
    keys = ("direction", "region_mix", "lip_aperture", "head_pose")
    regs = {}
    for e in scored:
        for r, c in e["region_direction"].items():
            regs.setdefault(r, []).append(max(0.0, c))
    summary = {
        "status": "ok" if ok else "insufficient", "reason": why,
        "score": round(float(np.mean([e["score"] for e in K])), 4) if ok else None,
        "score_without_pose": round(float(np.mean([e.get("score_without_pose", 0.0) for e in K])), 4) if ok else None,
        "n_reference": len(ref), "counts": counts,
        "axes": {k: round(float(np.mean([e["axes"][k] for e in scored])), 4) if scored else None for k in keys},
        "region_direction": {r: round(float(np.mean(v)), 4) for r, v in regs.items()},
    }
    return summary, entries


def _insufficient(reason):
    return {"summary": {"status": "insufficient", "score": None, "reason": reason}, "segments": []}


def score_expression(ref_segs, stu_segs, flame=None, regions=None, ref_codes=None, stu_codes=None,
                     ref_flow=None, stu_flow=None, params=None, ref_seq=None, stu_seq=None):
    ref = list(ref_segs or [])
    stu = list(stu_segs or [])
    prm = resolve_params(params)
    method = {"spec": SPEC_VERSION, "params": prm, "n_samples": N_SAMPLES,
              "segment_2d": "timing × weighted mean(motion amount, rhythm)",
              "segment_3d": "sqrt(direction) × weighted mean(region mix, lip aperture, head pose)"}
    if not ref:
        out = _insufficient("no expression segment in the reference video")
        out.update(extra=[], method=method, geometry3d=_insufficient("no reference segment"))
        return out

    delta, n_best, ties = estimate_offset(ref, stu, prm)
    pairs = match_segments(ref, stu, delta, prm["tolerance_sec"], prm["timing_full_sec"])
    align = {"offset_sec": delta, "offset_matched": n_best, "offset_ties": ties}

    flow_r = flow_p = None
    try:
        flow_r = FlowTrack(ref_flow) if ref_flow else None
        flow_p = FlowTrack(stu_flow) if stu_flow else None
    except Exception as exc:
        flow_r = flow_p = None
        align["flow_error"] = f"{type(exc).__name__}: {exc}"[:200]
    if flow_r is None or flow_p is None:
        out = _insufficient("optical flow unavailable for one of the videos")
        out["summary"].update(align)
        out["extra"] = []
    else:
        summary, entries, extra = score_2d(ref, stu, pairs, delta, flow_r, flow_p, prm)
        summary.update(align)
        out = {"summary": summary, "segments": entries, "extra": extra}
    out["method"] = method

    try:
        if ref_seq is None and flame is not None and ref_codes and stu_codes:
            ref_seq = build_seq3d(flame, regions, ref_codes,
                                  flow_r.valid_frac if flow_r is not None and flow_r.valid_known else None)
            stu_seq = build_seq3d(flame, regions, stu_codes,
                                  flow_p.valid_frac if flow_p is not None and flow_p.valid_known else None)
        if ref_seq is None or stu_seq is None:
            out["geometry3d"] = _insufficient("3D reconstruction unavailable for one of the videos")
        else:
            s3, e3 = score_3d(ref, pairs, delta, ref_seq, stu_seq, prm)
            out["geometry3d"] = {"summary": s3, "segments": e3}
    except Exception as exc:
        out["geometry3d"] = _insufficient(f"3D assessment failed: {type(exc).__name__}: {exc}"[:300])
    return out
