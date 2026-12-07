const SEAM_RATIO = 8
const SEAM_ISOLATION = 3
const SEAM_EASE_FRAMES = 10
const SMOOTH_SIGMA = 1.0

const SAMPLE_STRIDE = 7

function stepSize(a, b) {
  let s = 0
  for (let i = 0; i < a.length; i += SAMPLE_STRIDE) s += Math.abs(a[i] - b[i])
  return s
}

function median(values) {
  const v = Float64Array.from(values).sort()
  return v.length ? v[v.length >> 1] : 0
}

export function stabilizeFrames(frames) {
  const F = frames.length
  if (F < 4) return frames
  const L = frames[0].length

  const out = new Float32Array(F * L)
  for (let f = 0; f < F; f++) out.set(frames[f], f * L)
  const view = (f) => out.subarray(f * L, (f + 1) * L)

  const steps = new Float64Array(F - 1)
  for (let k = 0; k < F - 1; k++) steps[k] = stepSize(frames[k + 1], frames[k])
  const med = median(steps)
  if (med > 0) {
    for (let k = 1; k < F - 2; k++) {
      if (steps[k] <= SEAM_RATIO * med) continue
      if (steps[k] <= SEAM_ISOLATION * Math.max(steps[k - 1], steps[k + 1])) continue
      const a = view(k - 1), b = view(k), c = view(k + 1), d = view(k + 2)
      const D = new Float32Array(L)
      for (let i = 0; i < L; i++) D[i] = (c[i] - b[i]) - 0.5 * ((b[i] - a[i]) + (d[i] - c[i]))
      const n = Math.min(SEAM_EASE_FRAMES, F - k - 1)
      for (let j = 0; j < n; j++) {
        const t = j / n
        const w = (1 - t) * (1 - t) * (1 + 2 * t)
        const x = view(k + 1 + j)
        for (let i = 0; i < L; i++) x[i] -= D[i] * w
      }
    }
  }

  const r = Math.ceil(2 * SMOOTH_SIGMA)
  const w = []
  for (let o = -r; o <= r; o++) w.push(Math.exp(-(o * o) / (2 * SMOOTH_SIGMA * SMOOTH_SIGMA)))
  const wsum = w.reduce((s, x) => s + x, 0)
  for (let o = 0; o < w.length; o++) w[o] /= wsum

  const copyOf = (f) => Float32Array.from(view(Math.max(0, Math.min(F - 1, f))))
  const win = []
  for (let o = -r; o <= r; o++) win.push(copyOf(o))

  for (let f = 0; f < F; f++) {
    const x = view(f)
    x.fill(0)
    for (let o = 0; o < win.length; o++) {
      const s = win[o], wo = w[o]
      for (let i = 0; i < L; i++) x[i] += wo * s[i]
    }
    win.shift()
    win.push(copyOf(f + r + 1))
  }

  const result = new Array(F)
  for (let f = 0; f < F; f++) result[f] = view(f)
  return result
}
