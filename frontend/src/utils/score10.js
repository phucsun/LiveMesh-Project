const clamp10 = (v) => Math.max(0, Math.min(10, v))

export function to10(unit) {
  return Number.isFinite(unit) ? clamp10(unit * 10) : null
}

export function fmtSim(v) {
  return Number.isFinite(v) ? v.toFixed(2) : '—'
}

export function fmt10(v) {
  return v == null ? '—' : v.toFixed(1)
}

export function band10(v) {
  if (v == null) return 'none'
  if (v >= 7) return 'good'
  if (v >= 4) return 'fair'
  return 'poor'
}

export function color10(v) {
  return {
    good: 'var(--green)', fair: 'var(--yellow)', poor: 'var(--red)', none: 'var(--text-muted)',
  }[band10(v)]
}

export function videoScores(result) {
  const expr = result?.expression?.summary
  const perf = result?.performance?.summary
  const iden = result?.identity?.summary

  let expression = null
  let expressionStatus = 'none'
  if (expr) {
    if (expr.status === 'ok') { expression = to10(expr.score); expressionStatus = 'ok' }
    else if (expr.status === 'insufficient') expressionStatus = 'insufficient'
  } else if (perf) {
    expression = to10(perf.overall_score ?? 0)
    expressionStatus = 'legacy'
  }
  return {
    expression,
    expressionStatus,
    quality3d: (() => {
      const g = result?.expression?.geometry3d?.summary
      return g && g.status === 'ok' ? to10(g.score) : null
    })(),
    identity: Number.isFinite(iden?.mean_similarity) ? iden.mean_similarity : null,
  }
}

const STATUS_TEXT = {
  unmatched: 'Not matched (no same-label segment nearby)',
  not_recorded: 'Not in the student recording',
  no_deformation: 'No deformation',
  missing: 'Tracking failure (excluded)',
  ref_invalid: 'Reference not assessable (excluded)',
}

export function statusText(e) {
  if (!e || e.status === 'scored') return ''
  if (e.status === 'unperformed') return STATUS_TEXT[e.reason] || 'Not performed'
  return STATUS_TEXT[e.status] || e.status
}

export function countsText(c) {
  if (!c) return ''
  return `${c.scored} scored · ${c.unperformed} not performed · ${c.missing} tracking failure · ${c.ref_invalid} reference not assessable`
}
