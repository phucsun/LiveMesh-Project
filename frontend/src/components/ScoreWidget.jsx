import { videoScores, fmt10, fmtSim, color10 } from '../utils/score10'

export default function ScoreWidget({ result, pending, open, onOpen }) {
  if (!result && !pending) return null

  if (!result) {
    return (
      <div className="score-widget pending" title="Evaluation is still running">
        <span className="score-widget-spin">◌</span>
        <span className="score-widget-pending-text">Scoring…</span>
      </div>
    )
  }

  const failed = result.error && !result.performance && !result.identity
  const { expression, quality3d, identity } = videoScores(result)
  const items = [
    ['2D Assessment', expression],
    ...(quality3d != null ? [['3D Assessment', quality3d]] : []),
  ]

  return (
    <>
      {!open && (
        <button className="score-widget" onClick={onOpen} title="Show details">
          {failed ? (
            <span className="score-widget-error">Evaluation failed</span>
          ) : (
            <>
              <span className="score-widget-item" title="Reenactment quality check: mean ArcFace similarity between the portrait and the reenacted video">
                <span className="score-widget-lbl">Identity sim.</span>
                <span className="score-widget-val">{fmtSim(identity)}</span>
              </span>
              {items.map(([label, v]) => (
                <span key={label} className="score-widget-item">
                  <span className="score-widget-lbl">{label}</span>
                  <span className="score-widget-val" style={{ color: color10(v) }}>
                    {fmt10(v)}<span className="score-widget-max">/10</span>
                  </span>
                </span>
              ))}
            </>
          )}
          <span className="score-widget-expand">⤢</span>
        </button>
      )}
    </>
  )
}
