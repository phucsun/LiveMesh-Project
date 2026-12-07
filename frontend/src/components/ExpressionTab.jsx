import { useState, Fragment } from 'react'
import { to10, fmt10, color10, statusText, countsText } from '../utils/score10'


function Score10({ value }) {
  return (
    <span className="score10" style={{ color: color10(value) }}>
      {fmt10(value)}<span className="score10-max">/10</span>
    </span>
  )
}

function Bars({ rows }) {
  return (
    <div className="axis-bars">
      {rows.map(([label, value, hint]) => {
        const v = to10(value)
        return (
          <div key={label} className="axis-row" title={hint}>
            <span className="axis-lbl">{label}</span>
            <span className="axis-bar">
              <span className="axis-fill" style={{ width: `${(v ?? 0) * 10}%`, background: color10(v) }} />
            </span>
            <span className="axis-num" style={{ color: color10(v) }}>{fmt10(v)}</span>
          </div>
        )
      })}
    </div>
  )
}

const BANDS_2D = [['brow', 'Brow'], ['eye', 'Eye'], ['cheek', 'Cheek'], ['mouth', 'Mouth']]

function PctBars({ pct, flags }) {
  if (!pct) return null
  return (
    <div className="axis-bars pct-bars">
      {BANDS_2D.map(([k, label]) => {
        const p = pct[k]
        if (p == null) {
          return flags?.[k] === 'excess' ? (
            <div key={k} className="axis-row" title="The demonstration is still in this region">
              <span className="axis-lbl">{label}</span>
              <span className="axis-num" style={{ color: 'var(--red)' }}>excess motion</span>
            </div>
          ) : null
        }
        const sym = p > 0 ? Math.min(p, 10000 / p) / 100 : 0
        const c = color10(to10(sym))
        return (
          <div key={k} className="axis-row" title="Motion amount as a share of the demonstration's">
            <span className="axis-lbl">{label}</span>
            <span className="axis-bar pct">
              <span className="axis-fill" style={{ width: `${Math.min(p, 200) / 2}%`, background: c }} />
              <span className="pct-mark" />
            </span>
            <span className="axis-num" style={{ color: c }}>{Math.round(p)}%</span>
          </div>
        )
      })}
    </div>
  )
}

export default function ExpressionTab({ expr, onSeekToSegment }) {
  const [open, setOpen] = useState(null)
  if (expr.error) return <div className="eval-body"><div className="eval-error">{expr.error}</div></div>

  const sm = expr.summary || {}
  if (sm.status === 'insufficient') {
    return (
      <div className="eval-body">
        <div className="eval-placeholder-text">Not scored</div>
        <div className="eval-note">{sm.reason}</div>
      </div>
    )
  }
  const segs = expr.segments || []
  const hasScored = (sm.counts?.scored ?? 0) > 0

  return (
    <div className="eval-body">
      <div className="eval-cards">
        <div className="eval-card">
          <div className="eval-card-lbl">Quality-weighted coverage</div>
          <div className="eval-card-val"><Score10 value={to10(sm.coverage)} /></div>
        </div>
        <div className="eval-card">
          <div className="eval-card-lbl">Precision</div>
          <div className="eval-card-val"><Score10 value={to10(sm.precision)} /></div>
        </div>
        <div className="eval-card">
          <div className="eval-card-lbl">Matched</div>
          <div className="eval-card-val">{sm.n_matched}/{sm.n_reference}</div>
        </div>
      </div>
      <div className="eval-note">{countsText(sm.counts)}{sm.n_additional ? ` · ${sm.n_additional} additional` : ''}</div>

      {hasScored && (
        <>
          <div className="eval-sub-title">Averages over scored segments</div>
          <Bars rows={[
            ['Timing', sm.avg_timing, 'Apex at the demonstrated moment (after the global offset)'],
            ['Motion amount', sm.avg_motion_amount, 'Accumulated optical-flow motion per region compared with the demonstration'],
            ['Rhythm', sm.avg_rhythm, 'Time course of the motion (rise, hold, release, speed)'],
          ]} />
          <PctBars pct={sm.region_pct} />
        </>
      )}

      <div className="eval-sub-title" style={{ marginTop: 14 }}>Expressions</div>
      <div className="eval-hint-row">Click a row to jump to that moment</div>
      <div className="eval-table-wrap">
        <table className="eval-table">
          <thead>
            <tr><th>#</th><th>Demonstration</th><th>Student</th><th>Score</th></tr>
          </thead>
          <tbody>
            {segs.map((e, i) => {
              const matched = e.status === 'scored'
              const canOpen = matched
              const isOpen = canOpen && open === i
              return (
                <Fragment key={i}>
                  <tr
                    className={`eval-clickable${matched ? '' : ' row-miss'}${isOpen ? ' row-open' : ''}`}
                    onClick={() => {
                      onSeekToSegment?.(e.ref_apex_sec, matched ? e.student_apex_sec : null)
                      if (canOpen) setOpen(isOpen ? null : i)
                    }}
                    title="Jump to this moment"
                  >
                    <td>{canOpen && <span className="eval-chevron">{isOpen ? '▾' : '▸'}</span>}{i + 1}</td>
                    <td>
                      <span className="emo-tag">{e.ref_emotion}</span>
                      <span className="emo-time">{e.ref_apex_sec?.toFixed(1)}s</span>
                    </td>
                    <td>
                      {matched ? (
                        <>
                          <span className="emo-tag">{e.student_emotion}</span>
                          <span className="emo-time">{e.student_apex_sec?.toFixed(1)}s</span>
                        </>
                      ) : <span className="emo-missed">{statusText(e)}</span>}
                    </td>
                    <td>{e.score != null ? <Score10 value={to10(e.score)} /> : '—'}</td>
                  </tr>
                  {isOpen && (
                    <tr className="eval-detail-row">
                      <td colSpan={4}>
                        <Bars rows={[
                          ['Timing', e.timing],
                          ['Motion amount', e.motion_amount],
                          ['Rhythm', e.rhythm],
                        ]} />
                        {e.region_pct && <PctBars pct={e.region_pct} flags={e.region_flags} />}
                      </td>
                    </tr>
                  )}
                </Fragment>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}

const AXES_3D = [
  ['direction', 'Deformation direction', 'Each region deforms in the same direction as the demonstration (cosine of vertex displacements)'],
  ['region_mix', 'Region mix', 'Share of the deformation in each face region'],
  ['lip_aperture', 'Lip aperture', 'Lip opening and mouth width over the segment'],
  ['head_pose', 'Head pose', 'Head rotation relative to the segment onset'],
]
const REGIONS_3D = [['brow', 'Brow'], ['eye', 'Eye'], ['nose', 'Nose'], ['cheek', 'Cheek'], ['mouth', 'Mouth']]

export function ThreeDTab({ expr }) {
  const gs = expr?.geometry3d?.summary
  if (!gs || gs.status !== 'ok') {
    return (
      <div className="eval-body">
        <div className="eval-placeholder-text">Not scored</div>
        {gs?.reason && <div className="eval-note">{gs.reason}</div>}
      </div>
    )
  }
  const rd = gs.region_direction || {}
  return (
    <div className="eval-body">
      <div className="eval-cards">
        <div className="eval-card">
          <div className="eval-card-lbl">3D score</div>
          <div className="eval-card-val"><Score10 value={to10(gs.score)} /></div>
        </div>
      </div>
      <div className="eval-note">{countsText(gs.counts)}</div>
      <div className="eval-sub-title">Averages over scored segments</div>
      <Bars rows={AXES_3D.map(([k, label, hint]) => [label, gs.axes?.[k], hint])} />
      <div style={{ marginTop: 12 }}>
        <div className="eval-sub-title">Deformation direction per region</div>
        <Bars rows={REGIONS_3D.map(([k, label]) => [label, rd[k] ?? null,
          rd[k] == null ? 'Not deformed in the demonstration' : 'Direction agreement in this region'])} />
      </div>
    </div>
  )
}
