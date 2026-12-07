import { useState, Fragment } from 'react'
import * as XLSX from 'xlsx'
import { to10, fmt10, fmtSim, color10, band10, videoScores, statusText, countsText } from '../utils/score10'
import ExpressionTab, { ThreeDTab } from './ExpressionTab'

function Score10({ value, big = false }) {
  return (
    <span className={big ? 'score10 big' : 'score10'} style={{ color: color10(value) }}>
      {fmt10(value)}<span className="score10-max">/10</span>
    </span>
  )
}

function DiffColor(pct) {
  if (pct >= 70) return 'var(--green)'
  if (pct >= 40) return 'var(--yellow)'
  return 'var(--red)'
}

const REGION_LABELS = { mouth: 'Mouth', cheek: 'Cheek', brow: 'Brow', eye: 'Eye' }

function pctOfTeacher(teacher, student) {
  const denom = Math.max(teacher, 5)
  return Math.max(0, Math.min(100, (student / denom) * 100))
}

function RegionCompare({ rc }) {
  if (!rc) {
    return <div className="rc-empty">Per-region intensity comparison not available for this run.</div>
  }
  return (
    <div className="rc-wrap">
      <div className="rc-head2">
        <span className="rc-region" />
        <span className="rc-dev-title">Reached vs Teacher (Teacher = 100%)</span>
      </div>
      {['mouth', 'cheek', 'brow', 'eye'].map(r => {
        const t   = rc[r]?.teacher ?? 0
        const s   = rc[r]?.student ?? 0
        const pct = pctOfTeacher(t, s)
        const c   = DiffColor(pct)
        return (
          <div key={r} className="rc-row2">
            <span className="rc-region">{REGION_LABELS[r]}</span>
            <span className="rc-dev-bar">
              <span className="rc-dev-fill" style={{ background: c, width: `${pct}%`, left: 0 }} />
            </span>
            <span className="rc-dev-num" style={{ color: c }}>{Math.round(pct)}%</span>
          </div>
        )
      })}
      <div className="rc-foot">100% = matched the teacher · lower = under-expressed</div>
    </div>
  )
}

const REPORT_COLORS = { good: '#15803d', fair: '#a16207', poor: '#c81e1e', none: '#596073' }
const reportColor10 = (v) => REPORT_COLORS[band10(v)]

export default function EvaluationPanel({ result, jobId, onSeekToSegment, onClose, onOpenSettings }) {
  const [tab, setTab] = useState('identity')
  const [expanded, setExpanded] = useState(null)
  const [menuOpen, setMenuOpen] = useState(false)
  if (!result) return null

  const closeBtn = onClose && (
    <button className="eval-close-btn" onClick={onClose} title="Collapse">✕</button>
  )

  if (result.error && !result.performance && !result.identity) {
    return (
      <div className="eval-panel">
        <div className="eval-header">
          <span className="eval-title">Evaluation</span>
          {closeBtn}
        </div>
        <div className="eval-body">
          <div className="eval-error">
            Backend error: {result.error}<br />
            <span style={{ fontSize: 11, marginTop: 4, display: 'block' }}>
              Please run the pipeline again.
            </span>
          </div>
        </div>
      </div>
    )
  }

  const perf    = result.performance  || {}
  const iden    = result.identity     || {}
  const summary = perf.summary        || {}
  const idSum   = iden.summary        || {}
  const scores  = videoScores(result)
  const expr    = result.expression
  const exprSum = expr?.summary || {}
  const hasExpr = Boolean(expr && !expr.error && exprSum.status === 'ok')

  const fname = (ext) => `evaluation_${jobId || 'result'}.${ext}`

  const triggerDownload = (blob, name) => {
    const url = URL.createObjectURL(blob)
    const a   = document.createElement('a')
    a.href = url
    a.download = name
    a.click()
    URL.revokeObjectURL(url)
  }

  const out10 = (v) => `${fmt10(v)}/10`

  const expressionRows = () => (expr?.segments || []).map((e, i) => {
    const scored = e.status === 'scored'
    return {
      '#': i + 1,
      'Reference Emotion': e.ref_emotion ?? '',
      'Reference Apex (s)': e.ref_apex_sec ?? '',
      'Student Emotion': scored ? (e.student_emotion ?? '') : '',
      'Student Apex (s)': scored ? (e.student_apex_sec ?? '') : '',
      'Δt aligned (s)': scored ? (e.time_delta_sec ?? '') : '',
      'Timing (/10)': scored ? fmt10(to10(e.timing)) : '',
      'Motion Amount (/10)': scored ? fmt10(to10(e.motion_amount)) : '',
      'Rhythm (/10)': scored ? fmt10(to10(e.rhythm)) : '',
      'Score (/10)': e.score != null ? fmt10(to10(e.score)) : '',
      'Status': statusText(e),
    }
  })

  const segmentRows = () => {
    const rows = []
    ;(perf.matched || []).forEach((m, i) => {
      const rc = m.region_compare || {}
      const reg = (r) => rc[r] ? `${Math.round(rc[r].teacher)}% / ${Math.round(rc[r].student)}%` : '—'
      rows.push({
        '#': i + 1,
        'Teacher Emotion': m.teacher_seg?.emotion ?? '',
        'Teacher Time (s)': m.teacher_seg?.apex_sec ?? m.teacher_seg?.start_sec ?? '',
        'Student Emotion': m.student_seg?.emotion ?? '',
        'Student Time (s)': m.student_seg?.apex_sec ?? m.student_seg?.start_sec ?? '',
        'Emotion Match': m.emotion_match ? 'YES' : 'NO',
        'Δt (s)': m.time_delta_sec ?? '',
        'Score (/10)': fmt10(to10(m.combined_score ?? 0)),
        'Mouth (T/S)': reg('mouth'),
        'Cheek (T/S)': reg('cheek'),
        'Brow (T/S)': reg('brow'),
        'Eye (T/S)': reg('eye'),
        'Feedback': m.feedback ?? '',
      })
    })
    ;(perf.unmatched_teacher || []).forEach((s) => {
      rows.push({
        '#': '—',
        'Teacher Emotion': s.emotion ?? '',
        'Teacher Time (s)': s.apex_sec ?? s.start_sec ?? '',
        'Student Emotion': '(missed)',
        'Student Time (s)': '',
        'Emotion Match': 'NO',
        'Δt (s)': '', 'Score (/10)': fmt10(0),
        'Mouth (T/S)': '—', 'Cheek (T/S)': '—', 'Brow (T/S)': '—', 'Eye (T/S)': '—',
        'Feedback': 'Student missed this expression (no match within 3s)',
      })
    })
    return rows
  }

  const exportJson = () => {
    triggerDownload(new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' }), fname('json'))
  }

  const exportExcel = () => {
    const wb = XLSX.utils.book_new()

    const sumRows = hasExpr ? [
      ['Metric', 'Value'],
      ['Identity similarity (mean)', fmtSim(scores.identity)],
      ['2D Assessment',       out10(scores.expression)],
      ['3D Assessment',       out10(scores.quality3d)],
      ['Quality-weighted coverage', out10(to10(exprSum.coverage))],
      ['Precision',           out10(to10(exprSum.precision))],
      ['Matched',             `${exprSum.n_matched}/${exprSum.n_reference}`],
      ['Additional student segments', exprSum.n_additional],
      ['2D segment statuses', countsText(exprSum.counts)],
      ['3D segment statuses', countsText(result.expression?.geometry3d?.summary?.counts)],
      ['Time Offset (s)',     exprSum.offset_sec],
    ] : [
      ['Metric', 'Value'],
      ['Expression Score (legacy)', out10(scores.expression)],
      ['Emotion Match',       out10(to10(summary.emotion_match_rate ?? 0))],
      ['Timing',              out10(to10(summary.avg_timing_score ?? 0))],
      ['Coverage',            `${summary.n_matched ?? 0}/${summary.n_teacher_segments ?? 0}`],
      ['Teacher Segments',    summary.n_teacher_segments ?? 0],
      ['Student Segments',    summary.n_student_segments ?? 0],
      ['Matched',             summary.n_matched ?? 0],
    ]
    if (idSum.mean_similarity != null) {
      sumRows.push([], ['Identity', ''])
      sumRows.push(['Mean Similarity', idSum.mean_similarity])
      sumRows.push(['Max Similarity',  idSum.max_similarity])
      sumRows.push(['Min Similarity',  idSum.min_similarity])
      sumRows.push(['Frames Evaluated', idSum.n_frames_evaluated ?? ''])
    }
    XLSX.utils.book_append_sheet(wb, XLSX.utils.aoa_to_sheet(sumRows), 'Summary')

    const segs = hasExpr ? expressionRows() : segmentRows()
    if (segs.length) {
      XLSX.utils.book_append_sheet(wb, XLSX.utils.json_to_sheet(segs), 'Per-Segment')
    }

    if ((iden.pairwise || []).length) {
      const idRows = iden.pairwise.map(p => ({
        Frame: p.output_path,
        Similarity: p.similarity ?? 'N/A',
      }))
      XLSX.utils.book_append_sheet(wb, XLSX.utils.json_to_sheet(idRows), 'Identity')
    }

    XLSX.writeFile(wb, fname('xlsx'))
  }

  const exportReport = () => {
    const reachColor = (p) => (p >= 70 ? REPORT_COLORS.good : p >= 40 ? REPORT_COLORS.fair : REPORT_COLORS.poor)
    const reachPct   = (t, s) => Math.max(0, Math.min(100, (s / Math.max(t, 5)) * 100))
    const card10 = (label, v) =>
      `<div class="card"><div class="l">${label}</div><div class="v" style="color:${reportColor10(v)}">${fmt10(v)}<span class="max">/10</span></div></div>`

    const segHtml = (perf.matched || []).map((m, i) => {
      const rc = m.region_compare
      const seg10 = to10(m.combined_score ?? 0)
      const regionTable = rc ? `
        <table class="rt">
          <tr><th></th><th>Reached vs Teacher (Teacher = 100%)</th></tr>
          ${['mouth', 'cheek', 'brow', 'eye'].map(r => {
            const p = reachPct(rc[r]?.teacher ?? 0, rc[r]?.student ?? 0)
            return `<tr><td>${r}</td>
              <td style="color:${reachColor(p)};font-weight:700">${Math.round(p)}%</td></tr>`
          }).join('')}
        </table>
        <div class="muted" style="font-size:11px">100% = matched the teacher · lower = under-expressed</div>` : '<div class="muted">No region data</div>'
      return `
        <tr class="${m.emotion_match ? '' : 'miss'}">
          <td>${i + 1}</td>
          <td>${m.teacher_seg?.emotion ?? ''} <span class="muted">${(m.teacher_seg?.apex_sec ?? 0).toFixed(1)}s</span></td>
          <td>${m.student_seg?.emotion ?? ''} <span class="muted">${(m.student_seg?.apex_sec ?? 0).toFixed(1)}s</span></td>
          <td>${m.time_delta_sec ?? ''}s</td>
          <td style="color:${reportColor10(seg10)};font-weight:700">${fmt10(seg10)}/10</td>
        </tr>
        <tr class="detail"><td colspan="5">
          ${m.emotion_match ? '' : `<div class="warn">⚠ Teacher showed <b>${m.teacher_seg?.emotion}</b> but student showed <b>${m.student_seg?.emotion}</b></div>`}
          <div class="fb">${m.feedback ?? ''}</div>
          ${regionTable}
        </td></tr>`
    }).join('')

    const cell10 = (v) => v == null ? '—' : `<span style="color:${reportColor10(v)};font-weight:700">${fmt10(v)}/10</span>`
    const exprHtml = (expr?.segments || []).map((e, i) => {
      const scored = e.status === 'scored'
      return `
        <tr class="${scored ? '' : 'miss'}">
          <td>${i + 1}</td>
          <td>${e.ref_emotion ?? ''} <span class="muted">${(e.ref_apex_sec ?? 0).toFixed(1)}s</span></td>
          <td>${scored ? `${e.student_emotion ?? ''} <span class="muted">${(e.student_apex_sec ?? 0).toFixed(1)}s</span>` : `<span class="muted">${statusText(e)}</span>`}</td>
          <td>${scored ? cell10(to10(e.motion_amount)) : '—'}</td>
          <td>${e.score != null ? cell10(to10(e.score)) : '—'}</td>
        </tr>`
    }).join('')

    const html = `<!doctype html><html><head><meta charset="utf-8">
      <title>LiveMesh Evaluation</title>
      <style>
        body{font-family:Inter,system-ui,sans-serif;background:#f4f6fb;color:#11131a;margin:0;padding:32px;}
        .wrap{max-width:860px;margin:0 auto;background:#fff;border-radius:14px;padding:28px 32px;box-shadow:0 2px 16px rgba(15,23,42,0.08);}
        h1{font-size:22px;margin:0 0 4px;color:#2563eb;}
        .sub{color:#596073;font-size:12px;margin-bottom:20px;}
        .cards{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:24px;}
        .card{background:#f4f6fb;border-radius:10px;padding:12px 14px;}
        .card .l{font-size:10px;text-transform:uppercase;letter-spacing:.6px;color:#596073;}
        .card .v{font-size:24px;font-weight:800;margin-top:4px;}
        .card .max{font-size:13px;font-weight:600;color:#596073;margin-left:2px;}
        h2{font-size:13px;text-transform:uppercase;letter-spacing:.6px;color:#596073;margin:24px 0 10px;}
        table{width:100%;border-collapse:collapse;font-size:13px;}
        th{text-align:left;color:#596073;font-size:10px;text-transform:uppercase;border-bottom:2px solid #e3e8f0;padding:6px 8px;}
        td{padding:7px 8px;border-bottom:1px solid #eef1f6;}
        tr.miss td{background:#fef2f2;}
        tr.detail td{background:#f8faff;}
        .muted{color:#8a91a3;font-size:11px;}
        .warn{color:#b91c1c;background:#fef2f2;border:1px solid #fecaca;border-radius:6px;padding:6px 10px;font-size:12px;margin-bottom:6px;}
        .fb{font-size:12px;color:#596073;margin-bottom:8px;}
        .rt{width:auto;margin-top:4px;}
        .rt th,.rt td{padding:3px 12px 3px 0;border:none;text-transform:capitalize;}
        .verdict{display:inline-block;padding:3px 10px;border-radius:6px;font-weight:700;font-size:12px;background:#eaf1fe;color:#1d4ed8;}
        @media print{body{background:#fff;padding:0;}.wrap{box-shadow:none;}}
      </style></head><body>
      <div class="wrap">
        <h1>LiveMesh Evaluation</h1>
        <div class="sub">Job ${jobId || '—'} · Generated ${new Date().toLocaleString()}</div>
        <div class="cards" style="grid-template-columns:repeat(${scores.quality3d != null ? 3 : 2},1fr)">
          <div class="card"><div class="l">Identity sim.</div><div class="v">${fmtSim(scores.identity)}</div></div>
          ${card10('2D Assessment', scores.expression)}
          ${scores.quality3d != null ? card10('3D Assessment', scores.quality3d) : ''}
        </div>
        <h2>2D Assessment</h2>
        ${hasExpr ? `
        <div class="cards">
          ${card10('Quality-weighted coverage', to10(exprSum.coverage))}
          <div class="card"><div class="l">Matched</div><div class="v" style="color:#2563eb">${exprSum.n_matched}/${exprSum.n_reference}</div></div>
        </div>
        <table>
          <tr><th>#</th><th>Reference</th><th>Student</th><th>Motion amount</th><th>Score</th></tr>
          ${exprHtml || '<tr><td colspan="5" class="muted">No segments</td></tr>'}
        </table>
        <div class="muted" style="margin-top:8px">2D score = F2 of precision and quality-weighted coverage; segment score = timing × mean(motion amount, rhythm), counted only when the student shows the same emotion within ${expr.method?.params?.tolerance_sec ?? 3} s. Scores are similarity to the demonstration under these criteria, not validated quality measures.${exprSum.offset_sec ? ` Student video shifted by ${exprSum.offset_sec} s before comparing.` : ''}</div>` : `
        <div class="cards">
          ${card10('Emotion Match', to10(summary.emotion_match_rate ?? 0))}
          ${card10('Timing', to10(summary.avg_timing_score ?? 0))}
          <div class="card"><div class="l">Coverage</div><div class="v" style="color:#2563eb">${summary.n_matched ?? 0}/${summary.n_teacher_segments ?? 0}</div></div>
        </div>
        <table>
          <tr><th>#</th><th>Teacher</th><th>Student</th><th>Δt</th><th>Score</th></tr>
          ${segHtml || '<tr><td colspan="5" class="muted">No segments</td></tr>'}
        </table>`}
        ${idSum.mean_similarity != null ? `
          <h2>Identity (reenactment quality)</h2>
          <div class="cards">
            <div class="card"><div class="l">Mean Sim.</div><div class="v">${idSum.mean_similarity?.toFixed(3)}</div></div>
            <div class="card"><div class="l">Max</div><div class="v">${idSum.max_similarity?.toFixed(3)}</div></div>
            <div class="card"><div class="l">Min</div><div class="v">${idSum.min_similarity?.toFixed(3)}</div></div>
          </div>
          <div class="muted">Mean ArcFace similarity between the portrait and the reenacted video: a quality check of the reenactment, not a score.</div>` : ''}
      </div></body></html>`

    triggerDownload(new Blob([html], { type: 'text/html' }), fname('html'))
  }

  const doExport = (fmt) => {
    setMenuOpen(false)
    if (fmt === 'json')   exportJson()
    if (fmt === 'excel')  exportExcel()
    if (fmt === 'report') exportReport()
  }

  return (
    <div className="eval-panel">
      <div className="eval-header">
        <span className="eval-title">Evaluation</span>
        <div className="eval-header-actions">
          {onOpenSettings && (
            <button className="eval-dl-btn" onClick={onOpenSettings}
                    title="Change the assessment settings and re-score this job">⚙ Settings</button>
          )}
          <div className="eval-export">
            <button className="eval-dl-btn" onClick={() => setMenuOpen(o => !o)}>
              ⬇ Export ▾
            </button>
            {menuOpen && (
              <div className="eval-export-menu">
                <button onClick={() => doExport('json')}>📄 JSON</button>
                <button onClick={() => doExport('excel')}>📊 Excel (.xlsx)</button>
                <button onClick={() => doExport('report')}>📑 Report (.html)</button>
              </div>
            )}
          </div>
          {closeBtn}
        </div>
      </div>

      <div className={`eval-headline${scores.quality3d != null ? ' three' : ''}`}>
        <div className="eval-headline-item">
          <div className="eval-card-lbl" title="Reenactment quality check, not a score">Identity sim.</div>
          <span className="score10 big">{fmtSim(scores.identity)}</span>
        </div>
        <div className="eval-headline-item">
          <div className="eval-card-lbl">2D Assessment</div>
          <Score10 value={scores.expression} big />
        </div>
        {scores.quality3d != null && (
          <div className="eval-headline-item" title="Mean 3D likeness of the matched expressions">
            <div className="eval-card-lbl">3D Assessment</div>
            <Score10 value={scores.quality3d} big />
          </div>
        )}
      </div>

      <div className="eval-tabs">
        {[['identity', 'Identity'], ['performance', '2D Assessment'], ['assessment3d', '3D Assessment']].map(([t, label]) => (
          <button
            key={t}
            className={`eval-tab${tab === t ? ' active' : ''}`}
            onClick={() => setTab(t)}
          >
            {label}
          </button>
        ))}
      </div>

      {tab === 'performance' && expr && (
        <ExpressionTab expr={expr} onSeekToSegment={onSeekToSegment} />
      )}

      {tab === 'performance' && !expr && (
        <div className="eval-body">
          {result.error && <div className="eval-error">{result.error}</div>}

          <div className="eval-cards">
            {[
              ['Emotion Match', to10(summary.emotion_match_rate ?? 0)],
              ['Timing',        to10(summary.avg_timing_score ?? 0)],
            ].map(([label, v]) => (
              <div key={label} className="eval-card">
                <div className="eval-card-lbl">{label}</div>
                <div className="eval-card-val"><Score10 value={v} /></div>
              </div>
            ))}
            <div className="eval-card">
              <div className="eval-card-lbl">Coverage</div>
              <div className="eval-card-val">{summary.n_matched ?? 0}/{summary.n_teacher_segments ?? 0}</div>
            </div>
          </div>

          <div className="eval-sub-title" style={{ marginTop: 16 }}>Per-Segment Matching</div>
          <div className="eval-hint-row">Click a row to jump videos to that moment</div>
          <div className="eval-table-wrap">
            <table className="eval-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Teacher</th>
                  <th>Student</th>
                  <th>Δt</th>
                  <th>Score</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {(perf.matched || []).map((m, i) => {
                  const tApex = m.teacher_seg?.apex_sec ?? m.teacher_seg?.start_sec
                  const sApex = m.student_seg?.apex_sec ?? m.student_seg?.start_sec
                  const isOpen = expanded === i
                  return (
                    <Fragment key={i}>
                      <tr
                        className={`eval-clickable${m.emotion_match ? '' : ' row-miss'}${isOpen ? ' row-open' : ''}`}
                        onClick={() => {
                          onSeekToSegment?.(tApex, sApex)
                          setExpanded(isOpen ? null : i)
                        }}
                      >
                        <td>
                          <span className="eval-chevron">{isOpen ? '▾' : '▸'}</span>{i + 1}
                        </td>
                        <td>
                          <span className="emo-tag">{m.teacher_seg?.emotion}</span>
                          <span className="emo-time">{tApex?.toFixed(1)}s</span>
                        </td>
                        <td>
                          <span className={`emo-tag${m.emotion_match ? '' : ' miss'}`}>{m.student_seg?.emotion}</span>
                          <span className="emo-time">{sApex?.toFixed(1)}s</span>
                        </td>
                        <td style={{ whiteSpace: 'nowrap' }}>{m.time_delta_sec}s</td>
                        <td><Score10 value={to10(m.combined_score ?? 0)} /></td>
                        <td><span className="eval-jump" title="Jump to moment">⤓</span></td>
                      </tr>
                      {isOpen && (
                        <tr className="eval-detail-row">
                          <td colSpan={6}>
                            {!m.emotion_match && (
                              <div className="eval-mismatch-note">
                                ⚠ Teacher showed <b>{m.teacher_seg?.emotion}</b> but student showed <b>{m.student_seg?.emotion}</b> here.
                              </div>
                            )}
                            <div className="eval-feedback-full">{m.feedback}</div>
                            <RegionCompare rc={m.region_compare} />
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  )
                })}
                {(perf.unmatched_teacher || []).map((s, i) => {
                  const tApex = s.apex_sec ?? s.start_sec
                  return (
                    <tr
                      key={`ut-${i}`}
                      className="eval-unmatched eval-clickable"
                      onClick={() => onSeekToSegment?.(tApex, null)}
                    >
                      <td style={{ color: 'var(--text-muted)' }}>—</td>
                      <td>
                        <span className="emo-tag">{s.emotion}</span>
                        <span className="emo-time">{tApex?.toFixed(1)}s</span>
                      </td>
                      <td colSpan={2} style={{ color: 'var(--red)', fontSize: 11 }}>
                        Missed (no match within 3s)
                      </td>
                      <td colSpan={2}><Score10 value={0} /></td>
                    </tr>
                  )
                })}
                {(perf.matched || []).length === 0 && (perf.unmatched_teacher || []).length === 0 && (
                  <tr><td colSpan={6} style={{ color: 'var(--text-muted)', textAlign: 'center' }}>No segments</td></tr>
                )}
              </tbody>
            </table>
          </div>
          <div className="eval-note">
            Legacy result (analysed before the current scoring): half the average score of the matched segments, half the share of teacher segments the student matched.
          </div>
        </div>
      )}

      {tab === 'identity' && (
        <div className="eval-body">
          {iden.error && <div className="eval-error">{iden.error}</div>}

          <div className="eval-cards">
            {[
              ['Mean Sim.', idSum.mean_similarity?.toFixed(4) ?? '—'],
              ['Max Sim.',  idSum.max_similarity?.toFixed(4)  ?? '—'],
              ['Min Sim.',  idSum.min_similarity?.toFixed(4)  ?? '—'],
            ].map(([label, val]) => (
              <div key={label} className="eval-card">
                <div className="eval-card-lbl">{label}</div>
                <div className="eval-card-val" style={{ fontSize: 17 }}>{val}</div>
              </div>
            ))}
          </div>

          <div style={{ margin: '12px 0 8px', fontSize: 12, color: 'var(--text-muted)' }}>
            Mean ArcFace similarity between the portrait and frames of the reenacted video.
            It checks the quality of the reenactment; it is not a score of the student.
          </div>

          <div className="eval-sub-title" style={{ marginTop: 16 }}>Per-Frame Results</div>
          <div className="eval-table-wrap">
            <table className="eval-table">
              <thead>
                <tr>
                  <th>Frame</th>
                  <th>ArcFace Sim.</th>
                </tr>
              </thead>
              <tbody>
                {(iden.pairwise || []).map((p, i) => (
                  <tr key={i}>
                    <td style={{ fontFamily: 'monospace', fontSize: 11 }}>{p.output_path}</td>
                    <td>{p.similarity?.toFixed(4) ?? 'N/A'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>


        </div>
      )}

      {tab === 'assessment3d' && <ThreeDTab expr={expr} />}
    </div>
  )
}
