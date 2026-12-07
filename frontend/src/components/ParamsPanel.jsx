export const DEFAULT_ANALYSIS_PARAMS = {
  segmentation: {
    min_conf: 0.4,
    lookahead_sec: 0.5,
    apex_w_conf: 0.6,
    split_runs: 1,
    split_min_sec: 1.0,
    split_prominence: 0.1,
  },
  scoring: {
    tolerance_sec: 3.0,
    timing_full_sec: 0.5,
    offset_max_sec: 5.0,
    offset_step_sec: 0.1,
    beta: 2.0,
    flow_floor_px: 0.1,
    deform_floor_iod: 0.01,
    rhythm_dmax: 0.25,
    rhythm_band: 4,
    plateau_eta: 0.05,
    lip_scale_iod: 0.25,
    lip_width_weight: 0.5,
    pose_tol_deg: 45,
    min_coverage: 0.5,
    w_motion_amount: 1, w_rhythm: 1,
    w_region_mix: 1, w_lip_aperture: 1, w_head_pose: 1,
  },
}

const FIELDS = {
  segmentation: [
    ['min_conf', 'Confidence threshold τ_conf', 0.05, 'Smoothed probability a frame needs to join an expression segment. Higher → fewer, surer segments.'],
    ['lookahead_sec', 'Boundary look-ahead L_look (s)', 0.05, 'How far onset/offset may be extended by facial motion beyond the frames the classifier labels.'],
    ['apex_w_conf', 'Apex weight on confidence', 0.05, 'Apex score = confidence^w · stillness^(1−w). 0.5 treats both equally; 1 uses confidence only.'],
    ['split_runs', 'Split long runs by motion (1 on, 0 off)', 1, 'Cuts a long run of one emotion at the rests between expressions: moments when the face is still and the expression is weakest.'],
    ['split_min_sec', 'Shortest split piece (s)', 0.1, 'Pieces are at least this long; also the smoothing window of the motion.'],
    ['split_prominence', 'Rest depth (× motion range)', 0.01, 'How deep a dip in facial motion must be to count as a rest between expressions.'],
  ],
  scoring: [
    ['tolerance_sec', 'Matching tolerance τ (s)', 0.5, 'Largest residual apex offset, after the global offset, for two same-label segments to be matched.'],
    ['timing_full_sec', 'Full timing credit within τ_f (s)', 0.1, 'Apex offsets up to τ_f get full timing credit; credit then falls linearly to 0 at τ + τ_f.'],
    ['offset_max_sec', 'Global offset search range (s)', 0.5, 'The student recording may start up to this much earlier or later than the demonstration.'],
    ['offset_step_sec', 'Global offset grid step (s)', 0.05, ''],
    ['beta', 'Coverage weight β (F-β)', 0.5, 'β > 1: omitting a demonstrated expression costs more than adding one.'],
    ['flow_floor_px', 'Motion floor ε_f (px / frame, 256-px crop)', 0.01, 'A region is active when its mean optical flow exceeds this. Design default, not a calibrated noise level.'],
    ['deform_floor_iod', 'Deformation floor ε_3D (× inter-ocular distance)', 0.001, 'A region is deformed when its mean vertex displacement exceeds this. Design default, not a calibrated noise level.'],
    ['rhythm_dmax', 'Rhythm tolerance d_max', 0.01, 'Mean per-sample deviation of the peak-normalised curves that gives a rhythm score of 0.'],
    ['rhythm_band', 'Rhythm warping band b (samples of 32)', 1, 'Largest local time shift allowed by dynamic time warping.'],
    ['plateau_eta', '3D apex plateau η', 0.01, 'Frames within (1 − η) of the peak deformation, contiguous around it, form the apex plateau.'],
    ['lip_scale_iod', 'Lip mismatch scale σ_m (× inter-ocular distance)', 0.05, 'Mean lip-aperture mismatch that gives a lip score of 0.'],
    ['lip_width_weight', 'Mouth-width weight λ', 0.1, 'Weight of the mouth-width mismatch relative to the lip aperture.'],
    ['pose_tol_deg', 'Head-pose tolerance ϑ_max (°)', 5, 'Mean relative head-rotation mismatch that gives a head-pose score of 0.'],
    ['min_coverage', 'Minimum valid fraction c_min', 0.05, 'Share of a window that must be recorded and tracked for the segment to be assessed.'],
    ['w_motion_amount', '2D weight: motion amount', 0.5, 'Segment score = timing × weighted mean of motion amount and rhythm.'],
    ['w_rhythm', '2D weight: rhythm', 0.5, ''],
    ['w_region_mix', '3D weight: region mix', 0.5, ''],
    ['w_lip_aperture', '3D weight: lip aperture', 0.5, 'Raise to emphasise the mouth in sung passages.'],
    ['w_head_pose', '3D weight: head pose', 0.5, ''],
  ],
}

const TITLES = {
  segmentation: 'Expression segments (applies to new runs)',
  scoring: '2D / 3D assessment',
}

export function loadStoredParams() {
  try {
    const raw = localStorage.getItem('livemesh.analysisParams')
    if (!raw) return DEFAULT_ANALYSIS_PARAMS
    const p = JSON.parse(raw)
    return {
      segmentation: { ...DEFAULT_ANALYSIS_PARAMS.segmentation, ...(p.segmentation || {}) },
      scoring: { ...DEFAULT_ANALYSIS_PARAMS.scoring, ...(p.scoring || {}) },
    }
  } catch {
    return DEFAULT_ANALYSIS_PARAMS
  }
}

export function storeParams(p) {
  try { localStorage.setItem('livemesh.analysisParams', JSON.stringify(p)) } catch {                    }
}

export default function ParamsPanel({ params, onChange, onClose, onRescore, rescoreBusy }) {
  const set = (group, key, raw) => {
    const v = raw === '' ? '' : Number(raw)
    onChange({ ...params, [group]: { ...params[group], [key]: v } })
  }
  const resetGroup = (group) =>
    onChange({ ...params, [group]: { ...DEFAULT_ANALYSIS_PARAMS[group] } })

  return (
    <div className="params-overlay" onClick={onClose}>
      <div className="params-panel" onClick={e => e.stopPropagation()}>
        <div className="eval-header">
          <span className="eval-title">Analysis settings</span>
          <button className="eval-close-btn" onClick={onClose} title="Close">✕</button>
        </div>
        <div className="params-body">
          {Object.keys(FIELDS).map(group => (
            <section key={group} className="params-group">
              <div className="params-group-head">
                <span>{TITLES[group]}</span>
                <button className="params-reset" onClick={() => resetGroup(group)}>Defaults</button>
              </div>
              {FIELDS[group].map(([key, label, step, help]) => {
                const def = DEFAULT_ANALYSIS_PARAMS[group][key]
                const val = params[group][key]
                const changed = val !== '' && Number(val) !== def
                return (
                  <label key={key} className="params-row" title={help}>
                    <span className={`params-label${changed ? ' changed' : ''}`}>{label}</span>
                    <input
                      type="number" step={step} value={val}
                      onChange={e => set(group, key, e.target.value)}
                    />
                    <span className="params-default">default {def}</span>
                  </label>
                )
              })}
            </section>
          ))}
          <p className="params-note">
            These values are design choices, not calibrated constants; the motion and
            deformation floors in particular have not been estimated from data. Adjust them
            to the conventions of your teacher or school. Settings are kept in this browser.
          </p>
          {onRescore && (
            <button className="params-rescore" disabled={rescoreBusy} onClick={onRescore}>
              {rescoreBusy ? 'Re-scoring…' : 'Re-score current job with these assessment settings'}
            </button>
          )}
        </div>
      </div>
    </div>
  )
}
