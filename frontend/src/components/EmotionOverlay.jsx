import { useState, useEffect, useRef } from 'react'

const EMOTION_COLORS = {
  0: '#a16207',
  1: '#1d4ed8',
  2: '#15803d',
  3: '#c2410c',
  4: '#4338ca',
  5: '#b91c1c',
  6: '#596073',
}

const EMOTION_EMOJI = {
  0: '😲', 1: '😨', 2: '🤢',
  3: '😄', 4: '😢', 5: '😠', 6: '😐',
}

const PERSIST_MS = 200

function useHeldTag(segments, frame, fps) {
  const [visibleTag, setVisibleTag] = useState(null)
  const [opacity, setOpacity]       = useState(0)
  const hideTimer = useRef(null)

  useEffect(() => {
    if (!segments || segments.length === 0) { setVisibleTag(null); setOpacity(0); return }
    const currentSec = frame / fps
    const hit = segments.find(t => currentSec >= t.start_sec && currentSec <= t.end_sec)

    if (hit) {
      if (hideTimer.current) { clearTimeout(hideTimer.current); hideTimer.current = null }
      setVisibleTag(hit)
      setOpacity(1)
    } else if (visibleTag) {
      if (!hideTimer.current) {
        hideTimer.current = setTimeout(() => {
          setOpacity(0)
          setTimeout(() => setVisibleTag(null), 200)
          hideTimer.current = null
        }, PERSIST_MS)
      }
    }
  }, [frame, fps, segments])

  useEffect(() => () => { if (hideTimer.current) clearTimeout(hideTimer.current) }, [])

  return [visibleTag, opacity]
}

function Badge({ segments, frame, fps, label, dim }) {
  const [tag, opacity] = useHeldTag(segments, frame, fps)

  const color = tag ? (EMOTION_COLORS[tag.emotion_id] ?? '#11131a') : '#8b93a4'
  const emoji = tag ? (EMOTION_EMOJI[tag.emotion_id] ?? '🙂') : '–'

  return (
    <div style={{
      background:     'rgba(255,255,255,0.93)',
      boxShadow:      '0 1px 6px rgba(15,20,35,0.14)',
      border:         `1px solid ${color}55`,
      borderRadius:   10,
      padding:        '8px 12px',
      display:        'flex',
      alignItems:     'center',
      gap:            10,
      pointerEvents:  'none',
      backdropFilter: 'blur(8px)',
      opacity:        tag ? (dim ? Math.min(opacity, 0.75) : opacity) : 0.45,
      transition:     'opacity 0.2s ease',
      minWidth:       180,
    }}>
      <span style={{ fontSize: 26, lineHeight: 1 }}>{emoji}</span>
      <div>
        {label && (
          <div style={{ fontSize: 11, color: '#596073', letterSpacing: '0.08em',
                        textTransform: 'uppercase', marginBottom: 2 }}>
            {label}
          </div>
        )}
        <div style={{ color, fontWeight: 700, fontSize: 14, letterSpacing: '0.02em' }}>
          {tag ? tag.emotion.toUpperCase() : 'NO READING'}
        </div>
        <div style={{ fontSize: 12.5, color: '#596073', marginTop: 1 }}>
          {tag ? `${Math.round(tag.confidence * 100)}% confidence` : '—'}
        </div>
      </div>
    </div>
  )
}

export default function EmotionOverlay({ tags, tracks, frame, fps = 25 }) {
  const pair = tracks && (tracks.per_frame?.segments?.length || tracks.video?.segments?.length)
    ? [tracks.per_frame, tracks.video]
    : null

  return (
    <div style={{
      position: 'absolute', bottom: 12, right: 12,
      display: 'flex', flexDirection: 'column', gap: 6, alignItems: 'flex-end',
      pointerEvents: 'none',
    }}>
      {pair
        ? pair.map((t, i) => (
            <Badge key={t?.label ?? i} segments={t?.segments} frame={frame} fps={fps}
                   label={t?.label} dim={i > 0} />
          ))
        : <Badge segments={tags} frame={frame} fps={fps} />}
    </div>
  )
}
