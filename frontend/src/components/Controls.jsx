export default function Controls({
  isPlaying,
  onPlayPause,
  frame,
  numFrames,
  fps,
  onSeek,
  speed,
  onSpeedChange,
  wireframe,
  onWireframeToggle,
  onReset,
}) {
  const totalSec = numFrames / fps
  const curSec = frame / fps

  const fmt = (s) => {
    const m = Math.floor(s / 60)
    const sec = (s % 60).toFixed(1).padStart(4, '0')
    return `${m}:${sec}`
  }

  const pct = numFrames > 1 ? (frame / (numFrames - 1)) * 100 : 0

  return (
    <div className="controls-bar">
      <div className="timeline-wrap">
        <div className="timeline-track">
          <div className="timeline-fill" style={{ width: `${pct}%` }} />
        </div>
        <input
          type="range"
          className="timeline-input"
          min={0}
          max={Math.max(0, numFrames - 1)}
          value={frame}
          onChange={(e) => onSeek(Number(e.target.value))}
        />
      </div>

      <div className="controls-row">
        <button className="ctrl-btn" title="Reset" onClick={onReset}>⏮</button>

        <button
          className="ctrl-btn ctrl-btn-play"
          title={isPlaying ? 'Pause' : 'Play'}
          onClick={onPlayPause}
        >
          {isPlaying ? '⏸' : '▶'}
        </button>

        <div className="time-display">
          {fmt(curSec)} / {fmt(totalSec)}
        </div>

        <div className="ctrl-spacer" />

        <span className="ctrl-label">Speed</span>
        <select
          className="speed-select"
          value={speed}
          onChange={(e) => onSpeedChange(Number(e.target.value))}
        >
          <option value={0.25}>0.25x</option>
          <option value={0.5}>0.5x</option>
          <option value={1}>1x</option>
          <option value={1.5}>1.5x</option>
          <option value={2}>2x</option>
        </select>

        <button
          className={`ctrl-btn ${wireframe ? 'active' : ''}`}
          title="Toggle wireframe"
          onClick={onWireframeToggle}
        >
          ⬡
        </button>
      </div>
    </div>
  )
}
