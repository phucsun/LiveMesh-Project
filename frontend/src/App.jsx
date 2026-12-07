import { useState, useEffect, useRef } from 'react'
import Viewer3D from './components/Viewer3D'
import Controls from './components/Controls'
import EmotionOverlay from './components/EmotionOverlay'
import ScoreWidget from './components/ScoreWidget'
import EvaluationPanel from './components/EvaluationPanel'
import ParamsPanel, { loadStoredParams, storeParams } from './components/ParamsPanel'
import { getMockScene } from './mock/generateMockScene'
import { loadBinFromFile, parseBin, appendEmotionTrailer, mergeSceneChunks, mergeBinChunks } from './utils/loadBin'
import API_URL from './config'

const STAGES = [
  { key: 'lp',      label: 'LivePortrait — animating face' },
  { key: 'deca',    label: 'DECA — reconstructing 3D mesh' },
  { key: 'emotion', label: 'MA3D-Net — detecting emotions' },
  { key: 'pack',    label: 'Packing result' },
]

function stageIndex(pct) {
  if (pct < 40) return 0
  if (pct < 80) return 1
  if (pct < 95) return 2
  return 3
}

function runMockPipeline(onProgress) {
  return new Promise((resolve) => {
    let step = 0
    const tick = () => {
      step++
      onProgress(step)
      if (step < 100) setTimeout(tick, 30 + Math.random() * 20)
      else resolve(getMockScene())
    }
    tick()
  })
}

function extractVideoFrame(file, atSec = 1) {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file)
    const video = document.createElement('video')
    let settled = false
    const done = (out) => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      URL.revokeObjectURL(url)
      resolve(out)
    }
    const timer = setTimeout(() => done(null), 15000)
    video.muted = true
    video.playsInline = true
    video.preload = 'auto'
    video.onerror = () => done(null)
    video.onloadedmetadata = () => {
      const d = Number.isFinite(video.duration) ? video.duration : 0
      video.currentTime = d > 0 ? Math.min(atSec, d / 2) : 0.05
    }
    video.onseeked = () => {
      if (!video.videoWidth || !video.videoHeight) return done(null)
      const canvas = document.createElement('canvas')
      canvas.width = video.videoWidth
      canvas.height = video.videoHeight
      canvas.getContext('2d').drawImage(video, 0, 0)
      canvas.toBlob(blob => done(blob
        ? new File([blob], 'portrait_from_video.jpg', { type: 'image/jpeg' })
        : null), 'image/jpeg', 0.95)
    }
    video.src = url
  })
}

async function resolvePortrait(sourceFile, studentFile, drivingFile) {
  if (sourceFile) return sourceFile
  for (const f of [studentFile, drivingFile]) {
    if (!f) continue
    if (f.type.startsWith('image/')) return f
    const still = await extractVideoFrame(f)
    if (still) return still
  }
  return null
}

async function runRealPipeline(apiUrl, sourceFile, drivingFile, studentFile,
                               onProgress, onStage, onLpVideo, onProgressiveScene, analysisParams) {
  onStage('Uploading files...'); onProgress(2)
  const form = new FormData()
  form.append('source',  sourceFile)
  form.append('driving', drivingFile)
  if (studentFile) form.append('student', studentFile)
  if (analysisParams) form.append('params', JSON.stringify(analysisParams))

  const res = await fetch(`${apiUrl}/process`, { method: 'POST', body: form })
  if (!res.ok) throw new Error(`Upload failed: ${res.status} ${res.statusText}`)
  const { job_id, has_evaluation, chunked: uploadChunked } = await res.json()
  onProgress(5)

  let lpFetched = false
  let failCount = 0
  let downloading = false
  let polling = false
  const fetchedChunks = new Set()
  const chunkBuffers = []
  const chunkScenes = []
  let firstLpFetched = false

  const fetchChunk = async (index) => {
    if (fetchedChunks.has(index)) return
    fetchedChunks.add(index)
    try {
      const [meshRes, emoRes] = await Promise.all([
        fetch(`${apiUrl}/result/${job_id}/chunk/${index}`),
        fetch(`${apiUrl}/emotions/${job_id}/chunk/${index}`).catch(() => null),
      ])
      if (!meshRes.ok) throw new Error(`Chunk ${index + 1} download failed`)
      const buffer = await meshRes.arrayBuffer()
      const scene = parseBin(buffer)
      if (index > 0 && scene.texImageUrl) {
        URL.revokeObjectURL(scene.texImageUrl)
        scene.texImageUrl = null
      }
      scene.emotionTags = emoRes && emoRes.ok ? await emoRes.json() : []
      chunkBuffers[index] = buffer
      chunkScenes[index] = scene

      let contiguous = 0
      while (chunkScenes[contiguous]) contiguous++
      if (contiguous) onProgressiveScene(mergeSceneChunks(chunkScenes.slice(0, contiguous)))

      if (index === 0 && !firstLpFetched) {
        firstLpFetched = true
        fetch(`${apiUrl}/lp_video/${job_id}/chunk/0`)
          .then(r => r.ok ? r.blob() : null)
          .then(blob => blob && onLpVideo(URL.createObjectURL(blob)))
          .catch(() => {})
      }
    } catch (err) {
      fetchedChunks.delete(index)
      throw err
    }
  }

  const data = await new Promise((resolve, reject) => {
    const interval = setInterval(async () => {
      if (downloading || polling) return
      polling = true
      try {
        const s = await fetch(`${apiUrl}/status/${job_id}`).then(r => r.json())
        failCount = 0
        if (s.status === 'error') { clearInterval(interval); reject(new Error(s.message || 'Pipeline error')); return }
        if (s.progress !== undefined) onProgress(s.progress)
        if (s.stage) onStage(s.stage)
        if (s.chunked || uploadChunked) {
          const ready = Array.isArray(s.ready_chunks) ? s.ready_chunks : []
          await Promise.all(ready.filter(i => !fetchedChunks.has(i)).map(fetchChunk))
        }
        if (s.lp_ready && !lpFetched) {
          lpFetched = true
          fetch(`${apiUrl}/lp_video/${job_id}`)
            .then(r => r.ok ? r.blob() : null)
            .then(blob => blob && onLpVideo(URL.createObjectURL(blob)))
            .catch(() => {})
        }
        if (s.status === 'done') {
          downloading = true
          clearInterval(interval)
          if (s.chunked || uploadChunked) {
            const total = s.total_chunks ?? chunkScenes.length
            await Promise.all(Array.from({ length: total }, (_, i) => i)
              .filter(i => !fetchedChunks.has(i)).map(fetchChunk))
            const scenes = chunkScenes.slice(0, total)
            const buffers = chunkBuffers.slice(0, total)
            if (scenes.some(x => !x) || buffers.some(x => !x)) {
              throw new Error('One or more 3D chunks are missing')
            }
            const merged = mergeSceneChunks(scenes)
            resolve({ bin: merged, binBuffer: mergeBinChunks(buffers),
                      emotionTags: merged.emotionTags || [], emotionTracks: null })
            return
          }
          onStage('Downloading result...'); onProgress(96)
          const [meshRes, emoRes, trackRes] = await Promise.all([
            fetch(`${apiUrl}/result/${job_id}`),
            fetch(`${apiUrl}/emotions/${job_id}`),
            fetch(`${apiUrl}/emotion-tracks/${job_id}`).catch(() => null),
          ])
          if (!meshRes.ok) throw new Error('Failed to download result')
          const buffer = await meshRes.arrayBuffer()
          const tags = emoRes.ok ? await emoRes.json() : []
          const tracks = trackRes && trackRes.ok ? await trackRes.json() : null
          resolve({ bin: parseBin(buffer), binBuffer: buffer, emotionTags: tags, emotionTracks: tracks })
        }
      } catch (err) {
        failCount++
        if (failCount >= 5) { clearInterval(interval); reject(err) }
      } finally {
        polling = false
      }
    }, 3000)
  })
  return { data: data.bin, binBuffer: data.binBuffer, emotionTags: data.emotionTags,
           emotionTracks: data.emotionTracks, jobId: job_id, hasEvaluation: has_evaluation }
}

function MediaPanel({ label, icon, hint, accept, onFile, videoRef, mediaUrl, isImage, isOutput,
                      muted = true, onToggleMute, collapsed = false, onToggleCollapsed, children }) {
  const inputRef = useRef()
  const [dragging, setDragging] = useState(false)

  const handleDrop = (e) => {
    e.preventDefault(); setDragging(false)
    const f = e.dataTransfer.files[0]
    if (f && onFile) onFile(f)
  }

  useEffect(() => {
    if (videoRef?.current) videoRef.current.muted = muted
  }, [muted, mediaUrl])

  return (
    <div className={`media-panel${collapsed ? ' collapsed' : ''}`}>
      <div className="media-label-bar">
        <span>{label}</span>
        <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          {onToggleMute && mediaUrl && !isImage && (
            <button
              className="media-change-btn"
              onClick={onToggleMute}
              title={muted ? 'Unmute' : 'Mute'}
            >{muted ? '🔇' : '🔊'}</button>
          )}
          {onFile && mediaUrl && !collapsed && (
            <button className="media-change-btn" onClick={() => inputRef.current?.click()} title="Change">↺</button>
          )}
          {onToggleCollapsed && mediaUrl && (
            <button
              className={`media-hide-btn${collapsed ? ' off' : ''}`}
              onClick={onToggleCollapsed}
              title={collapsed ? 'Show video' : 'Hide video'}
            >{collapsed ? 'Show' : 'Hide'}</button>
          )}
        </span>
      </div>
      <div className="media-body" style={collapsed ? { display: 'none' } : undefined}>
        {mediaUrl ? (
          isImage ? (
            <img src={mediaUrl} className="media-fill" alt={label} />
          ) : (
            <video ref={videoRef} src={mediaUrl} playsInline preload="auto" className="media-fill" />
          )
        ) : null}
        {mediaUrl && !isImage && children}
        {!mediaUrl && (
          <div
            className={`media-dropzone${dragging ? ' dragover' : ''}${isOutput ? ' output' : ''}`}
            onDragOver={onFile ? (e) => { e.preventDefault(); setDragging(true) } : undefined}
            onDragLeave={onFile ? () => setDragging(false) : undefined}
            onDrop={onFile ? handleDrop : undefined}
            onClick={onFile ? () => inputRef.current?.click() : undefined}
            style={onFile ? { cursor: 'pointer' } : {}}
          >
            <span className="media-dz-icon">{icon}</span>
            <span className="media-dz-text">{hint}</span>
            {!isOutput && <span className="media-dz-hint">Click or drag & drop</span>}
          </div>
        )}
      </div>
      {onFile && (
        <input ref={inputRef} type="file" accept={accept} style={{ display: 'none' }}
          onChange={e => { if (e.target.files[0]) onFile(e.target.files[0]) }} />
      )}
    </div>
  )
}

function VideoTransport({ videoRef, mediaUrl }) {
  const [, setTick] = useState(0)
  useEffect(() => {
    const v = videoRef.current
    if (!v) return
    const bump = () => setTick(t => t + 1)
    const evs = ['timeupdate', 'play', 'pause', 'seeked', 'loadedmetadata']
    evs.forEach(e => v.addEventListener(e, bump))
    return () => evs.forEach(e => v.removeEventListener(e, bump))
  }, [mediaUrl])
  const v = videoRef.current
  const dur = v && Number.isFinite(v.duration) ? v.duration : 0
  const fmt = (x) => {
    if (!Number.isFinite(x)) return '0:00.0'
    const m = Math.floor(x / 60)
    return `${m}:${(x % 60).toFixed(1).padStart(4, '0')}`
  }
  const toggle = () => {
    if (!v) return
    if (v.paused) v.play().catch(() => {}); else v.pause()
  }
  const seek = (e) => {
    if (!v) return
    v.currentTime = Math.max(0, Math.min(Math.max(0, dur - 0.05), Number(e.target.value)))
  }
  return (
    <div className="video-transport" onClick={e => e.stopPropagation()}>
      <button className="vt-play" onClick={toggle} title={v && !v.paused ? 'Pause' : 'Play'}>
        {v && !v.paused ? '⏸' : '▶'}
      </button>
      <input
        className="vt-seek"
        type="range"
        min={0}
        max={dur || 0}
        step={0.05}
        value={v ? Math.min(v.currentTime, dur || 0) : 0}
        onChange={seek}
        title="Seek"
      />
      <span className="vt-time">{fmt(v?.currentTime)} / {fmt(v?.duration)}</span>
    </div>
  )
}

export default function App() {
  const [sourceFile,  setSourceFile]  = useState(null)
  const [drivingFile, setDrivingFile] = useState(null)
  const [studentFile, setStudentFile] = useState(null)

  const [drivingVideoUrl,  setDrivingVideoUrl]  = useState(null)
  const [drivingIsImage,   setDrivingIsImage]   = useState(false)
  const [studentVideoUrl,  setStudentVideoUrl]  = useState(null)
  const [lpVideoUrl,       setLpVideoUrl]       = useState(null)
  const [binUrl,           setBinUrl]           = useState(null)

  const [status,      setStatus]      = useState('idle')
  const [progress,    setProgress]    = useState(0)
  const [stageName,   setStageName]   = useState('')
  const [sceneData,   setSceneData]   = useState(null)
  const [emotionTags, setEmotionTags] = useState([])
  const [emotionTracks, setEmotionTracks] = useState(null)

  const [currentJobId,     setCurrentJobId]     = useState(null)
  const [evaluationResult, setEvaluationResult] = useState(null)
  const [evalPending,      setEvalPending]      = useState(false)
  const [evalOpen,         setEvalOpen]         = useState(false)
  const evalPollRef = useRef(null)

  const [analysisParams, setAnalysisParamsState] = useState(loadStoredParams)
  const [paramsOpen,     setParamsOpen]     = useState(false)
  const [rescoreBusy,    setRescoreBusy]    = useState(false)
  const setAnalysisParams = (p) => { setAnalysisParamsState(p); storeParams(p) }
  const rescoreJob = async () => {
    if (!API_URL || !currentJobId) return
    setRescoreBusy(true)
    try {
      const r = await fetch(`${API_URL}/rescore/${currentJobId}`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ scoring: analysisParams.scoring }),
      })
      if (!r.ok) throw new Error(`${r.status} ${r.statusText}`)
      const expr = await r.json()
      setEvaluationResult(prev => prev ? { ...prev, expression: expr,
        params: { ...(prev.params || {}), scoring: analysisParams.scoring } } : prev)
      setParamsOpen(false)
    } catch (err) {
      alert(`Re-scoring failed: ${err.message}`)
    } finally {
      setRescoreBusy(false)
    }
  }

  const pollEvaluation = (jobId) => {
    if (evalPollRef.current) { clearInterval(evalPollRef.current); evalPollRef.current = null }
    const fetchEval = async () => {
      try {
        const r = await fetch(`${API_URL}/evaluation/${jobId}`)
        if (r.ok) {
          const ev = await r.json()
          setEvaluationResult(ev)
          if (!ev.evaluation_pending) { setEvalPending(false); return true }
        }
      } catch {}
      return false
    }
    fetchEval().then(done => {
      if (done) return
      let polls = 0
      evalPollRef.current = setInterval(async () => {
        polls++
        if (await fetchEval() || polls >= 450) {
          clearInterval(evalPollRef.current); evalPollRef.current = null
          setEvalPending(false)
        }
      }, 4000)
    })
  }

  const assessPractice = async (file) => {
    if (!API_URL || !currentJobId || !file) return
    const form = new FormData()
    form.append('student', file)
    form.append('params', JSON.stringify(analysisParams))
    setEvalPending(true)
    setEvaluationResult(prev => prev ? { ...prev, expression: undefined } : prev)
    try {
      const r = await fetch(`${API_URL}/evaluate/${currentJobId}`, { method: 'POST', body: form })
      if (!r.ok) throw new Error(`${r.status} ${r.statusText}`)
      pollEvaluation(currentJobId)
    } catch (err) {
      setEvalPending(false)
      alert(`Assessment failed to start: ${err.message}`)
    }
  }

  const [frame,     setFrame]     = useState(0)
  const [isPlaying, setIsPlaying] = useState(false)
  const [speed,     setSpeed]     = useState(1)
  const [wireframe, setWireframe] = useState(false)
  const [teacherMuted, setTeacherMuted] = useState(false)
  const [studentMuted, setStudentMuted] = useState(true)
  const [studentHidden, setStudentHidden] = useState(false)

  const [showStageBubble, setShowStageBubble] = useState(false)
  const [inputW,          setInputW]          = useState(340)
  const [pipMain,         setPipMain]         = useState('3d')

  const rafRef          = useRef()
  const fallbackClockRef = useRef({ time: 0, stamp: 0 })
  const frameRef        = useRef(0)
  const teacherVideoRef = useRef()
  const studentVideoRef = useRef()
  const lpVideoRef      = useRef()

  const hasApi     = Boolean(API_URL)
  const filesReady = Boolean(drivingFile)
  const activeStage = stageIndex(progress)

  const onResizeStart = (e) => {
    e.preventDefault()
    const startX = e.clientX
    const startW = inputW
    const onMove = (ev) => {
      setInputW(Math.max(220, Math.min(640, startW + (ev.clientX - startX))))
    }
    const onUp = () => {
      window.removeEventListener('mousemove', onMove)
      window.removeEventListener('mouseup', onUp)
    }
    window.addEventListener('mousemove', onMove)
    window.addEventListener('mouseup', onUp)
  }

  const playbackVideos = () => [
    !drivingIsImage ? teacherVideoRef.current : null,
    lpVideoRef.current,
  ].filter(Boolean)

  useEffect(() => {
    const v = studentVideoRef.current
    if (!v) return
    if (isPlaying && !studentHidden && !v.ended) v.play().catch(() => {})
    else if (!isPlaying || studentHidden) v.pause()
  }, [isPlaying, studentHidden])

  const masterVideo = () => (
    (!drivingIsImage && teacherVideoRef.current) ||
    lpVideoRef.current || null
  )

  const seekVideo = (video, seconds) => {
    if (!video || !Number.isFinite(seconds)) return
    const maxTime = Number.isFinite(video.duration) && video.duration > 0
      ? Math.max(0, video.duration - 0.001)
      : seconds
    video.currentTime = Math.max(0, Math.min(seconds, maxTime))
  }

  const [mediaDur, setMediaDur] = useState(0)
  useEffect(() => {
    const vids = playbackVideos()
    const update = () => {
      const d = vids.map(v => v.duration).filter(x => Number.isFinite(x) && x > 0)
      setMediaDur(d.length ? Math.min(...d) : 0)
    }
    update()
    vids.forEach(v => v.addEventListener('loadedmetadata', update))
    return () => vids.forEach(v => v.removeEventListener('loadedmetadata', update))
  }, [drivingVideoUrl, lpVideoUrl, drivingIsImage])

  const tl = sceneData
    ? { fps: sceneData.fps, numFrames: sceneData.numFrames }
    : (mediaDur > 0 ? { fps: 25, numFrames: Math.max(1, Math.floor(mediaDur * 25)) } : null)
  const tlFps = tl?.fps, tlFrames = tl?.numFrames

  const lastSeekRef = useRef(new WeakMap())
  const HARD_SYNC_SEC = 0.4
  const SEEK_COOLDOWN_MS = 1500
  const DRIFT_SMOOTHING = 0.05
  const DRIFT_START_SEC = 0.12
  const DRIFT_STOP_SEC = 0.03
  const DRIFT_RATE = 0.03
  const driftRef = useRef(new WeakMap())

  useEffect(() => {
    const videos = playbackVideos()
    const master = masterVideo()
    videos.forEach(video => { video.playbackRate = speed })
    if (!isPlaying || !tlFps) {
      videos.forEach(video => video.pause())
      if (tlFps && master?.readyState >= 1) {
        const time = master.currentTime
        videos.forEach(video => { if (video !== master) seekVideo(video, time) })
        const exactFrame = Math.min(tlFrames - 1, Math.max(0, Math.floor(time * tlFps + 1e-6)))
        frameRef.current = exactFrame
        setFrame(exactFrame)
      }
      return
    }

    let initialTime = master?.readyState >= 1
      ? master.currentTime
      : frameRef.current / tlFps
    const timelineDuration = tlFrames / tlFps
    const mediaDurations = videos
      .map(video => video.duration)
      .filter(value => Number.isFinite(value) && value > 0)
    const duration = mediaDurations.length
      ? Math.min(timelineDuration, ...mediaDurations)
      : timelineDuration
    if (initialTime >= duration - 1 / tlFps) {
      initialTime = 0
      frameRef.current = 0
      setFrame(0)
      videos.forEach(video => seekVideo(video, 0))
    }
    fallbackClockRef.current = { time: initialTime, stamp: performance.now() }
    driftRef.current = new WeakMap()
    videos.forEach(video => {
      if (video !== master) seekVideo(video, initialTime)
      video.play().catch(() => {})
    })

    const tick = (ts) => {
      let mediaTime
      if (master?.readyState >= 1 && Number.isFinite(master.currentTime)) {
        mediaTime = master.currentTime
        fallbackClockRef.current = { time: mediaTime, stamp: ts }
      } else {
        const clock = fallbackClockRef.current
        mediaTime = clock.time + (ts - clock.stamp) * speed / 1000
      }

      const bounded = Math.max(0, Math.min(mediaTime, Math.max(0, duration - 1 / tlFps)))
      const target = Math.min(tlFrames - 1, Math.max(0, Math.floor(bounded * tlFps + 1e-6)))
      if (target !== frameRef.current) {
        frameRef.current = target
        setFrame(target)
      }

      const now = performance.now()
      videos.forEach(video => {
        if (video === master || video.seeking || video.readyState < 2) return
        if (video.paused && !video.ended) video.play().catch(() => {})
        const maxTime = Number.isFinite(video.duration)
          ? Math.max(0, video.duration - 0.001) : mediaTime
        const wanted = Math.max(0, Math.min(mediaTime, maxTime))
        const rawDrift = wanted - video.currentTime
        const st = driftRef.current.get(video) || { ema: rawDrift, correcting: 0 }
        st.ema += (rawDrift - st.ema) * DRIFT_SMOOTHING
        driftRef.current.set(video, st)
        const drift = st.ema
        const last = lastSeekRef.current.get(video) || 0
        if (Math.abs(rawDrift) > HARD_SYNC_SEC && now - last > SEEK_COOLDOWN_MS) {
          seekVideo(video, wanted)
          lastSeekRef.current.set(video, now)
          st.ema = 0; st.correcting = 0
          video.playbackRate = speed
        } else {
          if (!st.correcting && Math.abs(drift) > DRIFT_START_SEC) st.correcting = Math.sign(drift)
          else if (st.correcting && (Math.abs(drift) < DRIFT_STOP_SEC || Math.sign(drift) !== st.correcting)) st.correcting = 0
          const target = speed * (1 + DRIFT_RATE * st.correcting)
          if (Math.abs(video.playbackRate - target) > 1e-3) video.playbackRate = target
        }
      })

      if (mediaTime >= duration || (master?.ended && duration > 0)) {
        const endFrame = Math.min(tlFrames - 1,
          Math.max(0, Math.floor((duration - 1 / tlFps) * tlFps + 1e-6)))
        frameRef.current = endFrame
        setFrame(endFrame)
        setIsPlaying(false)
        return
      }
      rafRef.current = requestAnimationFrame(tick)
    }
    rafRef.current = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(rafRef.current)
  }, [isPlaying, tlFps, tlFrames, speed, drivingIsImage,
      drivingVideoUrl, lpVideoUrl])


  useEffect(() => {
    if (!lpVideoUrl) return
    const output = lpVideoRef.current
    if (!output) return
    const syncOutput = () => {
      const master = masterVideo()
      const time = master && master !== output
        ? master.currentTime
        : frameRef.current / (sceneData?.fps ?? 25)
      seekVideo(output, time)
      output.playbackRate = speed
      if (isPlaying) output.play().catch(() => {})
    }
    if (output.readyState >= 1) syncOutput()
    output.addEventListener('loadedmetadata', syncOutput, { once: true })
    return () => output.removeEventListener('loadedmetadata', syncOutput)
  }, [lpVideoUrl])

  useEffect(() => {
    if (lpVideoRef.current) lpVideoRef.current.muted = true
  }, [lpVideoUrl])


  const resetPlayer = () => {
    frameRef.current = 0; setFrame(0); setIsPlaying(false)
    ;[teacherVideoRef.current, studentVideoRef.current, lpVideoRef.current].filter(Boolean).forEach(v => {
      v.pause(); v.currentTime = 0
    })
  }

  const handleSeek = (f) => {
    frameRef.current = f; setFrame(f)
    const t = f / (tlFps ?? 25)
    playbackVideos().forEach(v => seekVideo(v, t))
    fallbackClockRef.current = { time: t, stamp: performance.now() }
  }

  const handleSeekToSegment = (teacherSec, studentSec) => {
    setIsPlaying(false)
    const fps = tlFps ?? 25
    const time = teacherSec ?? studentSec ?? 0
    const f = Math.max(0, Math.min((tlFrames ?? 1) - 1,
      Math.round(time * fps)))
    frameRef.current = f
    setFrame(f)
    playbackVideos().forEach(video => seekVideo(video, time))
    if (studentSec != null) seekVideo(studentVideoRef.current, studentSec)
    fallbackClockRef.current = { time, stamp: performance.now() }
  }

  const handleSourceFile = (e) => {
    const f = e.target.files[0]
    if (f) setSourceFile(f)
    e.target.value = ''
  }

  const handleTeacherFile = (f) => {
    setDrivingFile(f)
    if (drivingVideoUrl) URL.revokeObjectURL(drivingVideoUrl)
    setDrivingVideoUrl(URL.createObjectURL(f))
    setDrivingIsImage(f.type.startsWith('image/'))
  }

  const handleStudentFile = (f) => {
    setStudentFile(f)
    if (studentVideoUrl) URL.revokeObjectURL(studentVideoUrl)
    setStudentVideoUrl(URL.createObjectURL(f))
  }

  const handleStudentUpload = (f) => {
    handleStudentFile(f)
    if (hasApi && status === 'done' && currentJobId) assessPractice(f)
  }

  const handleProcess = async () => {
    resetPlayer()
    setStatus('processing'); setProgress(0); setStageName('')
    setSceneData(null); setEmotionTags([]); setEmotionTracks(null)
    setEvaluationResult(null); setCurrentJobId(null); setEvalPending(false)
    if (evalPollRef.current) { clearInterval(evalPollRef.current); evalPollRef.current = null }

    try {
      let data, emotionTags = []
      if (hasApi && filesReady) {
        if (!sourceFile) setStageName('Taking a portrait from the video...')
        const portrait = await resolvePortrait(sourceFile, studentFile, drivingFile)
        if (!portrait) throw new Error('No portrait: upload one, or use a video the browser can decode')
        const { data: binData, binBuffer, emotionTags: tags, emotionTracks: tracks, jobId, hasEvaluation } = await runRealPipeline(
          API_URL, portrait, drivingFile, studentFile, setProgress, setStageName, setLpVideoUrl,
          progressive => {
            setSceneData(progressive)
            setEmotionTags(progressive.emotionTags || [])
          },
          analysisParams,
        )
        data        = binData
        emotionTags = tags ?? []
        setEmotionTracks(tracks ?? null)
        setCurrentJobId(jobId)

        if (binBuffer) {
          const withEmo = appendEmotionTrailer(binBuffer, emotionTags)
          const blob = new Blob([withEmo], { type: 'application/octet-stream' })
          if (binUrl) URL.revokeObjectURL(binUrl)
          setBinUrl(URL.createObjectURL(blob))
        }

        if (jobId) {
          if (hasEvaluation) setEvalPending(true)
          pollEvaluation(jobId)
        }
      } else {
        data = await runMockPipeline(setProgress)
      }
      setSceneData(data); setEmotionTags(emotionTags)
      setStatus('done'); setProgress(100); setIsPlaying(true)
    } catch (err) {
      setStatus('error'); setStageName(err.message)
    }
  }

  const handleBinLoad = async (e) => {
    const file = e.target.files[0]
    if (!file) return
    try {
      setStatus('processing'); setProgress(50)
      const data = await loadBinFromFile(file)
      setSceneData(data); setEmotionTags(data.emotionTags || []); setEmotionTracks(null)
      setStatus('done'); setProgress(100); setIsPlaying(true)
    } catch (err) {
      alert('Failed to load .bin: ' + err.message); setStatus('idle')
    }
  }

  const handleLpVideoLoad = (e) => {
    const file = e.target.files[0]
    if (!file) return
    if (lpVideoUrl) URL.revokeObjectURL(lpVideoUrl)
    setLpVideoUrl(URL.createObjectURL(file))
  }

  const downloadAnalysis = () => {
    if (!evaluationResult) return
    const blob = new Blob([JSON.stringify(evaluationResult, null, 2)], { type: 'application/json' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `analysis_${currentJobId || 'result'}.json`
    a.click()
    URL.revokeObjectURL(a.href)
  }

  const handleAnalysisLoad = async (e) => {
    const file = e.target.files[0]
    if (!file) return
    try {
      const obj = JSON.parse(await file.text())
      setEvaluationResult(obj)
    } catch (err) {
      alert('Invalid analysis .json: ' + err.message)
    }
    e.target.value = ''
  }

  const saveSession = async () => {
    try {
      const { default: JSZip } = await import('jszip')
      const zip = new JSZip()
      if (binUrl)     zip.file('mesh_sequence.bin',     await (await fetch(binUrl)).blob())
      if (lpVideoUrl) zip.file('liveportrait_output.mp4', await (await fetch(lpVideoUrl)).blob())
      if (evaluationResult && !evaluationResult.error)
        zip.file('analysis.json', JSON.stringify(evaluationResult, null, 2))
      const ext = (f, d) => (f?.name?.match(/\.[a-z0-9]+$/i)?.[0] || d).toLowerCase()
      if (drivingFile) zip.file(`inputs/teacher${ext(drivingFile, '.mp4')}`, drivingFile)
      if (studentFile) zip.file(`inputs/student${ext(studentFile, '.mp4')}`, studentFile)
      if (sourceFile)  zip.file(`inputs/portrait${ext(sourceFile, '.png')}`, sourceFile)
      const blob = await zip.generateAsync({ type: 'blob' })
      const a = document.createElement('a')
      a.href = URL.createObjectURL(blob)
      a.download = `livemesh_session_${currentJobId || Date.now()}.zip`
      a.click()
      URL.revokeObjectURL(a.href)
    } catch (err) {
      alert('Failed to save session: ' + err.message)
    }
  }

  const handleSessionLoad = async (e) => {
    const file = e.target.files[0]
    if (file) await loadSession(file)
    e.target.value = ''
  }

  useEffect(() => {
    const q = new URLSearchParams(window.location.search)
    const asFile = async (url, type) => {
      const r = await fetch(url)
      if (!r.ok) throw new Error(`${r.status} ${url}`)
      const blob = await r.blob()
      return new File([blob], url.split('/').pop(), { type: type || blob.type })
    }
    ;(async () => {
      try {
        if (q.get('teacher')) handleTeacherFile(await asFile(q.get('teacher'), 'video/mp4'))
        if (q.get('student')) handleStudentFile(await asFile(q.get('student'), 'video/mp4'))
        if (q.get('session')) await loadSession(await asFile(q.get('session'), 'application/zip'))
      } catch (err) {
        console.warn('URL preload failed:', err)
      }
    })()
  }, [])

  const loadSession = async (file) => {
    try {
      setStatus('processing'); setProgress(50)
      const { default: JSZip } = await import('jszip')
      const zip = await JSZip.loadAsync(file)

      const binF = zip.file('mesh_sequence.bin')
      if (binF) {
        const buf = await binF.async('arraybuffer')
        const data = parseBin(buf)
        setSceneData(data)
        setEmotionTags(data.emotionTags || [])
        if (binUrl) URL.revokeObjectURL(binUrl)
        setBinUrl(URL.createObjectURL(new Blob([buf], { type: 'application/octet-stream' })))
      }

      const lpF = zip.file('liveportrait_output.mp4') || zip.file('liveportrait.mp4')
      if (lpF) {
        if (lpVideoUrl) URL.revokeObjectURL(lpVideoUrl)
        setLpVideoUrl(URL.createObjectURL(await lpF.async('blob')))
      }

      const anF = zip.file('analysis.json')
      if (anF) {
        try { setEvaluationResult(JSON.parse(await anF.async('string'))) } catch {}
      } else {
        setEvaluationResult(null)
      }

      const pick = (re) => zip.file(re)[0]
      const asFile = async (entry, type) =>
        new File([await entry.async('blob')], entry.name.split('/').pop(), { type })
      const tF = pick(/^inputs\/teacher\.(mp4|mov|webm|png|jpe?g)$/i)
      const sF = pick(/^inputs\/student\.(mp4|mov|webm)$/i)
      const pF = pick(/^inputs\/portrait\.(png|jpe?g|webp)$/i)
      if (tF) handleTeacherFile(await asFile(tF, /\.(png|jpe?g)$/i.test(tF.name) ? 'image/png' : 'video/mp4'))
      if (sF) handleStudentFile(await asFile(sF, 'video/mp4'))
      if (pF) setSourceFile(await asFile(pF, 'image/png'))

      frameRef.current = 0; setFrame(0)
      setStatus('done'); setProgress(100); setIsPlaying(false)
    } catch (err) {
      alert('Failed to load session: ' + err.message)
      setStatus('idle')
    }
  }

  const topbarDot = () => {
    if (status === 'processing') return 'processing'
    if (status === 'done' && sceneData?.isMock) return 'mock'
    if (status === 'done') return 'ready'
    if (status === 'error') return 'mock'
    return hasApi ? 'ready' : 'mock'
  }

  const topbarLabel = () => {
    if (status === 'processing') return stageName || 'Processing...'
    if (status === 'error') return '⚠ Error'
    if (status === 'done' && sceneData?.isMock) return 'Mock data'
    if (status === 'done') return 'Live data'
    return hasApi ? 'Connected' : 'Mock mode'
  }

  return (
    <div className="app">
      <header className="topbar">
        <span className="topbar-logo">LiveMesh</span>

        <div className="topbar-divider" />

        <button
          className="topbar-run-btn"
          onClick={handleProcess}
          disabled={status === 'processing' || (!filesReady && hasApi)}
        >
          {status === 'processing'
            ? <span className="topbar-spin">◌</span>
            : <span style={{ fontSize: 10 }}>▶</span>}
          Run
        </button>
        <button
          className="topbar-action-btn"
          onClick={() => setParamsOpen(true)}
          title="Analysis settings (segment formation and assessment)"
        >⚙</button>

        {status !== 'idle' && (
          <div className="topbar-progress-group">
            <div className="topbar-progress-track">
              <div
                className="topbar-progress-fill"
                style={{
                  width: `${progress}%`,
                  background: status === 'error'
                    ? 'linear-gradient(90deg,#ef4444,#f87171)'
                    : undefined,
                }}
              />
            </div>
            <span className="topbar-pct">{progress}%</span>
            <div className="topbar-eye-wrap">
              <button
                className={`topbar-eye-btn${showStageBubble ? ' active' : ''}`}
                title="Show stages"
                onClick={() => setShowStageBubble(b => !b)}
              >
                ◉
              </button>
              {showStageBubble && (
                <div className="stage-bubble">
                  <div className="stage-bubble-title">Pipeline stages</div>
                  {STAGES.map((s, i) => {
                    const done   = status === 'done' || i < activeStage
                    const active = status === 'processing' && i === activeStage
                    return (
                      <div key={s.key} className={`stage-item${done ? ' done' : ''}${active ? ' active' : ''}`}>
                        <div className="stage-dot" />
                        {s.label}
                        {done   && <span className="stage-badge done">✓</span>}
                        {active && <span className="stage-badge active">running</span>}
                      </div>
                    )
                  })}
                </div>
              )}
            </div>
          </div>
        )}

        <div className="topbar-divider" />

        <div className={`topbar-file-group${sourceFile ? ' is-set' : ''}`}
             title={sourceFile ? `Portrait: ${sourceFile.name}`
                               : 'Optional — a frame from the student video is used if none is uploaded'}>
          <span className="topbar-file-label">
            <span className="topbar-file-icon">👤</span> Portrait
            {sourceFile && <span className="topbar-file-check">✓</span>}
          </span>
          <label className="topbar-action-btn" title="Upload portrait image">
            <span>↑</span>
            <input type="file" accept="image/jpeg,image/png,image/webp" style={{ display: 'none' }}
                   onChange={handleSourceFile} />
          </label>
          {sourceFile && (
            <button className="topbar-action-btn" title="Remove portrait" onClick={() => setSourceFile(null)}>✕</button>
          )}
        </div>

        <div className="topbar-divider" />

        <div className="topbar-file-group">
          <span className="topbar-file-label">
            <span className="topbar-file-icon">⬡</span> Mesh bin
          </span>
          <label className="topbar-action-btn" title="Upload .bin file">
            <span>↑</span>
            <input type="file" accept=".bin" style={{ display: 'none' }} onChange={handleBinLoad} />
          </label>
          {binUrl && (
            <a href={binUrl} download="mesh_sequence.bin" className="topbar-action-btn" title="Download .bin">↓</a>
          )}
        </div>

        <div className="topbar-divider" />

        <div className="topbar-file-group">
          <span className="topbar-file-label">
            <span className="topbar-file-icon">▶</span> LP video
          </span>
          <label className="topbar-action-btn" title="Upload LP video">
            <span>↑</span>
            <input type="file" accept="video/*" style={{ display: 'none' }} onChange={handleLpVideoLoad} />
          </label>
          {lpVideoUrl && (
            <a href={lpVideoUrl} download="liveportrait_output.mp4" className="topbar-action-btn" title="Download LP video">↓</a>
          )}
        </div>

        <div className="topbar-divider" />

        <div className="topbar-file-group">
          <span className="topbar-file-label">
            <span className="topbar-file-icon">📊</span> Analysis
          </span>
          <label className="topbar-action-btn" title="Upload analysis .json">
            <span>↑</span>
            <input type="file" accept=".json,application/json" style={{ display: 'none' }} onChange={handleAnalysisLoad} />
          </label>
          {evaluationResult && !evaluationResult.error && (
            <button className="topbar-action-btn" title="Download analysis .json" onClick={downloadAnalysis}>↓</button>
          )}
        </div>

        <div className="topbar-divider" />

        <div className="topbar-file-group">
          <span className="topbar-file-label">
            <span className="topbar-file-icon">🗄</span> Session
          </span>
          <label className="topbar-action-btn" title="Load session (.zip)">
            <span>↑</span>
            <input type="file" accept=".zip" style={{ display: 'none' }} onChange={handleSessionLoad} />
          </label>
          {sceneData && (
            <button className="topbar-action-btn" title="Save session (.zip)" onClick={saveSession}>↓</button>
          )}
        </div>

        <div className="topbar-spacer" />

        <div className="topbar-status">
          <span className={`dot ${topbarDot()}`} />
          <span>{topbarLabel()}</span>
        </div>
      </header>

      <div className="workspace">
        <div className="workspace-top">

          <div className="inputs-col" style={{ width: inputW }}>
            <MediaPanel
              label="Teacher Video"
              icon="🎬"
              hint="Teacher performance"
              accept="video/mp4,video/webm,video/mov,image/jpeg,image/png,image/webp"
              onFile={handleTeacherFile}
              videoRef={teacherVideoRef}
              mediaUrl={drivingVideoUrl}
              isImage={drivingIsImage}
              muted={teacherMuted}
              onToggleMute={() => setTeacherMuted(m => !m)}
            />
            <MediaPanel
              label="Student Video"
              icon="🎓"
              hint="Student performance"
              accept="video/mp4,video/webm,video/mov"
              onFile={handleStudentUpload}
              videoRef={studentVideoRef}
              mediaUrl={studentVideoUrl}
              isImage={false}
              muted={studentMuted}
              onToggleMute={() => setStudentMuted(m => !m)}
              collapsed={studentHidden}
              onToggleCollapsed={() => setStudentHidden(h => !h)}
            >
              <VideoTransport videoRef={studentVideoRef} mediaUrl={studentVideoUrl} />
            </MediaPanel>
          </div>

          <div className="col-resize-handle" onMouseDown={onResizeStart} title="Drag to resize" />

          <div className="outputs-col">
            <div className="pip-stage">
              {[
                { key: '3d', label: '3D Output' },
                { key: 'lp', label: '2D Output' },
              ].map(({ key, label }) => {
                const isMain = pipMain === key
                return (
                  <div key={key} className={`pip-slot ${isMain ? 'main' : 'mini'}`}>
                    {key === '3d' ? (
                      sceneData ? (
                        <>
                          <Viewer3D scene={sceneData} frame={frame} wireframe={wireframe} />
                          {isMain && (
                            <>
                              <EmotionOverlay tags={emotionTags} tracks={emotionTracks} frame={frame} fps={sceneData.fps} />
                              <div className="viewer-badge">
                                Frame <span>{frame + 1}</span> / <span>{sceneData.numFrames}</span>
                                {sceneData.isMock && <>&nbsp;·&nbsp;<span className="viewer-badge-mock">mock</span></>}
                              </div>
                              <div className="viewer-hint">Drag to orbit · Scroll to zoom</div>
                            </>
                          )}
                        </>
                      ) : (
                        <div className="viewer-overlay">
                          <div className="viewer-placeholder-icon">💠</div>
                          <div className="viewer-placeholder-text">
                            {status === 'processing'
                              ? (stageName || 'Processing...')
                              : 'Upload the videos and press Run to view the 3D model'}
                          </div>
                        </div>
                      )
                    ) : (
                      lpVideoUrl ? (
                        <video ref={lpVideoRef} src={lpVideoUrl} playsInline preload="auto" className="media-fill" />
                      ) : (
                        <div className="viewer-overlay">
                          <div className="viewer-placeholder-icon">🎭</div>
                          <div className="viewer-placeholder-text">The LivePortrait video appears here</div>
                        </div>
                      )
                    )}
                    {isMain
                      ? <span className="pip-tag">{label}</span>
                      : (
                        <button className="pip-hit" onClick={() => setPipMain(key)} title={`Show ${label} large`}>
                          <span className="pip-hit-label">{label}</span>
                          <span className="pip-swap-chip">⇄</span>
                        </button>
                      )}
                  </div>
                )
              })}

              <ScoreWidget
                result={evaluationResult}
                pending={evalPending}
                open={evalOpen}
                onOpen={() => setEvalOpen(true)}
              />
            </div>
            {evalOpen && evaluationResult && (
              <aside className="eval-side">
                <EvaluationPanel
                  result={evaluationResult}
                  jobId={currentJobId}
                  onSeekToSegment={handleSeekToSegment}
                  onClose={() => setEvalOpen(false)}
                  onOpenSettings={() => setParamsOpen(true)}
                />
              </aside>
            )}
          </div>
        </div>

        <div className="controls-wrap">
          <Controls
            isPlaying={isPlaying}
            onPlayPause={() => setIsPlaying(p => !p)}
            frame={frame}
            numFrames={tlFrames ?? 0}
            fps={tlFps ?? 25}
            onSeek={handleSeek}
            speed={speed}
            onSpeedChange={setSpeed}
            wireframe={wireframe}
            onWireframeToggle={() => setWireframe(w => !w)}
            onReset={resetPlayer}
          />
        </div>
      </div>

      {paramsOpen && (
        <ParamsPanel
          params={analysisParams}
          onChange={setAnalysisParams}
          onClose={() => setParamsOpen(false)}
          onRescore={hasApi && currentJobId && evaluationResult ? rescoreJob : null}
          rescoreBusy={rescoreBusy}
        />
      )}
    </div>
  )
}
