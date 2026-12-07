import { useRef, useState, useEffect } from 'react'

function DropCard({ label, accept, icon, hint, onFile, file, previewUrl, readyLabel }) {
  const inputRef = useRef()
  const [dragging, setDragging] = useState(false)

  const handleDrop = (e) => {
    e.preventDefault()
    setDragging(false)
    const f = e.dataTransfer.files[0]
    if (f) onFile(f)
  }

  return (
    <div
      className={`upload-card ${file ? 'filled' : ''} ${dragging ? 'dragover' : ''}`}
      onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
      onClick={() => inputRef.current.click()}
    >
      <input
        ref={inputRef}
        type="file"
        accept={accept}
        style={{ display: 'none' }}
        onChange={(e) => { if (e.target.files[0]) onFile(e.target.files[0]) }}
      />
      {!file ? (
        <>
          <div className="upload-icon">{icon}</div>
          <div className="upload-title">{label}</div>
          <div className="upload-subtitle">{hint}</div>
        </>
      ) : (
        <>
          {previewUrl && (
            <img src={previewUrl} className="upload-preview-img" alt="preview" />
          )}
          <div className="upload-filename">{file.name}</div>
          <div className="upload-subtitle" style={{ color: 'var(--green)' }}>
            {readyLabel || 'Ready'}
          </div>
        </>
      )}
    </div>
  )
}

export default function UploadPanel({ onFilesReady, disabled }) {
  const [sourceFile,   setSourceFile]   = useState(null)
  const [sourcePreview, setSourcePreview] = useState(null)
  const [drivingFile,  setDrivingFile]  = useState(null)
  const [drivingPreview, setDrivingPreview] = useState(null)
  const [studentFile,  setStudentFile]  = useState(null)

  const notify = (src, drv, stu) => {
    if (src && drv) onFilesReady(src, drv, stu || null)
  }

  const handleSource = (f) => {
    setSourceFile(f)
    setSourcePreview(URL.createObjectURL(f))
    notify(f, drivingFile, studentFile)
  }

  const handleDriving = (f) => {
    setDrivingFile(f)
    if (drivingPreview) URL.revokeObjectURL(drivingPreview)
    setDrivingPreview(f.type.startsWith('image/') ? URL.createObjectURL(f) : null)
    notify(sourceFile, f, studentFile)
  }

  const handleStudent = (f) => {
    setStudentFile(f)
    notify(sourceFile, drivingFile, f)
  }

  const clearStudent = (e) => {
    e.stopPropagation()
    setStudentFile(null)
    notify(sourceFile, drivingFile, null)
  }

  useEffect(() => () => { if (drivingPreview) URL.revokeObjectURL(drivingPreview) }, [])

  const drivingIsImage = drivingFile && drivingFile.type.startsWith('image/')
  const drivingReadyLabel = drivingIsImage ? 'Driving image ready (static mesh)' : 'Driving video ready'

  return (
    <>
      <div className="section-label">Source Image</div>
      <DropCard
        label="Drop portrait image"
        accept="image/jpeg,image/png,image/webp"
        icon="🖼️"
        hint="JPG, PNG — single face portrait"
        onFile={handleSource}
        file={sourceFile}
        previewUrl={sourcePreview}
        readyLabel="Source image ready"
      />

      <div className="section-label">Teacher Video / Image</div>
      <DropCard
        label="Drop driving video or image"
        accept="video/mp4,video/webm,video/mov,image/jpeg,image/png,image/webp"
        icon="🎬"
        hint="MP4 — teacher performance  ·  JPG/PNG — static pose"
        onFile={handleDriving}
        file={drivingFile}
        previewUrl={drivingPreview}
        readyLabel={drivingReadyLabel}
      />

      <div className="section-label" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <span>Student Video <span style={{ color: 'var(--text-muted)', fontWeight: 400, fontSize: 10 }}>(optional — enables evaluation)</span></span>
        {studentFile && (
          <button
            onClick={clearStudent}
            style={{ background: 'none', border: 'none', color: 'var(--text-muted)', cursor: 'pointer', fontSize: 11, padding: '0 4px' }}
          >
            ✕ clear
          </button>
        )}
      </div>
      <DropCard
        label="Drop student video"
        accept="video/mp4,video/webm,video/mov"
        icon="🎓"
        hint="MP4 — student performance to evaluate"
        onFile={handleStudent}
        file={studentFile}
        previewUrl={null}
        readyLabel="Student video ready — evaluation enabled"
      />
    </>
  )
}
