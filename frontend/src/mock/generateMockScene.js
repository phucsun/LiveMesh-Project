const FPS = 25
const NUM_FRAMES = 90

function buildBaseHead() {
  const widthSegs = 24
  const heightSegs = 18
  const radiusX = 0.45
  const radiusY = 0.58
  const radiusZ = 0.48

  const positions = []
  const normals = []
  const indices = []

  for (let j = 0; j <= heightSegs; j++) {
    const v = j / heightSegs
    const phi = v * Math.PI

    for (let i = 0; i <= widthSegs; i++) {
      const u = i / widthSegs
      const theta = u * 2 * Math.PI

      const x = -radiusX * Math.sin(phi) * Math.cos(theta)
      const y = radiusY * Math.cos(phi)
      const z = radiusZ * Math.sin(phi) * Math.sin(theta)

      positions.push(x, y, z)

      const nx = x / radiusX / radiusX
      const ny = y / radiusY / radiusY
      const nz = z / radiusZ / radiusZ
      const len = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1
      normals.push(nx / len, ny / len, nz / len)
    }
  }

  for (let j = 0; j < heightSegs; j++) {
    for (let i = 0; i < widthSegs; i++) {
      const a = j * (widthSegs + 1) + i
      const b = a + widthSegs + 1
      const c = a + 1
      const d = b + 1
      if (j !== 0) indices.push(a, b, c)
      if (j !== heightSegs - 1) indices.push(b, d, c)
    }
  }

  return { positions, normals, indices, widthSegs, heightSegs }
}

function classifyVertices(positions, heightSegs) {
  const result = []
  const n = positions.length / 3
  for (let i = 0; i < n; i++) {
    const y = positions[i * 3 + 1]
    const x = positions[i * 3]
    const z = positions[i * 3 + 2]

    if (y < -0.28) {
      result.push('jaw')
    } else if (y > 0.38 && Math.abs(x) < 0.25) {
      result.push('brow')
    } else if (Math.abs(x) > 0.32 && y > -0.1 && y < 0.25) {
      result.push('cheek')
    } else {
      result.push('neutral')
    }
  }
  return result
}

function easeInOut(t) {
  return t < 0.5 ? 2 * t * t : -1 + (4 - 2 * t) * t
}

function generateFrames(basePositions, classes, numFrames) {
  const frames = []
  const n = basePositions.length / 3

  for (let f = 0; f < numFrames; f++) {
    const t = f / numFrames
    const vertices = new Float32Array(basePositions.length)

    const jaw1 = Math.sin(t * Math.PI * 14) * 0.5 + 0.5
    const jaw2 = Math.sin(t * Math.PI * 6 + 1.2) * 0.5 + 0.5
    const jawOpen = Math.max(0, jaw1 * jaw2) * 0.055

    const nod = Math.sin(t * Math.PI * 3) * 0.012

    const turn = Math.sin(t * Math.PI * 1.5) * 0.008

    const browRaise = Math.max(0, Math.sin(t * Math.PI * 5)) * 0.018

    for (let i = 0; i < n; i++) {
      const bx = basePositions[i * 3]
      const by = basePositions[i * 3 + 1]
      const bz = basePositions[i * 3 + 2]

      let dx = 0, dy = 0, dz = 0

      const cls = classes[i]

      if (cls === 'jaw') {
        const jawWeight = Math.max(0, (-0.28 - by) / 0.3 + 1)
        dy -= jawOpen * jawWeight * jawWeight
        dz += jawOpen * jawWeight * 0.4
      }

      if (cls === 'brow') {
        dy += browRaise
      }

      if (cls === 'cheek') {
        dx += Math.sign(bx) * jawOpen * 0.15
      }

      dy += nod
      dx += turn

      vertices[i * 3] = bx + dx
      vertices[i * 3 + 1] = by + dy
      vertices[i * 3 + 2] = bz + dz
    }

    frames.push(vertices)
  }
  return frames
}

let _cached = null

export function getMockScene() {
  if (_cached) return _cached

  const { positions, normals, indices, widthSegs, heightSegs } = buildBaseHead()
  const classes = classifyVertices(positions, heightSegs)
  const basePositions = new Float32Array(positions)
  const frames = generateFrames(positions, classes, NUM_FRAMES)

  _cached = {
    fps: FPS,
    numFrames: NUM_FRAMES,
    faces: new Uint32Array(indices),
    normals: new Float32Array(normals),
    frames,
    isMock: true,
  }
  return _cached
}
