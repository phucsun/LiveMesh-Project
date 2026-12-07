import { stabilizeFrames } from './stabilizeFrames'


const HAIR_STATS = {
  short:    [ 0.005439, -0.006356, 1.908200, 0.185200],
  emma:     [-0.002956,  0.004127, 1.927700, 0.206300],
  longhair: [ 0.001982,  0.001455, 1.888700, 0.220300],
  cate:     [-0.005756,  0.000272, 1.896500, 0.223800],
}
const HAIR_Y_CAL  = 0.08
const HAIR_SC_CAL = 0.05

function computeHairStyles(f0v, nv) {
  const order = Array.from({ length: nv }, (_, i) => i)
  order.sort((a, b) => f0v[b * 3 + 1] - f0v[a * 3 + 1])
  const topN = Math.max(1, Math.floor(nv * 0.05))
  let sx = 0, sz = 0, maxY = -Infinity
  for (let k = 0; k < topN; k++) {
    const i3 = order[k] * 3
    sx += f0v[i3]; sz += f0v[i3 + 2]
    if (f0v[i3 + 1] > maxY) maxY = f0v[i3 + 1]
  }
  const meanX = sx / topN, meanZ = sz / topN, highY = maxY

  let wHead = 0.185
  if (nv > 3039) {
    const dx = f0v[3039*3] - f0v[806*3]
    const dy = f0v[3039*3+1] - f0v[806*3+1]
    const dz = f0v[3039*3+2] - f0v[806*3+2]
    wHead = Math.sqrt(dx*dx + dy*dy + dz*dz)
  }

  return Object.entries(HAIR_STATS).map(([name, [mx_h, mz_h, hy_h, w_h]]) => {
    const sc = (w_h > 0 ? wHead / w_h : 1.0) + HAIR_SC_CAL
    return {
      name,
      translation: [meanX - mx_h, highY - hy_h + HAIR_Y_CAL, meanZ - mz_h],
      scale: [sc, sc, sc],
    }
  })
}
const EMO_MAGIC = 'EMOJTAGS'

export function parseBin(arrayBuffer) {
  const view = new DataView(arrayBuffer)
  let offset = 0

  let contentLength = arrayBuffer.byteLength
  let emotionTags = []
  if (arrayBuffer.byteLength >= 12) {
    const tail = new TextDecoder().decode(new Uint8Array(arrayBuffer, arrayBuffer.byteLength - 8, 8))
    if (tail === EMO_MAGIC) {
      const lenPos   = arrayBuffer.byteLength - 12
      const emoLen   = view.getUint32(lenPos, true)
      const jsonStart = lenPos - emoLen
      if (jsonStart >= 0) {
        try {
          const json = new TextDecoder().decode(new Uint8Array(arrayBuffer, jsonStart, emoLen))
          emotionTags = JSON.parse(json)
          contentLength = jsonStart
        } catch {                                }
      }
    }
  }

  const numFrames   = view.getUint32(offset, true);  offset += 4
  const numVertices = view.getUint32(offset, true);  offset += 4
  const numFaces    = view.getUint32(offset, true);  offset += 4
  const fps         = view.getFloat32(offset, true); offset += 4

  const faces = new Uint32Array(arrayBuffer, offset, numFaces * 3)
  offset += numFaces * 3 * 4

  const vertsPerFrame = numVertices * 3
  const frames = []
  for (let i = 0; i < numFrames; i++) {
    frames.push(new Float32Array(arrayBuffer, offset + i * vertsPerFrame * 4, vertsPerFrame))
  }
  offset += numFrames * vertsPerFrame * 4

  let uvs = null
  let texImageUrl = null

  if (offset + 4 <= contentLength) {
    const hasTex = view.getUint32(offset, true); offset += 4
    if (hasTex === 1) {
      const uvByteLen = numVertices * 2 * 4
      if (offset + uvByteLen + 4 <= contentLength) {
        uvs = new Float32Array(arrayBuffer.slice(offset, offset + uvByteLen))
        offset += uvByteLen

        const texSize = view.getUint32(offset, true); offset += 4
        if (texSize > 0 && offset + texSize <= contentLength) {
          const texData = new Uint8Array(arrayBuffer, offset, texSize)
          const isPng = texData[0] === 0x89 && texData[1] === 0x50
          const mime  = isPng ? 'image/png' : 'image/jpeg'
          texImageUrl = URL.createObjectURL(new Blob([texData], { type: mime }))
          offset += texSize
        }
      }
    }
  }

  let hairStyles = null
  if (offset + 4 <= contentLength) {
    const hasHair = view.getUint32(offset, true); offset += 4
    if (hasHair === 1 && offset + 4 <= contentLength) {
      const numStyles = view.getUint32(offset, true); offset += 4
      hairStyles = []
      for (let i = 0; i < numStyles; i++) {
        const nameLen = view.getUint32(offset, true); offset += 4
        const nameBytes = new Uint8Array(arrayBuffer, offset, nameLen); offset += nameLen
        const name = new TextDecoder().decode(nameBytes)
        const tx = view.getFloat32(offset, true); offset += 4
        const ty = view.getFloat32(offset, true); offset += 4
        const tz = view.getFloat32(offset, true); offset += 4
        const sx = view.getFloat32(offset, true); offset += 4
        const sy = view.getFloat32(offset, true); offset += 4
        const sz = view.getFloat32(offset, true); offset += 4
        hairStyles.push({ name, translation: [tx, ty, tz], scale: [sx, sy, sz] })
      }
    }
  }

  if (!hairStyles) {
    hairStyles = computeHairStyles(frames[0], numVertices)
  }

  let teeth = null
  if (offset + 4 <= contentLength) {
    const hasTeeth = view.getUint32(offset, true); offset += 4
    if (hasTeeth === 1 && offset + 4 <= contentLength) {
      const faceCount = view.getUint32(offset, true); offset += 4
      if (faceCount > 0 && faceCount < numFaces) teeth = { faceCount }
    }
  }

  let mouth = null
  if (offset + 4 <= contentLength) {
    const hasMouth = view.getUint32(offset, true); offset += 4
    if (hasMouth === 1 && offset + 30 * 4 <= contentLength) {
      const upperIdx = [], lowerIdx = []
      for (let i = 0; i < 15; i++) { upperIdx.push(view.getUint32(offset, true)); offset += 4 }
      for (let i = 0; i < 15; i++) { lowerIdx.push(view.getUint32(offset, true)); offset += 4 }
      mouth = { upperIdx, lowerIdx }
    }
  }

  return { fps, numFrames, numVertices, faces, frames: stabilizeFrames(frames), rawFrames: frames, uvs, texImageUrl, hairStyles, teeth, mouth, emotionTags, isMock: false }
}

export function appendEmotionTrailer(arrayBuffer, tags) {
  if (!tags || !tags.length) return arrayBuffer
  const jsonBytes = new TextEncoder().encode(JSON.stringify(tags))
  const magic     = new TextEncoder().encode(EMO_MAGIC)
  const out = new Uint8Array(arrayBuffer.byteLength + jsonBytes.length + 4 + magic.length)
  out.set(new Uint8Array(arrayBuffer), 0)
  let p = arrayBuffer.byteLength
  out.set(jsonBytes, p); p += jsonBytes.length
  new DataView(out.buffer).setUint32(p, jsonBytes.length, true); p += 4
  out.set(magic, p)
  return out.buffer
}

export function mergeSceneChunks(chunks) {
  if (!chunks.length) return null
  const first = chunks[0]
  for (const chunk of chunks) {
    if (chunk.numVertices !== first.numVertices || chunk.faces.length !== first.faces.length) {
      throw new Error('3D chunk topology mismatch')
    }
    if (Math.abs(chunk.fps - first.fps) > 0.01) throw new Error('3D chunk FPS mismatch')
  }
  const rawFrames = chunks.flatMap(chunk => chunk.rawFrames || chunk.frames)
  const frames = stabilizeFrames(rawFrames)
  return {
    ...first,
    frames,
    rawFrames,
    numFrames: frames.length,
    emotionTags: chunks.flatMap((chunk, index) => {
      const offset = chunks.slice(0, index).reduce((n, c) => n + c.numFrames / c.fps, 0)
      return (chunk.emotionTags || []).map(tag => ({
        ...tag,
        start: tag.start != null ? tag.start + Math.round(offset * chunk.fps) : tag.start,
        end: tag.end != null ? tag.end + Math.round(offset * chunk.fps) : tag.end,
        start_sec: tag.start_sec != null ? tag.start_sec + offset : tag.start_sec,
        end_sec: tag.end_sec != null ? tag.end_sec + offset : tag.end_sec,
        apex_sec: tag.apex_sec != null ? tag.apex_sec + offset : tag.apex_sec,
      }))
    }),
  }
}

export function mergeBinChunks(buffers) {
  if (!buffers.length) return null
  const info = buffers.map(buffer => {
    const view = new DataView(buffer)
    const numFrames = view.getUint32(0, true)
    const numVertices = view.getUint32(4, true)
    const numFaces = view.getUint32(8, true)
    const fps = view.getFloat32(12, true)
    const faceBytes = numFaces * 3 * 4
    const frameBytes = numFrames * numVertices * 3 * 4
    return { buffer, numFrames, numVertices, numFaces, fps, faceBytes, frameBytes,
             framesAt: 16 + faceBytes, suffixAt: 16 + faceBytes + frameBytes }
  })
  const first = info[0]
  for (const item of info) {
    if (item.numVertices !== first.numVertices || item.numFaces !== first.numFaces ||
        Math.abs(item.fps - first.fps) > 0.01) throw new Error('Cannot merge incompatible BIN chunks')
  }
  const totalFrames = info.reduce((n, item) => n + item.numFrames, 0)
  const suffix = new Uint8Array(first.buffer, first.suffixAt)
  const totalFrameBytes = info.reduce((n, item) => n + item.frameBytes, 0)
  const out = new Uint8Array(16 + first.faceBytes + totalFrameBytes + suffix.byteLength)
  const outView = new DataView(out.buffer)
  outView.setUint32(0, totalFrames, true)
  outView.setUint32(4, first.numVertices, true)
  outView.setUint32(8, first.numFaces, true)
  outView.setFloat32(12, first.fps, true)
  out.set(new Uint8Array(first.buffer, 16, first.faceBytes), 16)
  let offset = 16 + first.faceBytes
  for (const item of info) {
    out.set(new Uint8Array(item.buffer, item.framesAt, item.frameBytes), offset)
    offset += item.frameBytes
  }
  out.set(suffix, offset)
  return out.buffer
}

export function loadBinFromFile(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload  = (e) => { try { resolve(parseBin(e.target.result)) } catch (err) { reject(err) } }
    reader.onerror = reject
    reader.readAsArrayBuffer(file)
  })
}
