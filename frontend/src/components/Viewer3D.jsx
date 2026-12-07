import { useEffect, useRef } from 'react'
import * as THREE from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'

const TEETH_FRONT_FILL = 0.84
const TEETH_BEHIND_LIP = 0.18
const JAW_MAX_OPEN     = 0.55
const TEETH_GUM_TUCK   = 0.075
const LOWER_ARCH_TUCK  = 0.115
const UPPER_DENTAL_LIFT = 0.003
const LOWER_DENTAL_LIFT = 0.002

const TEETH_TINT     = 0xfff6e8
const TEETH_EMISSIVE = 0x989085
const GUM_EMISSIVE   = 0x4a4a4a

function vCentroid(f32, ids) {
  let x = 0, y = 0, z = 0
  for (let k = 0; k < ids.length; k++) {
    const i3 = ids[k] * 3
    x += f32[i3]; y += f32[i3+1]; z += f32[i3+2]
  }
  const n = ids.length || 1
  return new THREE.Vector3(x/n, y/n, z/n)
}

function triadBasis(a, l, r) {
  const x = new THREE.Vector3().subVectors(r, l).normalize()
  const mid = new THREE.Vector3().addVectors(l, r).multiplyScalar(0.5)
  const u = new THREE.Vector3().subVectors(a, mid)
  const z = new THREE.Vector3().crossVectors(x, u).normalize()
  const y = new THREE.Vector3().crossVectors(z, x)
  return new THREE.Matrix4().makeBasis(x, y, z)
}

function rigidMotion(B0T, c0, Bn, cn) {
  const M = new THREE.Matrix4().multiplyMatrices(Bn, B0T)
  const rc0 = c0.clone().applyMatrix4(M)
  M.setPosition(cn.x - rc0.x, cn.y - rc0.y, cn.z - rc0.z)
  return M
}

const EYE_RECESS = 0.30

function findEyeballs(f0, uvs, nv) {
  if (!uvs) return null
  const xs = []
  for (let i = 0; i < nv; i++) xs.push(f0[i * 3])
  xs.sort((a, b) => a - b)
  const xMid = xs[nv >> 1]
  const sides = [[], []]
  for (let i = 0; i < nv; i++) {
    const u = uvs[i * 2], v = uvs[i * 2 + 1]
    if (v > 0.78 && (u < 0.2 || u > 0.8)) sides[f0[i * 3] > xMid ? 0 : 1].push(i)
  }
  const med = (arr) => { const s = [...arr].sort((a, b) => a - b); return s[s.length >> 1] }
  const eyes = sides.map(ids => {
    if (ids.length < 50) return null
    const c = [0, 1, 2].map(k => med(ids.map(i => f0[i * 3 + k])))
    const dist = ids.map(i => Math.hypot(f0[i*3] - c[0], f0[i*3+1] - c[1], f0[i*3+2] - c[2]))
    const lim = 1.5 * med(dist)
    const kept = ids.filter((_, j) => dist[j] < lim)
    const cc = vCentroid(f0, kept)
    let r = 0
    for (const i of kept) r += Math.hypot(f0[i*3] - cc.x, f0[i*3+1] - cc.y, f0[i*3+2] - cc.z)
    return { ids: Int32Array.from(kept), radius: r / kept.length }
  })
  if (!eyes[0] || !eyes[1]) return null

  const eyeSet = new Set([...eyes[0].ids, ...eyes[1].ids])
  const order = Array.from({ length: nv }, (_, i) => i).filter(i => !eyeSet.has(i))
  order.sort((a, b) => f0[b * 3 + 1] - f0[a * 3 + 1])
  const crown = Int32Array.from(order.slice(0, Math.max(3, Math.floor(nv * 0.05))))

  const out = { eyes, crown, sign: 1 }
  const all = Int32Array.from({ length: nv }, (_, i) => i)
  const fwd0 = headForward(f0, out)
  const mid = vCentroid(f0, eyes[0].ids).add(vCentroid(f0, eyes[1].ids)).multiplyScalar(0.5)
  if (fwd0.dot(mid.sub(vCentroid(f0, all))) < 0) out.sign = -1
  return out
}

function headForward(pos, eb) {
  const l = vCentroid(pos, eb.eyes[0].ids), r = vCentroid(pos, eb.eyes[1].ids)
  const x = new THREE.Vector3().subVectors(r, l)
  const up = vCentroid(pos, eb.crown).sub(l.clone().add(r).multiplyScalar(0.5))
  return new THREE.Vector3().crossVectors(x, up).normalize().multiplyScalar(eb.sign || 1)
}

function recessEyeballs(pos, eb) {
  if (!eb) return
  const f = headForward(pos, eb)
  for (const e of eb.eyes) {
    const d = EYE_RECESS * e.radius
    const dx = f.x * d, dy = f.y * d, dz = f.z * d
    for (let k = 0; k < e.ids.length; k++) {
      const i3 = e.ids[k] * 3
      pos[i3] -= dx; pos[i3 + 1] -= dy; pos[i3 + 2] -= dz
    }
  }
}

class SimpleOrbit {
  constructor(camera, domElement) {
    this.camera = camera
    this.el = domElement
    this.spherical = { theta: 0.3, phi: Math.PI / 2.2, radius: 2.2 }
    this._dragging = false
    this._last = { x: 0, y: 0 }
    this._onDown = this._onDown.bind(this)
    this._onMove = this._onMove.bind(this)
    this._onUp   = this._onUp.bind(this)
    this._onWheel = this._onWheel.bind(this)
    domElement.addEventListener('mousedown', this._onDown)
    window.addEventListener('mousemove', this._onMove)
    window.addEventListener('mouseup',   this._onUp)
    domElement.addEventListener('wheel', this._onWheel, { passive: true })
    this.update()
  }
  _onDown(e) { this._dragging = true; this._last = { x: e.clientX, y: e.clientY } }
  _onMove(e) {
    if (!this._dragging) return
    const dx = e.clientX - this._last.x
    const dy = e.clientY - this._last.y
    this._last = { x: e.clientX, y: e.clientY }
    this.spherical.theta -= dx * 0.008
    this.spherical.phi = Math.max(0.1, Math.min(Math.PI - 0.1, this.spherical.phi + dy * 0.008))
    this.update()
  }
  _onUp()  { this._dragging = false }
  _onWheel(e) {
    this.spherical.radius = Math.max(1.0, Math.min(5.0, this.spherical.radius + e.deltaY * 0.003))
    this.update()
  }
  update() {
    const { theta, phi, radius } = this.spherical
    this.camera.position.set(
      radius * Math.sin(phi) * Math.sin(theta),
      radius * Math.cos(phi),
      radius * Math.sin(phi) * Math.cos(theta)
    )
    this.camera.lookAt(0, 0, 0)
  }
  dispose() {
    this.el.removeEventListener('mousedown', this._onDown)
    window.removeEventListener('mousemove', this._onMove)
    window.removeEventListener('mouseup',   this._onUp)
    this.el.removeEventListener('wheel', this._onWheel)
  }
}

function parseHairObj(text) {
  const positions = []
  const indices   = []
  const lines = text.split('\n')
  for (let i = 0; i < lines.length; i++) {
    const t = lines[i]
    if (t.charCodeAt(0) === 118) {
      if (t.charCodeAt(1) === 32) {
        const s = t.split(' ')
        positions.push(parseFloat(s[1]), parseFloat(s[2]), parseFloat(s[3]))
      }
    } else if (t.charCodeAt(0) === 102) {
      const parts = t.split(' ')
      const vi = []
      for (let j = 1; j < parts.length; j++) {
        const p = parts[j]
        if (!p) continue
        const slash = p.indexOf('/')
        vi.push((slash < 0 ? parseInt(p) : parseInt(p.slice(0, slash))) - 1)
      }
      for (let j = 1; j < vi.length - 1; j++) {
        indices.push(vi[0], vi[j], vi[j + 1])
      }
    }
  }
  return { positions: new Float32Array(positions), indices: new Uint32Array(indices) }
}

function applyHairTransform(hairMesh, alignment, faceScale, faceCenterWorld) {
  const [tx, ty, tz] = alignment.translation
  const sc = alignment.scale[0]
  const worldSc = sc * faceScale
  hairMesh.scale.setScalar(worldSc)
  const px = tx * worldSc + faceCenterWorld[0]
  const py = ty * worldSc + faceCenterWorld[1]
  const pz = tz * worldSc + faceCenterWorld[2]
  hairMesh.position.set(px, py, pz)
  return [px, py, pz]
}

export default function Viewer3D({ scene: sceneData, frame, wireframe, hairStyle, hairColor }) {
  const mountRef = useRef()
  const threeRef = useRef({})

  const sceneRef    = useRef(sceneData)
  const frameRef    = useRef(frame)
  const hairStyleRef = useRef(hairStyle)
  const hairColorRef = useRef(hairColor)
  sceneRef.current     = sceneData
  frameRef.current     = frame
  hairStyleRef.current = hairStyle
  hairColorRef.current = hairColor

  useEffect(() => {
    const el = mountRef.current
    if (!el) return

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true })
    renderer.setPixelRatio(window.devicePixelRatio)
    renderer.setSize(el.clientWidth, el.clientHeight)
    renderer.outputColorSpace = THREE.SRGBColorSpace
    renderer.setClearColor(0xe9eef5, 1)
    el.appendChild(renderer.domElement)

    const camera = new THREE.PerspectiveCamera(38, el.clientWidth / el.clientHeight, 0.01, 100)
    const orbit  = new SimpleOrbit(camera, renderer.domElement)

    const threeScene = new THREE.Scene()
    threeScene.add(new THREE.AmbientLight(0xffffff, 0.7))

    const dirLight = new THREE.DirectionalLight(0xffffff, 0.65)
    dirLight.position.set(0.6, 1.8, 1.2)
    threeScene.add(dirLight)
    const fillLight = new THREE.DirectionalLight(0xffffff, 0.2)
    fillLight.position.set(-1, 0.5, -0.5)
    threeScene.add(fillLight)

    const material     = new THREE.MeshBasicMaterial({ color: 0xd4a882, side: THREE.DoubleSide })
    material.toneMapped = false
    const wireMaterial = new THREE.MeshBasicMaterial({ color: 0x8b85ff, wireframe: true })
    const mesh = new THREE.Mesh(new THREE.BufferGeometry(), material)
    threeScene.add(mesh)

    const hairMaterial = new THREE.MeshStandardMaterial({
      color: 0x111111,
      roughness: 0.4,
      metalness: 0.0,
      side: THREE.FrontSide,
    })
    const hairMesh = new THREE.Mesh(new THREE.BufferGeometry(), hairMaterial)
    hairMesh.visible = false
    threeScene.add(hairMesh)

    const scalpCap = new THREE.Mesh(new THREE.BufferGeometry(), hairMaterial)
    scalpCap.visible = false
    scalpCap.frustumCulled = false
    mesh.add(scalpCap)

    const teethMaterial = new THREE.MeshStandardMaterial({
      color: 0xfbf7ee,
      emissive: 0xb8b2a4,
      roughness: 0.65,
      metalness: 0.0,
      side: THREE.DoubleSide,
    })
    const teethMesh = new THREE.Mesh(new THREE.BufferGeometry(), teethMaterial)
    teethMesh.visible = false
    teethMesh.frustumCulled = false
    mesh.add(teethMesh)

    const dentalMaterial = new THREE.MeshStandardMaterial({
      color: 0xf6f1e6, emissive: 0x534f47, roughness: 0.32, metalness: 0.0,
      side: THREE.DoubleSide,
    })
    const mouthMaterial = new THREE.MeshStandardMaterial({
      color: 0xa96d63, emissive: 0x2a1210, roughness: 0.75, metalness: 0.0,
      side: THREE.DoubleSide,
    })
    const dentalUpper = new THREE.Mesh(new THREE.BufferGeometry(), dentalMaterial)
    const dentalLower = new THREE.Mesh(new THREE.BufferGeometry(), dentalMaterial)
    const mouthUpper  = new THREE.Mesh(new THREE.BufferGeometry(), mouthMaterial)
    const mouthLower  = new THREE.Mesh(new THREE.BufferGeometry(), mouthMaterial)
    dentalUpper.add(mouthUpper)
    dentalLower.add(mouthLower)
    for (const m of [dentalUpper, dentalLower]) {
      m.visible = false; m.frustumCulled = false; m.matrixAutoUpdate = false
      mesh.add(m)
    }
    for (const m of [mouthUpper, mouthLower]) m.frustumCulled = false


    new GLTFLoader().load('/teeth/dental.glb?v=20261018-anatomical-split', (gltf) => {
      const part = {}
      gltf.scene.updateMatrixWorld(true)
      gltf.scene.traverse((o) => {
        if (!o.isMesh) return
        o.geometry.applyMatrix4(o.matrixWorld)
        part[o.name] = o
      })
      const tu = part.teeth_upper, tl = part.teeth_lower
      const gu = part.gums_upper,  gl = part.gums_lower
      if (!tu || !tl || !gu || !gl) {
        console.warn('dental.glb is missing a piece:', Object.keys(part))
        return
      }
      dentalUpper.geometry = tu.geometry; dentalLower.geometry = tl.geometry
      mouthUpper.geometry  = gu.geometry; mouthLower.geometry  = gl.geometry
      threeRef.current.dentalBase = {
        upperTeeth: Float32Array.from(tu.geometry.attributes.position.array),
        lowerTeeth: Float32Array.from(tl.geometry.attributes.position.array),
        upperGums: Float32Array.from(gu.geometry.attributes.position.array),
        lowerGums: Float32Array.from(gl.geometry.attributes.position.array),
      }
      for (const [dst, src, isTooth] of [[dentalUpper, tu, true], [dentalLower, tl, true],
                                         [mouthUpper, gu, false], [mouthLower, gl, false]]) {
        const m = src.material
        m.side = THREE.DoubleSide
        m.emissiveMap = m.map
        m.emissive = new THREE.Color(isTooth ? TEETH_EMISSIVE : GUM_EMISSIVE)
        if (isTooth) m.color = new THREE.Color(TEETH_TINT)
        m.needsUpdate = true
        dst.material = m
      }
      threeRef.current.dentalMaterial = tu.material
      threeRef.current.mouthMaterial  = gu.material

      const p = tu.geometry.attributes.position.array
      let zMin = Infinity, zMax = -Infinity
      for (let i = 2; i < p.length; i += 3) {
        if (p[i] < zMin) zMin = p[i]
        if (p[i] > zMax) zMax = p[i]
      }
      const zCut = zMax - 0.3 * (zMax - zMin)
      let xMin = Infinity, xMax = -Infinity
      for (let i = 0; i < p.length; i += 3) {
        if (p[i+2] >= zCut) { if (p[i] < xMin) xMin = p[i]; if (p[i] > xMax) xMax = p[i] }
      }
      const q = gu.geometry.attributes.position.array
      let gyMin = Infinity
      for (let i = 0; i < q.length; i += 3) {
        if (q[i+2] >= zCut && q[i+1] < gyMin) gyMin = q[i+1]
      }
      threeRef.current.dentalFrontW = Math.max(1e-4, xMax - xMin)
      threeRef.current.dentalDepth = Math.max(1e-4, zMax - zMin)
      const lp = tl.geometry.attributes.position.array
      let lzMin = Infinity, lzMax = -Infinity
      for (let i = 2; i < lp.length; i += 3) {
        lzMin = Math.min(lzMin, lp[i]); lzMax = Math.max(lzMax, lp[i])
      }
      const lzCut = lzMax - 0.3 * (lzMax - lzMin)
      let lxMin = Infinity, lxMax = -Infinity
      for (let i = 0; i < lp.length; i += 3) {
        if (lp[i+2] >= lzCut) { lxMin = Math.min(lxMin, lp[i]); lxMax = Math.max(lxMax, lp[i]) }
      }
      threeRef.current.dentalLowerFrontW = Math.max(1e-4, lxMax - lxMin)
      threeRef.current.dentalLowerDepth = Math.max(1e-4, lzMax - lzMin)
      threeRef.current.dentalFrontZ = zMax
      threeRef.current.gumUpperMinY = gyMin
      const metrics = [threeRef.current.dentalFrontW, threeRef.current.dentalLowerFrontW,
        threeRef.current.dentalDepth, threeRef.current.dentalLowerDepth,
        threeRef.current.dentalFrontZ, threeRef.current.gumUpperMinY]
      if (!metrics.every(Number.isFinite)) {
        console.error('Invalid dental asset metrics; disabling dental rig', metrics)
        return
      }
      threeRef.current.dentalReady = true
    }, undefined, (err) => console.warn('dental.glb load failed:', err))

    const axisHelper = new THREE.AxesHelper(0.15)
    axisHelper.position.set(-0.55, -0.65, 0)
    threeScene.add(axisHelper)

    threeRef.current = {
      mesh, material, wireMaterial,
      hairMesh, hairMaterial,
      scalpCap,
      teethMesh, teethMaterial,
      dentalUpper, dentalLower, mouthUpper, mouthLower,
      dentalMaterial, mouthMaterial,
      dentalReady: false, dentalPlaced: false, dental: null,
      dentalBase: null,
      dentalFrontW: 1, dentalLowerFrontW: 1,
      dentalDepth: 1, dentalLowerDepth: 1, dentalFrontZ: 0, gumUpperMinY: 0,
      faceScale: 1,
      faceCenterWorld: [0, 0, 0],
    }

    let activeScene = null
    let activeFrame = -1

    const placeDental = (sd) => {
      const st = threeRef.current
      if (!sd.mouth || !st.dentalReady) return false
      const f0 = sd.frames[0]
      const nv = f0.length / 3
      const upIds = sd.mouth.upperIdx, loIds = sd.mouth.lowerIdx
      const allIds = upIds.concat(loIds)

      const order = Array.from({ length: nv }, (_, i) => i).sort((a, b) => f0[b*3+1] - f0[a*3+1])
      const crown = order.slice(0, Math.max(3, Math.floor(nv * 0.05)))
      const skull = order.slice(0, Math.max(3, Math.floor(nv * 0.20)))
      const band  = order.slice(Math.floor(nv * 0.25), Math.floor(nv * 0.55))
      const bandX = band.slice().sort((a, b) => f0[a*3] - f0[b*3])
      const k = Math.max(3, Math.floor(bandX.length * 0.05))
      const earL = bandX.slice(0, k), earR = bandX.slice(-k)

      const headFrame = (fv) => {
        const R = triadBasis(vCentroid(fv, crown), vCentroid(fv, earL), vCentroid(fv, earR))
        return { R, Rt: R.clone().transpose(), O: vCentroid(fv, skull) }
      }
      const h0 = headFrame(f0)
      const localAt = (fv, i, h) =>
        new THREE.Vector3(fv[i*3], fv[i*3+1], fv[i*3+2]).sub(h.O).applyMatrix4(h.Rt)

      const widths = [], upperWidths = [], lowerWidths = []
      const upperDepths = [], lowerDepths = []
      const step = Math.max(1, Math.floor(sd.frames.length / 40))
      for (let f = 0; f < sd.frames.length; f += step) {
        const fv = sd.frames[f]
        const h = f === 0 ? h0 : headFrame(fv)
        let xm = Infinity, xM = -Infinity
        for (const i of allIds) {
          const x = localAt(fv, i, h).x
          if (x < xm) xm = x
          if (x > xM) xM = x
        }
        widths.push(xM - xm)
        const ringSize = (ids) => {
          let lo = Infinity, hi = -Infinity, near = -Infinity, far = Infinity
          for (const i of ids) {
            const p = localAt(fv, i, h)
            lo = Math.min(lo, p.x); hi = Math.max(hi, p.x)
            far = Math.min(far, p.z); near = Math.max(near, p.z)
          }
          return [hi - lo, near - far]
        }
        const [uw, ud] = ringSize(upIds)
        const [lw, ld] = ringSize(loIds)
        upperWidths.push(uw); upperDepths.push(ud)
        lowerWidths.push(lw); lowerDepths.push(ld)
      }
      const median = (values) => {
        values.sort((a, b) => a - b)
        return values[Math.floor(values.length / 2)]
      }
      const w = Math.max(1e-4, median(widths))
      const upperW = Math.max(1e-4, median(upperWidths))
      const lowerW = Math.max(1e-4, median(lowerWidths))
      const upperD = Math.max(1e-4, median(upperDepths))
      const lowerD = Math.max(1e-4, median(lowerDepths))
      if (![w, upperW, lowerW, upperD, lowerD].every(Number.isFinite)) return false

      const mean = (pts) => pts.reduce((a, p) => a.add(p), new THREE.Vector3()).divideScalar(pts.length)
      const upLocal = upIds.map(i => localAt(f0, i, h0))
      const loLocal = loIds.map(i => localAt(f0, i, h0))
      const mouthL = mean(upLocal).add(mean(loLocal)).multiplyScalar(0.5)
      const commonScale = w * TEETH_FRONT_FILL / st.dentalFrontW
      const upperScale = THREE.MathUtils.clamp(
        upperW * TEETH_FRONT_FILL / st.dentalFrontW, commonScale * 0.72, commonScale * 1.28)
      const lowerScale = THREE.MathUtils.clamp(
        lowerW * TEETH_FRONT_FILL / st.dentalLowerFrontW, commonScale * 0.72, commonScale * 1.28)
      const archDepthScale = (lipW, lipD, assetW, assetD, lateralScale) => {
        const aspectCorrection = (lipD / lipW) / (assetD / assetW)
        return lateralScale * THREE.MathUtils.clamp(aspectCorrection, 0.82, 1.22)
      }
      const upperDepthScale = archDepthScale(upperW, upperD, st.dentalFrontW, st.dentalDepth, upperScale)
      const lowerDepthScale = archDepthScale(lowerW, lowerD, st.dentalLowerFrontW, st.dentalLowerDepth, lowerScale)
      if (![upperScale, lowerScale, upperDepthScale, lowerDepthScale].every(
        v => Number.isFinite(v) && v > 1e-6)) return false

      const bendArch = (meshA, meshB, baseA, baseB, lipPoints, worldDepthScale) => {
        if (!baseA || !baseB || lipPoints.length < 3) return
        const zMean = lipPoints.reduce((s, p) => s + p.z, 0) / lipPoints.length
        let txMin = Infinity, txMax = -Infinity
        for (const p of lipPoints) { txMin = Math.min(txMin, p.x); txMax = Math.max(txMax, p.x) }
        const sampleCurve = (u) => {
          const x = txMin + u * (txMax - txMin)
          let sum = 0, weight = 0
          for (const p of lipPoints) {
            const q = Math.max(0, 1 - Math.abs(p.x - x) / Math.max(1e-5, 0.28 * (txMax - txMin)))
            const wq = q * q
            sum += (p.z - zMean) * wq; weight += wq
          }
          return weight > 1e-6 ? sum / weight : 0
        }
        const warp = (mesh, base) => {
          const dst = mesh.geometry.attributes.position.array
          let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity
          for (let i = 0; i < base.length; i += 3) {
            x0 = Math.min(x0, base[i]); x1 = Math.max(x1, base[i])
            z0 = Math.min(z0, base[i+2]); z1 = Math.max(z1, base[i+2])
          }
          const limit = 0.14 * (z1 - z0)
          for (let i = 0; i < base.length; i += 3) {
            const u = THREE.MathUtils.clamp((base[i] - x0) / Math.max(1e-5, x1 - x0), 0, 1)
            const dz = THREE.MathUtils.clamp(sampleCurve(u) / worldDepthScale, -limit, limit)
            dst[i] = base[i]; dst[i+1] = base[i+1]; dst[i+2] = base[i+2] + dz
          }
          mesh.geometry.attributes.position.needsUpdate = true
          mesh.geometry.computeVertexNormals()
        }
        warp(meshA, baseA); warp(meshB, baseB)
      }
      const db = st.dentalBase
      try {
        bendArch(st.dentalUpper, st.mouthUpper, db?.upperTeeth, db?.upperGums, upLocal, upperDepthScale)
        bendArch(st.dentalLower, st.mouthLower, db?.lowerTeeth, db?.lowerGums, loLocal, lowerDepthScale)
      } catch (err) {
        console.error('Adaptive dental bend failed; using rigid arches', err)
      }
      let lipY = Infinity
      for (const p of upLocal) if (p.y < lipY) lipY = p.y
      const basePos = new THREE.Vector3(
        mouthL.x,
        lipY + TEETH_GUM_TUCK * w - upperScale * st.gumUpperMinY + UPPER_DENTAL_LIFT,
        mouthL.z - TEETH_BEHIND_LIP * w - upperDepthScale * st.dentalFrontZ,
      ).applyMatrix4(h0.R).add(h0.O)
      const Mb = new THREE.Matrix4().compose(
        basePos,
        new THREE.Quaternion().setFromRotationMatrix(h0.R),
        new THREE.Vector3(upperScale, upperScale, upperDepthScale),
      )

      const lowerPos = basePos.clone().add(
        new THREE.Vector3(
          0,
          -LOWER_ARCH_TUCK * w + LOWER_DENTAL_LIFT - UPPER_DENTAL_LIFT,
          -0.018 * w,
        ).applyMatrix4(h0.R)
      )
      if (![basePos.x, basePos.y, basePos.z, lowerPos.x, lowerPos.y, lowerPos.z].every(Number.isFinite)) {
        console.error('Invalid dental placement; disabling dental rig')
        return false
      }
      const Mbl = new THREE.Matrix4().compose(
        lowerPos,
        new THREE.Quaternion().setFromRotationMatrix(h0.R),
        new THREE.Vector3(lowerScale, lowerScale, lowerDepthScale),
      )

      const chin = []
      for (let i = 0; i < nv; i++) {
        const p = localAt(f0, i, h0)
        const dx = p.x - mouthL.x, dy = p.y - mouthL.y, dz = p.z - mouthL.z
        if (Math.abs(dx) < 0.9*w && dy < -0.45*w && dy > -1.5*w && dz > -0.9*w) chin.push(i)
      }
      if (chin.length < 10) chin.push(...loIds)

      const pivotOf = (fv, h) => mean([
        mean(earL.map(i => localAt(fv, i, h))),
        mean(earR.map(i => localAt(fv, i, h))),
      ])
      const pivotL = pivotOf(f0, h0)
      const raw = new Float32Array(sd.frames.length)
      const mouthGap = new Float32Array(sd.frames.length)
      const dentalDepth = new Float32Array(sd.frames.length)
      for (let f = 0; f < sd.frames.length; f++) {
        const fv = sd.frames[f]
        const h = f === 0 ? h0 : headFrame(fv)
        const c = mean(chin.map(i => localAt(fv, i, h)))
        const pv = f === 0 ? pivotL : pivotOf(fv, h)
        raw[f] = Math.atan2(c.y - pv.y, c.z - pv.z)
        const up = mean(upIds.map(i => localAt(fv, i, h)))
        const lo = mean(loIds.map(i => localAt(fv, i, h)))
        mouthGap[f] = Math.max(0, up.y - lo.y)
        const mouthZ = 0.5 * (up.z + lo.z)
        dentalDepth[f] = THREE.MathUtils.clamp(mouthZ - mouthL.z, -0.25 * w, 0)
      }
      let fShut = 0
      for (let f = 1; f < mouthGap.length; f++) if (mouthGap[f] < mouthGap[fShut]) fShut = f
      const shut = raw[fShut]
      const gapClosed = mouthGap[fShut]
      const jaw = new Float32Array(raw.length)
      for (let f = 0; f < raw.length; f++) {
        const boneAngle = shut - raw[f]
        const effectiveGap = Math.max(0, mouthGap[f] - gapClosed - 0.035 * w)
        const gapAngle = (effectiveGap / w) * 0.42
        jaw[f] = Math.min(JAW_MAX_OPEN, Math.max(-0.03, Math.max(boneAngle, gapAngle)))
      }
      const jawSmooth = new Float32Array(jaw.length)
      const depthSmooth = new Float32Array(dentalDepth.length)
      for (let f = 0; f < jaw.length; f++) {
        let s = 0, ds = 0, n = 0
        for (let k = -2; k <= 2; k++) {
          const g = f + k
          if (g >= 0 && g < jaw.length) {
            s += jaw[g]; ds += dentalDepth[g]; n++
          }
        }
        jawSmooth[f] = s / n
        depthSmooth[f] = ds / n
      }
      const pivot0 = pivotL.clone().applyMatrix4(h0.R).add(h0.O)
      const axis0  = new THREE.Vector3().setFromMatrixColumn(h0.R, 0).normalize()

      st.dental = {
        Mb, Mbl, crown, earL, earR, skull,
        B0uT: triadBasis(vCentroid(f0, crown), vCentroid(f0, earL), vCentroid(f0, earR)).transpose(),
        c0u: vCentroid(f0, skull),
        jaw: jawSmooth, depth: depthSmooth, pivot0, axis0,
      }
      st.dentalUpper.matrix.copy(Mb)
      st.dentalLower.matrix.copy(Mbl)
      st.dentalUpper.visible = true
      st.dentalLower.visible = true
      st.dentalPlaced = true
      return true
    }

    const updateDental = (verts, fi) => {
      const st = threeRef.current, d = st.dental
      if (!d || !st.dentalPlaced) return
      const Bu = triadBasis(vCentroid(verts, d.crown), vCentroid(verts, d.earL), vCentroid(verts, d.earR))
      const Mu = rigidMotion(d.B0uT, d.c0u, Bu, vCentroid(verts, d.skull))
      st.dentalUpper.matrix.multiplyMatrices(Mu, d.Mb)
      const depth = d.depth[Math.min(Math.max(fi | 0, 0), d.depth.length - 1)] || 0
      const depthShift = new THREE.Vector3().setFromMatrixColumn(Bu, 2).multiplyScalar(depth)
      const shiftedUpper = new THREE.Vector3().setFromMatrixPosition(st.dentalUpper.matrix).add(depthShift)
      st.dentalUpper.matrix.setPosition(shiftedUpper)
      const a = d.jaw[Math.min(Math.max(fi | 0, 0), d.jaw.length - 1)] || 0
      const p = d.pivot0
      const H = new THREE.Matrix4().makeTranslation(p.x, p.y, p.z)
        .multiply(new THREE.Matrix4().makeRotationAxis(d.axis0, a))
        .multiply(new THREE.Matrix4().makeTranslation(-p.x, -p.y, -p.z))
      st.dentalLower.matrix.multiplyMatrices(Mu, H).multiply(d.Mbl)
      const shiftedLower = new THREE.Vector3().setFromMatrixPosition(st.dentalLower.matrix).add(depthShift)
      st.dentalLower.matrix.setPosition(shiftedLower)
    }

    let raf
    const loop = () => {
      const sd = sceneRef.current
      const fi = frameRef.current

      if (sd && sd !== activeScene) {
        const verts   = sd.frames[0]
        const totalF    = sd.faces.length / 3
        const teethFC   = sd.teeth && sd.teeth.faceCount > 0 ? sd.teeth.faceCount : 0
        const faceSplit = (totalF - teethFC) * 3
        const newGeom = new THREE.BufferGeometry()
        newGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(verts), 3))
        newGeom.setIndex(new THREE.BufferAttribute(new Uint32Array(sd.faces.subarray(0, faceSplit)), 1))
        if (sd.uvs) newGeom.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(sd.uvs), 2))
        try {
          threeRef.current.eyeballs = findEyeballs(verts, sd.uvs, sd.numVertices)
          recessEyeballs(newGeom.attributes.position.array, threeRef.current.eyeballs)
        } catch (err) {
          console.warn('Eyeball recess disabled:', err)
          threeRef.current.eyeballs = null
        }
        newGeom.computeVertexNormals()
        newGeom.computeBoundingSphere()

        ;(() => {
          const f0v = verts
          const nv0 = f0v.length / 3
          let yLo = Infinity, yHi = -Infinity
          for (let i = 0; i < nv0; i++) {
            const y = f0v[i*3+1]; if (y < yLo) yLo = y; if (y > yHi) yHi = y
          }
          const vcArr = new Float32Array(nv0 * 3)
          const range = yHi - yLo || 1
          for (let i = 0; i < nv0; i++) {
            const t  = (f0v[i*3+1] - yLo) / range
            const br = 0.92 + t * 0.08
            vcArr[i*3] = br; vcArr[i*3+1] = br; vcArr[i*3+2] = br
          }
          newGeom.setAttribute('color', new THREE.BufferAttribute(vcArr, 3))
          material.vertexColors = true
          material.needsUpdate = true
        })()

        const old = mesh.geometry
        mesh.geometry = newGeom
        mesh.frustumCulled = false
        old.dispose()

        if (sd.texImageUrl) {
          new THREE.TextureLoader().load(sd.texImageUrl, (tex) => {
            tex.flipY = true
            tex.colorSpace = THREE.SRGBColorSpace
            tex.anisotropy = renderer.capabilities.getMaxAnisotropy()
            tex.generateMipmaps = true
            tex.minFilter = THREE.LinearMipmapLinearFilter
            material.map = tex

            try {
              const img = tex.image
              const cv  = document.createElement('canvas')
              cv.width  = img.width
              cv.height = img.height
              const ctx = cv.getContext('2d')
              ctx.drawImage(img, 0, 0)
              const w = img.width, h = img.height
              const pixels = ctx.getImageData(0, 0, w, h).data

              let rSum = 0, gSum = 0, bSum = 0, count = 0
              for (let u = 0.20; u <= 0.80; u += 0.04) {
                for (let v = 0.30; v <= 0.72; v += 0.04) {
                  const px  = Math.round(u * (w - 1))
                  const py  = Math.round((1 - v) * (h - 1))
                  const idx = (py * w + px) * 4
                  const r = pixels[idx], g = pixels[idx+1], b = pixels[idx+2]
                  const lum = 0.299*r + 0.587*g + 0.114*b
                  if (lum > 80 && lum < 215 && r > g && g > b * 0.85 && r > b) {
                    rSum += r; gSum += g; bSum += b; count++
                  }
                }
              }

              const k = 0.8
              if (count > 0) {
                const r = rSum/count/255, g = gSum/count/255, b = bSum/count/255
                material.color.setRGB(r + (1-r)*k, g + (1-g)*k, b + (1-b)*k)
                const mm = threeRef.current.mouthMaterial
                if (mm && !mm.map) {
                  mm.color.setRGB(Math.min(1, r * 1.02), g * 0.62, b * 0.60)
                  mm.emissive.setRGB(r * 0.24, g * 0.11, b * 0.10)
                  mm.needsUpdate = true
                }
              } else {
                material.color.setRGB(1, 1, 1)
              }
            } catch {
              material.color.setRGB(1, 1, 1)
            }

            material.color.setRGB(1, 1, 1)
            material.needsUpdate = true
          })
        } else {
          if (material.map) { material.map.dispose(); material.map = null }
          material.vertexColors = false
          material.color.set(0xd4a882)
          material.needsUpdate = true
        }

        const box    = new THREE.Box3().setFromBufferAttribute(newGeom.attributes.position)
        const center = new THREE.Vector3()
        const size   = new THREE.Vector3()
        box.getCenter(center); box.getSize(size)
        const s = Math.max(size.x, size.y, size.z) > 0 ? 1.5 / Math.max(size.x, size.y, size.z) : 1
        mesh.scale.setScalar(s)
        mesh.position.set(-s * center.x, -s * center.y, -s * center.z)

        const fcw = [-s * center.x, -s * center.y, -s * center.z]
        threeRef.current.faceScale       = s
        threeRef.current.faceCenterWorld = fcw
        threeRef.current.hairBasePos     = null

        const f0v = sd.frames[0]
        const nv  = f0v.length / 3
        const order = Array.from({ length: nv }, (_, i) => i).sort((a, b) => f0v[b*3+1] - f0v[a*3+1])
        const topN = Math.max(1, Math.floor(nv * 0.05))
        const topIdxs = new Int32Array(order.slice(0, topN))
        let f0cx = 0, f0cy = 0, f0cz = 0
        for (let k = 0; k < topN; k++) {
          const i3 = topIdxs[k] * 3
          f0cx += f0v[i3]; f0cy += f0v[i3+1]; f0cz += f0v[i3+2]
        }
        sd._topIdxs  = topIdxs
        sd._f0TopCtr = [f0cx/topN, f0cy/topN, f0cz/topN]

        ;(() => {
          const capTopN = Math.max(1, Math.floor(nv * 0.25))
          const inCap = new Uint8Array(nv)
          for (let k = 0; k < capTopN; k++) inCap[order[k]] = 1

          const capIdx = []
          const faceArr = sd.faces
          for (let t = 0; t < faceArr.length; t += 3) {
            if (inCap[faceArr[t]] && inCap[faceArr[t+1]] && inCap[faceArr[t+2]]) {
              capIdx.push(faceArr[t], faceArr[t+1], faceArr[t+2])
            }
          }

          const capGeom = new THREE.BufferGeometry()
          capGeom.setAttribute('position', newGeom.attributes.position)
          capGeom.setIndex(new THREE.BufferAttribute(new Uint32Array(capIdx), 1))
          capGeom.computeVertexNormals()

          const oldCapGeom = scalpCap.geometry
          scalpCap.geometry = capGeom
          oldCapGeom.dispose()
        })()

        if (threeRef.current.teethMesh) threeRef.current.teethMesh.visible = false

        threeRef.current.dentalPlaced = false
        threeRef.current.dental = null
        threeRef.current.dentalUpper.visible = false
        threeRef.current.dentalLower.visible = false
        try {
          placeDental(sd)
        } catch (err) {
          console.error('Dental placement failed; face rendering continues', err)
          threeRef.current.dentalReady = false
          threeRef.current.dentalUpper.visible = false
          threeRef.current.dentalLower.visible = false
        }

        if (hairMesh.visible && sd.hairStyles) {
          const align = sd.hairStyles.find(h => h.name === hairStyleRef.current)
          if (align) {
            threeRef.current.hairBasePos = applyHairTransform(hairMesh, align, s, fcw)
          }
        }

        activeScene = sd
        activeFrame = 0
      } else if (sd && fi !== activeFrame) {
        const verts = sd.frames[fi]
        const geom  = mesh.geometry
        if (verts && geom.attributes.position) {
          geom.attributes.position.array.set(verts)
          recessEyeballs(geom.attributes.position.array, threeRef.current.eyeballs)
          geom.attributes.position.needsUpdate = true
          activeFrame = fi

          try {
            updateDental(verts, fi)
          } catch (err) {
            console.error('Dental tracking failed; disabling dental rig', err)
            threeRef.current.dentalPlaced = false
            threeRef.current.dentalReady = false
            threeRef.current.dentalUpper.visible = false
            threeRef.current.dentalLower.visible = false
          }

          const { hairBasePos, faceScale: fsc } = threeRef.current
          if (hairMesh.visible && sd._topIdxs && hairBasePos) {
            const topIdxs = sd._topIdxs
            const n = topIdxs.length
            let cx = 0, cy = 0, cz = 0
            for (let k = 0; k < n; k++) {
              const i3 = topIdxs[k] * 3
              cx += verts[i3]; cy += verts[i3+1]; cz += verts[i3+2]
            }
            const f0 = sd._f0TopCtr
            const dx = (cx/n - f0[0]) * fsc
            const dy = (cy/n - f0[1]) * fsc
            const dz = (cz/n - f0[2]) * fsc
            hairMesh.position.set(hairBasePos[0]+dx, hairBasePos[1]+dy, hairBasePos[2]+dz)
          }
        }
      }

      if (activeScene && !threeRef.current.dentalPlaced && threeRef.current.dentalReady) {
        try {
          if (placeDental(activeScene)) activeFrame = -1
        } catch (err) {
          console.error('Deferred dental placement failed; face rendering continues', err)
          threeRef.current.dentalReady = false
          threeRef.current.dentalUpper.visible = false
          threeRef.current.dentalLower.visible = false
        }
      }

      renderer.render(threeScene, camera)
      raf = requestAnimationFrame(loop)
    }
    raf = requestAnimationFrame(loop)

    const onResize = () => {
      const w = el.clientWidth, h = el.clientHeight
      if (w === 0 || h === 0) return
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setSize(w, h)
    }
    window.addEventListener('resize', onResize)

    const ro = new ResizeObserver(onResize)
    ro.observe(el)

    return () => {
      cancelAnimationFrame(raf)
      orbit.dispose()
      window.removeEventListener('resize', onResize)
      ro.disconnect()
      mesh.geometry.dispose()
      hairMesh.geometry.dispose()
      scalpCap.geometry.dispose()
      teethMesh.geometry.dispose()
      dentalUpper.geometry.dispose()
      dentalLower.geometry.dispose()
      mouthUpper.geometry.dispose()
      mouthLower.geometry.dispose()
      if (material.map) material.map.dispose()
      material.dispose()
      wireMaterial.dispose()
      hairMaterial.dispose()
      teethMaterial.dispose()
      dentalMaterial.dispose()
      mouthMaterial.dispose()
      renderer.dispose()
      if (el.contains(renderer.domElement)) el.removeChild(renderer.domElement)
    }
  }, [])

  useEffect(() => {
    const { mesh, material, wireMaterial, hairMesh, hairMaterial, scalpCap, teethMesh, teethMaterial, dentalUpper, dentalLower, mouthUpper, mouthLower, dentalMaterial, mouthMaterial } = threeRef.current
    if (!mesh) return
    mesh.material = wireframe ? wireMaterial : material
    const wireMat = wireframe ? new THREE.MeshBasicMaterial({ color: 0x8b85ff, wireframe: true }) : hairMaterial
    if (hairMesh) hairMesh.material = wireMat
    if (scalpCap) scalpCap.material = wireMat
    if (teethMesh) teethMesh.material = wireframe ? wireMaterial : teethMaterial
    if (dentalUpper) dentalUpper.material = wireframe ? wireMaterial : dentalMaterial
    if (dentalLower) dentalLower.material = wireframe ? wireMaterial : dentalMaterial
    if (mouthUpper) mouthUpper.material = wireframe ? wireMaterial : mouthMaterial
    if (mouthLower) mouthLower.material = wireframe ? wireMaterial : mouthMaterial
  }, [wireframe])

  useEffect(() => {
    const { hairMesh, hairMaterial, scalpCap } = threeRef.current
    if (!hairMesh) return

    const sd = sceneRef.current
    if (!hairStyle || !sd?.hairStyles) {
      hairMesh.visible = false
      if (scalpCap) scalpCap.visible = false
      return
    }

    const alignment = sd.hairStyles.find(h => h.name === hairStyle)
    if (!alignment) {
      hairMesh.visible = false
      if (scalpCap) scalpCap.visible = false
      return
    }

    let cancelled = false
    hairMesh.visible = false

    fetch(`/hair/${hairStyle}.obj`)
      .then(r => {
        if (!r.ok) throw new Error(`Hair OBJ fetch failed: ${r.status}`)
        return r.text()
      })
      .then(text => {
        if (cancelled) return
        const { positions, indices } = parseHairObj(text)
        const geom = new THREE.BufferGeometry()
        geom.setAttribute('position', new THREE.BufferAttribute(positions, 3))
        geom.setIndex(new THREE.BufferAttribute(indices, 1))
        geom.computeVertexNormals()

        const old = hairMesh.geometry
        hairMesh.geometry = geom
        old.dispose()

        hairMesh.material = hairMaterial
        threeRef.current.hairBasePos = applyHairTransform(
          hairMesh, alignment, threeRef.current.faceScale, threeRef.current.faceCenterWorld
        )
        hairMesh.visible = true
        if (threeRef.current.scalpCap) threeRef.current.scalpCap.visible = true
      })
      .catch(err => console.warn('Hair OBJ load failed:', err))

    return () => { cancelled = true }
  }, [hairStyle, sceneData])

  useEffect(() => {
    const { hairMaterial } = threeRef.current
    if (!hairMaterial) return
    hairMaterial.color.set(hairColor || '#111111')
    hairMaterial.needsUpdate = true
  }, [hairColor])

  return <div ref={mountRef} style={{ width: '100%', height: '100%' }} />
}
