import {
  BufferAttribute, BufferGeometry, Color, DirectionalLight, GridHelper, Group, HemisphereLight,
  LineBasicMaterial, LineSegments, Matrix4, Mesh, MeshStandardMaterial, Scene, Vector3,
  type Material, type Object3D,
} from 'three'
import { clone } from 'three/addons/utils/SkeletonUtils.js'
import { createMorphAdapter } from '../adapters/deformationAdapter'
import { createRelativeNoseAdapter } from '../adapters/relativeNoseAdapter'
import { getHeadFrame, headOrientation } from '../components/three/headFraming'
import type { ComparisonAlignment, ComparisonMeasurements, SurfaceDifference } from '../types/comparison'
import type { ComparisonData } from '../types/simulation'
import { appliedChanges } from './appliedChanges'

export const comparisonBackground = '#1c2538'

export function prepareComparisonModels(original: Object3D, edited: Object3D, data: ComparisonData, alignment?: ComparisonAlignment) {
  const originalAsset = clone(original)
  const editedAsset = clone(edited)
  const deformation = data.configuration ?? data.editedModel.simulation?.deformation
  let relativeGeometry: BufferGeometry | undefined
  if (data.editKind === 'morph') {
    const changes = appliedChanges(data)
    const method = deformation?.method
    const adapter = createMorphAdapter(editedAsset, method?.kind === 'morph' ? method.bindings : undefined)
    if (changes.some(({ key }) => !adapter.supported.includes(key))) {
      throw new Error('Uygulanan morph target eşlemeleri modelde bulunamadı.')
    }
    const saved: { influences: number[]; original: number[] }[] = []
    editedAsset.traverse((node) => {
      if (node instanceof Mesh && node.morphTargetInfluences) {
        saved.push({ influences: node.morphTargetInfluences, original: [...node.morphTargetInfluences] })
      }
    })
    adapter.apply(data.parameters)
    if (changes.length && !saved.some(({ influences, original }) => influences.some((value, index) => value !== original[index]))) {
      throw new Error('Morph ayarları model ağırlıklarını değiştirmedi.')
    }
  } else if (data.editKind === 'relative') {
    const relative = deformation?.method.kind === 'relative' ? createRelativeNoseAdapter(editedAsset, deformation.method.landmarks) : undefined
    if (!relative) throw new Error('Göreli burun geometrisi oluşturulamadı.')
    const factor = relative.apply(data.parameters)
    if (!factor || (data.relativeFactor !== undefined && data.relativeFactor !== factor)) {
      relative.geometry.dispose()
      throw new Error('Göreli burun düzenlemesi karşılaştırmada doğrulanamadı.')
    }
    relative.mesh.geometry = relative.geometry
    relative.mesh.userData = { ...relative.mesh.userData, relativeNoseEdit: { parameters: data.parameters, appliedWeightScale: factor } }
    relativeGeometry = relative.geometry
  }

  for (const model of [originalAsset, editedAsset]) {
    if (!model.getObjectsByProperty('isMesh', true).length) throw new Error('3D modelde görünür geometri bulunamadı.')
  }

  const coordinates = data.originalModel.simulation?.coordinates
  const orientation = headOrientation(coordinates)
  const orientedBefore = new Group()
  orientedBefore.quaternion.copy(orientation)
  orientedBefore.add(clone(originalAsset))
  const frame = getHeadFrame(orientedBefore, 2.98, coordinates)

  const matrix = new Matrix4()
  const values = alignment?.editedToOriginal
  const validTransform = values === undefined || (values.length === 16 && values.every(Number.isFinite)
    && Math.abs(matrix.fromArray(values).determinant()) > 1e-10
    && Math.abs(values[3]) < 1e-8 && Math.abs(values[7]) < 1e-8
    && Math.abs(values[11]) < 1e-8 && Math.abs(values[15] - 1) < 1e-8)
  const verified = alignment?.verified === true && validTransform
  const aligned = data.editKind !== 'remote' || verified

  const orientedAfter = new Group()
  orientedAfter.quaternion.copy(orientation)
  const registration = new Group()
  registration.matrixAutoUpdate = false
  if (data.editKind === 'remote' && verified && values) registration.matrix.copy(matrix)
  registration.add(clone(editedAsset))
  orientedAfter.add(registration)

  function inFrame(object: Object3D) {
    const position = new Group()
    position.position.copy(frame.center)
    position.add(object)
    const scaled = new Group()
    scaled.scale.setScalar(frame.scale)
    scaled.add(position)
    return scaled
  }

  return {
    before: inFrame(orientedBefore),
    after: inFrame(orientedAfter),
    originalAsset,
    editedAsset,
    aligned,
    dispose() { relativeGeometry?.dispose() },
    toDisplay: (point: readonly [number, number, number]) =>
      new Vector3(...point).applyQuaternion(orientation).add(frame.center).multiplyScalar(frame.scale),
  }
}

export type PreparedComparison = ReturnType<typeof prepareComparisonModels>

export function createComparisonStage(model: Object3D, withGrid = true) {
  const scene = new Scene()
  const fill = new HemisphereLight('#e3edff', '#66534d', 1.32)
  const key = new DirectionalLight('#ffede3', 2.05)
  key.position.set(-3.5, 5, 5)
  const rim = new DirectionalLight('#e3e9ff', 0.52)
  rim.position.set(3, 1, -4)
  scene.add(model, fill, key, rim)

  const grid = withGrid ? new GridHelper(22, 28, '#566177', '#4c566b') : undefined
  if (grid) {
    grid.position.y = -1.56
    grid.material.transparent = true
    grid.material.opacity = 0.58
    scene.add(grid)
  }

  return {
    scene,
    dispose() {
      grid?.geometry.dispose()
      grid?.material.dispose()
    },
  }
}

export function createOverlayStage(model: Object3D) {
  const instance = clone(model)
  const materials: Material[] = []
  instance.traverse((node) => {
    if (!(node instanceof Mesh)) return
    const makeTransparent = (source: Material) => {
      const material = source.clone()
      material.transparent = true
      material.depthWrite = false
      materials.push(material)
      return material
    }
    node.material = Array.isArray(node.material) ? node.material.map(makeTransparent) : makeTransparent(node.material)
  })
  const stage = createComparisonStage(instance, false)
  return {
    ...stage,
    setOpacity(value: number) { materials.forEach((material) => { material.opacity = value }) },
    dispose() { stage.dispose(); materials.forEach((material) => material.dispose()) },
  }
}

export function createDifferenceStage(model: Object3D, difference?: SurfaceDifference) {
  if (!difference?.verified || !difference.meshes.length) return null
  const instance = clone(model)
  const mappings = difference.meshes.map(({ mesh, values }) => {
    const targets = instance.getObjectsByProperty('name', mesh).filter((node): node is Mesh => node instanceof Mesh)
    return { target: targets.length === 1 ? targets[0] : undefined, values }
  })
  if (new Set(mappings.map(({ target }) => target)).size !== mappings.length
    || mappings.some(({ target, values }) => !target || values.length !== target.geometry.attributes.position?.count || !values.every(Number.isFinite))) return null

  let range = 0
  for (const { values } of mappings) for (const value of values) range = Math.max(range, Math.abs(value))
  const negative = new Color('#2972e9')
  const neutral = new Color('#b9c2d0')
  const positive = new Color('#ee584d')
  const neutralMaterial = new MeshStandardMaterial({ color: neutral, roughness: 0.86 })
  const mappedMaterial = new MeshStandardMaterial({ vertexColors: true, roughness: 0.86 })
  const geometries: BufferGeometry[] = []
  const distances = new Map(mappings.map(({ target, values }) => [target, values]))
  instance.traverse((node) => {
    if (!(node instanceof Mesh)) return
    const values = distances.get(node)
    if (!values) {
      node.material = neutralMaterial
      return
    }
    const geometry = node.geometry.clone()
    const colors = new Float32Array(values.length * 3)
    const color = new Color()
    values.forEach((value, index) => {
      color.copy(neutral).lerp(value < 0 ? negative : positive, range ? Math.abs(value) / range : 0)
      color.toArray(colors, index * 3)
    })
    geometry.setAttribute('color', new BufferAttribute(colors, 3))
    node.geometry = geometry
    node.material = mappedMaterial
    geometries.push(geometry)
  })
  const stage = createComparisonStage(instance)
  return {
    ...stage,
    range,
    dispose() {
      stage.dispose()
      geometries.forEach((geometry) => geometry.dispose())
      neutralMaterial.dispose()
      mappedMaterial.dispose()
    },
  }
}

export function calibratedScale(data: ComparisonData) {
  if (data.editKind === 'relative') return undefined
  const scale = data.originalModel.simulation?.deformation?.millimetersPerUnit ?? data.configuration?.millimetersPerUnit
  return scale !== undefined && Number.isFinite(scale) && scale > 0 ? scale : undefined
}

export function validMeasurements(measurements: ComparisonMeasurements | undefined, scale?: number) {
  if (!measurements?.verified || !scale) return []
  return measurements.lines.filter(({ start, end }) =>
    start.length === 3 && end.length === 3 && start.every(Number.isFinite) && end.every(Number.isFinite))
}

export function createMeasurementLines(models: PreparedComparison, measurements: ReturnType<typeof validMeasurements>, view: 'before' | 'after') {
  const points = measurements.filter((line) => !line.view || line.view === view)
    .flatMap(({ start, end }) => [models.toDisplay(start), models.toDisplay(end)])
  const geometry = new BufferGeometry().setFromPoints(points)
  const material = new LineBasicMaterial({ color: '#5fefd4', depthTest: false })
  const mesh = new LineSegments(geometry, material)
  mesh.renderOrder = 10
  return { mesh, dispose() { mesh.removeFromParent(); geometry.dispose(); material.dispose() } }
}
