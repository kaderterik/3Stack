import {
  BufferGeometry, DirectionalLight, GridHelper, Group, HemisphereLight,
  Matrix4, Mesh, Scene, type Object3D,
} from 'three'
import { clone } from 'three/addons/utils/SkeletonUtils.js'
import { createMorphAdapter } from '../adapters/deformationAdapter'
import { createRelativeNoseAdapter } from '../adapters/relativeNoseAdapter'
import { getHeadFrame, headOrientation } from '../components/three/headFraming'
import type { ComparisonAlignment } from '../types/comparison'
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
  }
}

export type PreparedComparison = ReturnType<typeof prepareComparisonModels>

export function createComparisonStage(model: Object3D) {
  const scene = new Scene()
  const fill = new HemisphereLight('#e3edff', '#66534d', 1.32)
  const key = new DirectionalLight('#ffede3', 2.05)
  key.position.set(-3.5, 5, 5)
  const rim = new DirectionalLight('#e3e9ff', 0.52)
  rim.position.set(3, 1, -4)
  scene.add(model, fill, key, rim)

  const grid = new GridHelper(22, 28, '#566177', '#4c566b')
  grid.position.y = -1.56
  grid.material.transparent = true
  grid.material.opacity = 0.58
  scene.add(grid)

  return {
    scene,
    dispose() {
      grid.geometry.dispose()
      grid.material.dispose()
    },
  }
}

export function calibratedScale(data: ComparisonData) {
  if (data.editKind === 'relative') return undefined
  const scale = data.originalModel.simulation?.deformation?.millimetersPerUnit ?? data.configuration?.millimetersPerUnit
  return scale !== undefined && Number.isFinite(scale) && scale > 0 ? scale : undefined
}
