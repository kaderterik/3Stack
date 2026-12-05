import { useThree } from '@react-three/fiber'
import { useEffect, useLayoutEffect, useMemo } from 'react'
import { MeshBasicMaterial, MeshStandardMaterial } from 'three'
import { createMorphAdapter } from '../../adapters/deformationAdapter'
import { createRelativeNoseAdapter } from '../../adapters/relativeNoseAdapter'
import type { HeadModel } from '../../types/reconstruction'
import type { MorphBindings, NoseParameter, NoseParameters, RelativeNoseLandmarks, ViewMode } from '../../types/simulation'
import { useHeadScene } from './useHeadScene'

export type StudioAppearance = {
  mode: ViewMode
  lighting: 'studio' | 'soft'
  values: NoseParameters
  bindings?: MorphBindings
  relativeLandmarks?: RelativeNoseLandmarks
  onLimit?: (factor: number) => void
  onTargets: (supported: NoseParameter[]) => void
}

export function StudioHeadMesh({ model, appearance, onReady }: {
  model: HeadModel
  appearance: StudioAppearance
  onReady: () => void
}) {
  const { mode, values, bindings, relativeLandmarks, onTargets, onLimit } = appearance
  const { root, meshes, center, scale } = useHeadScene(model.url, true, model.simulation?.coordinates)
  const invalidate = useThree((state) => state.invalidate)
  const adapter = useMemo(() => createMorphAdapter(root, bindings), [root, bindings])
  const relative = useMemo(() => relativeLandmarks ? createRelativeNoseAdapter(root, relativeLandmarks) : undefined, [root, relativeLandmarks])
  const materials = useMemo(() => ({
    original: meshes.map((mesh) => mesh.material),
    mesh: new MeshStandardMaterial({ color: '#b7bdc9', roughness: 0.85, metalness: 0 }),
    wireframe: new MeshBasicMaterial({ color: '#57d4d3', wireframe: true }),
  }), [meshes])

  useEffect(() => {
    onTargets(relative?.supported ?? adapter.supported)
    onReady()
  }, [adapter, relative, onTargets, onReady])

  useLayoutEffect(() => {
    if (!relative) return
    relative.mesh.geometry = relative.geometry
    return () => {
      relative.mesh.geometry = relative.source
      relative.geometry.dispose()
    }
  }, [relative])

  useLayoutEffect(() => {
    if (relative) onLimit?.(relative.apply(values))
    else adapter.apply(values)
    invalidate()
  }, [adapter, relative, values, invalidate, onLimit])

  useLayoutEffect(() => {
    meshes.forEach((mesh, index) => {
      mesh.material = mode === 'textured' ? materials.original[index] : materials[mode]
    })
    invalidate()
  }, [invalidate, materials, meshes, mode])

  useEffect(() => () => {
    materials.mesh.dispose()
    materials.wireframe.dispose()
  }, [materials])

  return (
    <group scale={scale}>
      <group position={center}>
        <primitive object={root} dispose={null} />
      </group>
    </group>
  )
}
