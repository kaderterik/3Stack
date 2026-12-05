import { useThree } from '@react-three/fiber'
import { useEffect, useLayoutEffect, useMemo } from 'react'
import { MeshBasicMaterial, MeshStandardMaterial } from 'three'
import { createMorphAdapter } from '../../adapters/deformationAdapter'
import type { HeadModel } from '../../types/reconstruction'
import type { MorphBindings, NoseParameter, NoseParameters, ViewMode } from '../../types/simulation'
import { useHeadScene } from './useHeadScene'

export type StudioAppearance = {
  mode: ViewMode
  lighting: 'studio' | 'soft'
  values: NoseParameters
  bindings?: MorphBindings
  onTargets: (supported: NoseParameter[]) => void
}

export function StudioHeadMesh({ model, appearance, onReady }: {
  model: HeadModel
  appearance: StudioAppearance
  onReady: () => void
}) {
  const { mode, values, bindings, onTargets } = appearance
  const { root, meshes, center, scale } = useHeadScene(model.url, true, model.simulation?.coordinates)
  const invalidate = useThree((state) => state.invalidate)
  const adapter = useMemo(() => createMorphAdapter(root, bindings), [root, bindings])
  const materials = useMemo(() => ({
    original: meshes.map((mesh) => mesh.material),
    mesh: new MeshStandardMaterial({ color: '#b7bdc9', roughness: 0.85, metalness: 0 }),
    wireframe: new MeshBasicMaterial({ color: '#57d4d3', wireframe: true }),
  }), [meshes])

  useEffect(() => {
    onTargets(adapter.supported)
    onReady()
  }, [adapter, onTargets, onReady])

  useLayoutEffect(() => {
    adapter.apply(values)
    invalidate()
  }, [adapter, values, invalidate])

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
