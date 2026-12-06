import { useGLTF } from '@react-three/drei'
import { useMemo } from 'react'
import { Group, Mesh, MeshStandardMaterial } from 'three'
import { clone as cloneSkinnedScene } from 'three/addons/utils/SkeletonUtils.js'
import type { ModelCoordinates } from '../../types/simulation'
import { getHeadFrame, headOrientation } from './headFraming'

export function useHeadScene(url: string, studio = false, coordinates?: ModelCoordinates) {
  const { scene } = useGLTF(url, false, true)

  return useMemo(() => {
    const clone = studio ? cloneSkinnedScene(scene) : scene.clone(true)
    const root = new Group()
    if (studio && coordinates) root.quaternion.copy(headOrientation(coordinates))
    root.add(clone)
    const meshes: Mesh[] = []
    clone.traverse((object) => {
      if (!(object instanceof Mesh)) return
      meshes.push(object)
      const material = object.material
      // GLB preserves the cutout threshold. Multisample edge coverage is a viewer setting.
      if (object.userData.role === 'avatar-hair' && material instanceof MeshStandardMaterial
        && material.alphaTest > 0 && !material.alphaToCoverage) {
        material.alphaToCoverage = true
        material.needsUpdate = true
      }
    })

    if (!meshes.length) throw new Error('The model has no meshes.')
    const frame = getHeadFrame(root, studio ? 2.55 : 2.63, studio ? coordinates : undefined)
    return { root, meshes, ...frame }
  }, [scene, studio, coordinates])
}
