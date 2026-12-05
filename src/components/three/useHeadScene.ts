import { useGLTF } from '@react-three/drei'
import { useMemo } from 'react'
import { Group, Mesh } from 'three'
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
    clone.traverse((object) => { if (object instanceof Mesh) meshes.push(object) })

    if (!meshes.length) throw new Error('The model has no meshes.')
    const frame = getHeadFrame(root, studio ? 2.55 : 2.63, studio ? coordinates : undefined)
    return { root, meshes, ...frame }
  }, [scene, studio, coordinates])
}
