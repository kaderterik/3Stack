import { useMemo } from 'react'
import type { FaceLandmark } from '../../types/reconstruction'

const vertexShader = `
  void main() {
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = 8.0;
  }
`

const fragmentShader = `
  void main() {
    float radius = distance(gl_PointCoord, vec2(0.5));
    float core = 1.0 - smoothstep(0.12, 0.23, radius);
    float halo = 0.38 * (1.0 - smoothstep(0.07, 0.49, radius));
    gl_FragColor = vec4(mix(vec3(0.04, 0.93, 0.71), vec3(0.68, 1.0, 0.90), core), max(core, halo));
  }
`

export function FaceLandmarks({ points }: { points: readonly FaceLandmark[] }) {
  const positions = useMemo(() => new Float32Array(points.flatMap((point) => [...point])), [points])

  if (!points.length) return null

  return (
    <points>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[positions, 3]} />
      </bufferGeometry>
      <shaderMaterial vertexShader={vertexShader} fragmentShader={fragmentShader} transparent depthWrite={false} />
    </points>
  )
}
