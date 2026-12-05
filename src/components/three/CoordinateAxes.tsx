import { Line } from '@react-three/drei'
import { Vector3 } from 'three'

type Point = [number, number, number]
const origin = new Vector3()
const axisDirections: { vector: Vector3; color: string; length: number }[] = [
  { vector: new Vector3(1, 0, 0), color: '#f83c55', length: 1.51 },
  { vector: new Vector3(0, 1, 0), color: '#16cf87', length: 1.61 },
  { vector: new Vector3(0, -1, 0), color: '#f83c55', length: 1.52 },
  { vector: new Vector3(0, 0, 1), color: '#5078f6', length: 1.52 },
  { vector: new Vector3(0, 0, -1), color: '#35dfa0', length: 1.58 },
]

function ring(sample: (angle: number) => Point) {
  return Array.from({ length: 65 }, (_, index) => sample(index / 64 * Math.PI * 2))
}

const meridians = Array.from({ length: 9 }, (_, index) => {
  const azimuth = index * Math.PI / 9
  return ring((a) => [1.25 * Math.sin(a) * Math.cos(azimuth), 1.46 * Math.cos(a), 1.18 * Math.sin(a) * Math.sin(azimuth)])
})
const parallels = [-1.16, -0.83, -0.48, 0.48, 0.83, 1.16].map((height) => {
  const radius = Math.sqrt(1 - (height / 1.46) ** 2)
  return ring((a) => [1.25 * radius * Math.cos(a), height, 1.18 * radius * Math.sin(a)])
})
const horizon = ring((angle) => [1.36 * Math.cos(angle), 0, 1.24 * Math.sin(angle)])
const outline = ring((angle) => [1.25 * Math.sin(angle), 1.46 * Math.cos(angle), 0])

export function CoordinateAxes() {
  return (
    <>
      {meridians.map((points, index) => <Line key={index} points={points} color="#23bb9f" transparent opacity={0.19} lineWidth={0.7} />)}
      {parallels.map((points, index) => <Line key={index} points={points} color="#23bb9f" transparent opacity={0.22} lineWidth={0.65} />)}
      <Line points={horizon} color="#03f4d1" transparent opacity={0.85} lineWidth={1} />
      <Line points={outline} color="#46eed0" transparent opacity={0.72} lineWidth={0.9} />
      {axisDirections.map(({ vector, color, length }) => (
        <arrowHelper key={vector.toArray().join(',')} args={[vector, origin, length, color, 0.083, 0.07]} />
      ))}
    </>
  )
}
