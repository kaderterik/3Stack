import { Line } from '@react-three/drei'
import { Vector3 } from 'three'

type Point = [number, number, number]

function ellipse(point: (angle: number) => Point) {
  return Array.from({ length: 65 }, (_, index) => point(index / 64 * Math.PI * 2))
}

const rings = [
  ellipse((a) => [1.46 * Math.cos(a), -0.19 * Math.sin(a), 1.44 * Math.sin(a)]),
  ellipse((a) => [1.42 * Math.cos(a), 1.44 * Math.sin(a), 0]),
  ellipse((a) => [0, 1.44 * Math.sin(a), 1.42 * Math.cos(a)]),
]
const origin = new Vector3()
const directions = [
  { vector: new Vector3(1, 0, 0), color: '#fb4551', length: 1.83 },
  { vector: new Vector3(0, 1, 0), color: '#3ac66b', length: 1.85 },
  { vector: new Vector3(0, 0, 1), color: '#3b8eff', length: 1.73 },
]

export function OrbitGuides() {
  return (
    <>
      {rings.map((points, index) => <Line key={index} points={points} color="#adb3c5" transparent opacity={0.72} lineWidth={0.85} />)}
      <Line points={[[0, 0, 0], [0, -1.78, 0]]} color="#d29c42" transparent opacity={0.68} lineWidth={1} />
      {directions.map(({ vector, color, length }) => (
        <arrowHelper key={color} args={[vector, origin, length, color, 0.14, 0.1]} />
      ))}
    </>
  )
}
