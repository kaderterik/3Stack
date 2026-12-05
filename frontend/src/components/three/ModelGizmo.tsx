import { GizmoHelper, GizmoViewcube } from '@react-three/drei'

export function ModelGizmo() {
  return (
    <GizmoHelper alignment="top-right" margin={[60, 145]}>
      <group scale={0.53}>
        <GizmoViewcube color="#687183" hoverColor="#159c99" strokeColor="#aab2c4" textColor="#f3f4f6" faces={['', '', '', '', '', '']} />
      </group>
    </GizmoHelper>
  )
}
