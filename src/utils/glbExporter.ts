import type { Object3D } from 'three'
import type { HeadModel } from '../types/reconstruction'

const glbType = 'model/gltf-binary'

function validatedGlb(bytes: ArrayBuffer) {
  if (bytes.byteLength < 28) throw new Error('GLB dosyası boş veya eksik.')
  const header = new DataView(bytes)
  if (header.getUint32(0, true) !== 0x46546c67 || header.getUint32(4, true) !== 2 || header.getUint32(8, true) !== bytes.byteLength) {
    throw new Error('Geçerli bir GLB 2.0 dosyası alınamadı.')
  }
  const jsonSize = header.getUint32(12, true)
  if (header.getUint32(16, true) !== 0x4e4f534a || jsonSize < 4 || 20 + jsonSize > bytes.byteLength) {
    throw new Error('GLB model verisi eksik.')
  }
  const gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 20, jsonSize)))
  if (!Array.isArray(gltf.meshes) || !gltf.meshes.length) throw new Error('GLB dosyasında mesh bulunamadı.')
  return new Blob([bytes], { type: glbType })
}

export async function serializeModel(model: Object3D) {
  const { GLTFExporter } = await import('three/addons/exporters/GLTFExporter.js')
  const result = await new GLTFExporter().parseAsync(model, { binary: true, onlyVisible: false })
  if (!(result instanceof ArrayBuffer)) throw new Error('Model GLB biçiminde oluşturulamadı.')
  return validatedGlb(result)
}

export async function downloadSourceModel(source: HeadModel, loaded: Object3D, signal: AbortSignal) {
  const response = await fetch(source.url, { signal })
  if (!response.ok) throw new Error('Model dosyası alınamadı.')
  const bytes = await response.arrayBuffer()
  const header = bytes.byteLength >= 4 ? new DataView(bytes).getUint32(0, true) : 0
  if (header === 0x46546c67 || /\.glb(?:[?#]|$)/i.test(source.url)) return validatedGlb(bytes)
  const json = JSON.parse(new TextDecoder().decode(bytes))
  if (json.asset?.version !== '2.0' || !Array.isArray(json.meshes) || !json.meshes.length) {
    throw new Error('Geçerli bir glTF 2.0 modeli alınamadı.')
  }
  return serializeModel(loaded)
}
