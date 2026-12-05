export async function zipFiles(files: Record<string, Blob>) {
  const { default: JSZip } = await import('jszip')
  const zip = new JSZip()
  for (const [name, blob] of Object.entries(files)) {
    if (!blob.size) throw new Error(`${name} hazırlanamadı.`)
    zip.file(name, blob)
  }
  return zip.generateAsync({ type: 'blob', compression: 'STORE' })
}
