import { useEffect, useRef, useState } from 'react'
import { validateMedia } from '../services/photoService'
import type { MediaKind } from '../types/photo'

export function usePhotoUpload(kind: MediaKind) {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<{ file: File; url: string } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [validating, setValidating] = useState(false)
  const selection = useRef(0)

  useEffect(() => () => { selection.current += 1 }, [])

  useEffect(() => {
    if (!file) return
    const url = URL.createObjectURL(file)
    setPreview({ file, url })
    return () => URL.revokeObjectURL(url)
  }, [file])

  async function selectFile(next: File) {
    const current = ++selection.current
    setValidating(true)
    setError(null)

    const issue = await validateMedia(next, kind).catch(() => 'Dosya okunamadı.')
    if (current !== selection.current) return

    if (issue) setError(issue)
    else setFile(next)
    setValidating(false)
  }

  function removeFile() {
    selection.current += 1
    setFile(null)
    setPreview(null)
    setError(null)
    setValidating(false)
  }

  return {
    file,
    previewUrl: preview?.file === file ? preview?.url : undefined,
    error,
    validating,
    selectFile,
    removeFile,
  }
}

export type MediaUpload = ReturnType<typeof usePhotoUpload>
