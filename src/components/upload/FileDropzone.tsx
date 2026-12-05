import { CloudUpload, RefreshCw, Trash2, Upload, Video } from 'lucide-react'
import { useId, useRef, useState } from 'react'
import type { MediaUpload } from '../../hooks/usePhotoUpload'
import { acceptedFormats } from '../../services/photoService'

type Props = {
  label: string
  upload: MediaUpload
  variant: 'required' | 'profile' | 'video'
}

const uploadIcons = { required: CloudUpload, profile: Upload, video: Video }

export function FileDropzone({ label, upload, variant }: Props) {
  const input = useRef<HTMLInputElement>(null)
  const selectButton = useRef<HTMLButtonElement>(null)
  const errorId = useId()
  const [dragging, setDragging] = useState(false)
  const dragDepth = useRef(0)
  const { file, previewUrl, error, selectFile, removeFile, validating } = upload
  const video = variant === 'video'
  const Icon = uploadIcons[variant]

  return (
    <div className="min-w-0">
      <div
        className={`dropzone dropzone--${variant}${dragging ? ' is-dragging' : ''}`}
        aria-busy={validating}
        onDragEnter={(event) => {
          event.preventDefault()
          if (!event.dataTransfer.types.includes('Files')) return
          dragDepth.current += 1
          setDragging(true)
        }}
        onDragOver={(event) => {
          event.preventDefault()
          event.dataTransfer.dropEffect = 'copy'
        }}
        onDragLeave={() => {
          dragDepth.current = Math.max(dragDepth.current - 1, 0)
          if (!dragDepth.current) setDragging(false)
        }}
        onDrop={(event) => {
          event.preventDefault()
          dragDepth.current = 0
          setDragging(false)
          const dropped = event.dataTransfer.files[0]
          if (dropped) void selectFile(dropped)
        }}
      >
        <input
          ref={input}
          type="file"
          hidden
          accept={acceptedFormats(video ? 'video' : 'photo')}
          aria-label={label}
          onChange={(event) => {
            const selected = event.currentTarget.files?.[0]
            if (selected) void selectFile(selected)
            event.currentTarget.value = ''
          }}
        />
        {previewUrl && variant === 'profile' && (
          <img className="optional-preview" src={previewUrl} alt={`${label} önizlemesi`} />
        )}
        {previewUrl && video && <video className="optional-preview" src={previewUrl} controls preload="metadata" aria-label={label} />}
        {!file && <Icon className="upload-icon" size={variant === 'required' ? 33 : video ? 29 : 25} strokeWidth={1.65} aria-hidden="true" />}
        {file && <span className="dropzone-filename" title={file.name}>{file.name}</span>}
        {!file && !video && <span className="dropzone-prompt">Dosya sürükleyin veya seçin</span>}
        <div className="dropzone-actions flex flex-wrap justify-center">
          <button
            ref={selectButton}
            type="button"
            className="file-button"
            aria-label={`${label} · ${file ? 'Dosyayı Değiştir' : 'Dosya Seç'}`}
            aria-describedby={error ? errorId : undefined}
            onClick={() => input.current?.click()}
          >
            {file ? (
              <>
                <span className="label-full">Değiştir</span>
                <RefreshCw className="label-compact" size={13} aria-hidden="true" />
              </>
            ) : 'Dosya Seç'}
          </button>
          {file && (
            <button
              type="button"
              className="file-button"
              aria-label={`${label} · Dosyayı Kaldır`}
              onClick={() => {
                removeFile()
                selectButton.current?.focus()
              }}
            >
              <span className="label-full">Kaldır</span>
              <Trash2 className="label-compact" size={13} aria-hidden="true" />
            </button>
          )}
        </div>
      </div>
      {error && <p id={errorId} className="upload-error" role="alert">{error}</p>}
    </div>
  )
}
