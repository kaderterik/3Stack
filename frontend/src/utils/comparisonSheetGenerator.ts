import { ACESFilmicToneMapping, PerspectiveCamera, WebGLRenderer } from 'three'
import { clone } from 'three/addons/utils/SkeletonUtils.js'
import { comparisonFov, positionComparisonCamera } from '../hooks/useCameraSync'
import type { ComparisonData } from '../types/simulation'
import { appliedChanges } from './appliedChanges'
import { cameraViews } from './cameraAngles'
import { comparisonBackground, createComparisonStage, type PreparedComparison } from './comparisonScenes'

const imageWidth = 770
const imageHeight = 445
const margin = 38
const gutter = 24
const rowHeight = 496
const imageStart = 186
const width = margin * 2 + imageWidth * 2 + gutter
const font = '"Roboto Variable", Arial, sans-serif'

export async function createComparisonSheet(data: ComparisonData, models: PreparedComparison, date: Date, signal: AbortSignal) {
  await document.fonts.ready
  signal.throwIfAborted()

  const sheet = document.createElement('canvas')
  const footer = imageStart + rowHeight * cameraViews.length + 12
  sheet.width = width
  sheet.height = footer + 207
  const ctx = sheet.getContext('2d')
  if (!ctx) throw new Error('Karşılaştırma paftası oluşturulamadı.')

  const write = (text: string, x: number, y: number, size: number, color: string, weight = 400, maxWidth?: number) => {
    ctx.fillStyle = color
    ctx.font = `${weight} ${size}px ${font}`
    if (maxWidth) ctx.fillText(text, x, y, maxWidth)
    else ctx.fillText(text, x, y)
  }
  ctx.fillStyle = '#0f1425'
  ctx.fillRect(0, 0, sheet.width, sheet.height)
  write('AI-Powered 3D Rhinoplasty Simulation Platform', margin, 62, 40, '#f3f4f6', 650)
  write(`Oturum ${data.patientSessionId ?? data.sessionId} · ${date.toLocaleString('tr-TR')}`, margin, 108, 25, '#bac4d7', 400, width - 2 * margin)
  write('ÖNCESİ', margin, 157, 26, '#eef2fa', 620)
  write('SONRASI', margin + imageWidth + gutter, 157, 26, '#60e4dd', 620)

  const renderer = new WebGLRenderer({ antialias: true, preserveDrawingBuffer: true })
  renderer.setPixelRatio(1)
  renderer.setSize(imageWidth, imageHeight, false)
  renderer.toneMapping = ACESFilmicToneMapping
  renderer.setClearColor(comparisonBackground)
  const camera = new PerspectiveCamera(comparisonFov, imageWidth / imageHeight, 0.1, 70)
  const before = createComparisonStage(clone(models.before))
  const after = createComparisonStage(clone(models.after))

  try {
    for (const [index, { key, label }] of cameraViews.entries()) {
      signal.throwIfAborted()
      const y = imageStart + index * rowHeight
      positionComparisonCamera(camera, key)
      renderer.render(before.scene, camera)
      ctx.drawImage(renderer.domElement, margin, y)
      renderer.render(after.scene, camera)
      ctx.drawImage(renderer.domElement, margin + imageWidth + gutter, y)
      ctx.textAlign = 'center'
      write(label, width / 2, y + imageHeight + 32, 27, '#d3deee', 520)
      ctx.textAlign = 'start'
      await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()))
    }
  } finally {
    before.dispose()
    after.dispose()
    renderer.dispose()
    renderer.forceContextLoss()
  }
  signal.throwIfAborted()

  const changes = appliedChanges(data)
  write('Uygulanan değişiklikler', margin, footer + 27, 26, '#f3f4f6', 650)
  if (changes.length) {
    changes.forEach(({ label, formatted }, index) => {
      write(`${label} ${formatted}`, margin + (index % 3) * 510, footer + 66 + Math.floor(index / 3) * 34, 24, '#c3cfdf', 400, 495)
    })
  } else {
    write('Geometrik değişiklik uygulanmadı.', margin, footer + 64, 24, '#c3cfdf')
  }
  if (data.demo) write('Test taraması · Aynı model iki tarafta · Lee Perry-Smith, CC BY 3.0', margin, footer + 134, 23, '#aebbd0')
  else if (!models.aligned) write('Model hizalaması doğrulanmadı.', margin, footer + 134, 23, '#aebbd0')
  write('Simülasyon ameliyat sonucunu garanti etmez.', margin, footer + 174, 25, '#aebbd0')
  return sheet
}

export function sheetPng(canvas: HTMLCanvasElement) {
  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((blob) => blob ? resolve(blob) : reject(new Error('PNG paftası oluşturulamadı.')), 'image/png')
  })
}

export async function sheetPdf(canvas: HTMLCanvasElement) {
  const { jsPDF } = await import('jspdf')
  const document = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a3', compress: true })
  const pageWidth = document.internal.pageSize.getWidth()
  const pageHeight = document.internal.pageSize.getHeight()
  const scale = Math.min((pageWidth - 16) / canvas.width, (pageHeight - 16) / canvas.height)
  const width = canvas.width * scale
  const height = canvas.height * scale
  document.addImage(canvas.toDataURL('image/jpeg', 0.96), 'JPEG', (pageWidth - width) / 2, 8, width, height)
  return document.output('blob')
}
