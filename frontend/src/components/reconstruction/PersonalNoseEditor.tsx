import { useEffect, useMemo, useRef, useState } from 'react'
import type { HeadModel, ReconstructionJob } from '../../types/reconstruction'
import { hasEditingGeometry } from '../../services/flameClient'
import { exportFlameHead } from '../../services/generateFace'
import { fitPoints, makePersonalNose, neutralCorrection, noseControls, type FitPoint, type NoseCorrection, type NoseMark }
  from '../../services/personalNose'

type Props = {
  draft: NonNullable<ReconstructionJob['flameDraft']>
  saved?: NoseCorrection
  onSave: (head: { model: HeadModel; values: NoseCorrection } | null) => void
  onBusy: (value: boolean) => void
}

const viewLabels = {
  front: 'Ön', rightOblique: 'Sağ çapraz', leftOblique: 'Sol çapraz', rightProfile: 'Sağ profil (90°)', leftProfile: 'Sol profil (90°)',
}
const defaultLabels = [viewLabels.front, viewLabels.rightOblique, viewLabels.leftOblique]
const points = Object.entries(fitPoints).map(([id, label]) => ({ id: Number(id) as FitPoint, label }))
const controls = Object.keys(noseControls) as (keyof NoseCorrection)[]

export function PersonalNoseEditor({ draft, saved, onSave, onBusy }: Props) {
  const { fit, photos } = draft
  const views = photos.map(({ view }, index) => view ? viewLabels[view] : defaultLabels[index])
  const editor = useMemo(() => hasEditingGeometry(fit)
    ? makePersonalNose(fit, photos.map(({ canvas }) => canvas.height / canvas.width))
    : null, [fit, photos])
  const [open, setOpen] = useState(false)
  const [view, setView] = useState(0)
  const [selected, setSelected] = useState<FitPoint>(195)
  const [values, setValues] = useState(saved ?? neutralCorrection)
  const [marks, setMarks] = useState<NoseMark[]>([])
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState('')
  const pending = useRef<AbortController | null>(null)
  useEffect(() => () => pending.current?.abort(), [])
  const images = useMemo(() => open ? photos.map(({ canvas }) => canvas.toDataURL('image/jpeg', .92)) : [], [open, photos])
  const preview = useMemo(() => open ? editor?.evaluate(values) : undefined, [editor, open, values])
  const lines = useMemo(() => preview ? editor?.projectionLines(preview.result, view) ?? [] : [], [editor, preview, view])
  if (!editor) return null
  const { width, height } = photos[view].canvas
  const unchanged = controls.every((key) => values[key] === (saved ?? neutralCorrection)[key])
  const remaining = points.filter(({ id }) => editor.visible(view, id))
  const visibleMarks = marks.filter((mark) => mark.view === view)

  function changeView(index: number) {
    setView(index)
    setNotice('')
    setSelected((id) => editor?.visible(index, id) ? id : points.find((p) => editor?.visible(index, p.id))?.id ?? 195)
  }

  function match() {
    const next = editor?.fitMarks(values, marks)
    if (!next) {
      setNotice('İşaretler uygulanabilir bir değişiklik göstermedi. Yatay düzeltme için ön görünümü, derinlik için karşılıklı iki yan görünümü kullanın.')
      return
    }
    setValues(next)
    setNotice('İşaretlere göre önizleme güncellendi. Uygulamadan önce farklı açılardan kontrol edin.')
  }

  async function save() {
    if (!preview || busy || preview.factor === 0) return
    if (controls.every((key) => values[key] === 0)) {
      onSave(null)
      setNotice('İlk rekonstrüksiyon başlangıç modeli olarak geri yüklendi.')
      return
    }
    const controller = new AbortController()
    pending.current = controller
    setBusy(true)
    onBusy(true)
    setNotice('')
    try {
      const model = await exportFlameHead(preview.result, photos, crypto.randomUUID(), controller.signal, true)
      if (controller.signal.aborted) {
        URL.revokeObjectURL(model.url)
        return
      }
      onSave({ model, values })
      setNotice('Başlangıç geometrisi kaydedildi.')
    } catch (error) {
      if (!controller.signal.aborted) setNotice(error instanceof Error ? error.message : 'Başlangıç geometrisi kaydedilemedi.')
    } finally {
      if (!controller.signal.aborted) {
        setBusy(false)
        onBusy(false)
      }
    }
  }

  return (
    <details className="panel personal-nose" onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary className="panel-title">Başlangıç burnunu düzelt</summary>
      {open && preview && <div className="personal-nose-body">
        <div>
          <div className="personal-nose-actions" role="group" aria-label="Kaynak fotoğraf açısı">
            {views.map((label, i) => (
              <button key={label} type="button" className="model-button" aria-pressed={i === view} onClick={() => changeView(i)}>
                {label}
              </button>
            ))}
          </div>
          <div className="personal-nose-photo">
            <img src={images[view]} alt={views[view] + ' kaynak fotoğrafı'} width={width} height={height} />
            <svg viewBox={`0 0 ${width} ${height}`} aria-label="Kaynak fotoğraf üzerindeki burun izdüşümü"
              onClick={(event) => {
                const box = event.currentTarget.getBoundingClientRect()
                if (busy || !editor.visible(view, selected) || !box.width || !box.height) return
                const x = (event.clientX - box.left) / box.width, y = (event.clientY - box.top) / box.height
                setMarks((previous) => [...previous.filter((m) => m.id !== selected || m.view !== view), { id: selected, view, x, y }])
                setNotice('')
              }}>
              <g fill="none" stroke="#08e5cc" opacity=".45" strokeWidth={Math.max(1, width / 800)}>
                {lines.map((line, i) => <polyline key={i} points={line.map(([x, y]) => x * width + ',' + y * height).join(' ')} />)}
              </g>
              {remaining.map(({ id }) => {
                const { x, y } = photos[view].points[id]
                return <circle key={'photo-' + id} cx={x * width} cy={y * height} r={width * .0035} fill="#e0e6ee" />
              })}
              {remaining.map(({ id }) => {
                const [x, y] = editor.displayedAnchor(preview.result, view, id)
                return <circle key={id} cx={x * width} cy={y * height} r={width * (id === selected ? .009 : .005)} fill="#08e5cc" />
              })}
              {visibleMarks.map(({ id, x, y }) => <circle key={id} cx={x * width} cy={y * height} r={width * .007} fill="#ffc28b" />)}
            </svg>
          </div>
          <label className="personal-nose-point">İşaretlenecek nokta
            <select value={selected} disabled={busy || !remaining.length}
              onChange={(event) => setSelected(Number(event.target.value) as FitPoint)}>
              {!remaining.length && <option value={selected}>Görünür nokta yok</option>}
              {remaining.map(({ id, label }) => <option key={id} value={id}>{label}</option>)}
            </select>
          </label>
          <p>Turkuaz model, beyaz MediaPipe noktası, turuncu işaret. Yalnızca görünür anatomik noktaları işaretleyin. Derinlik için aynı noktayı karşılıklı iki yan görünümde seçin.</p>
          <div className="personal-nose-actions">
            <button type="button" className="model-button" disabled={busy || !marks.length} onClick={match}>İşaretlerden düzelt</button>
            <button type="button" className="model-button" disabled={busy || !visibleMarks.length}
              onClick={() => setMarks((previous) => previous.filter((mark) => mark.view !== view))}>Bu görünümü temizle</button>
          </div>
        </div>
        <div className="personal-nose-controls">
          <p>Sağ ve sol, önden fotoğrafa göre gösterilir. Fotoğraf eşleşmesi görsel bir referanstır.</p>
          {controls.map((key) => <label key={key}>
            <span>{noseControls[key]}</span>
            <input type="range" min="-1" max="1" step=".02" value={values[key]} disabled={busy}
              onChange={(event) => {
                setValues({ ...values, [key]: Number(event.target.value) })
                setNotice('')
              }} />
            <output>{values[key].toFixed(2)}</output>
          </label>)}
          {preview.factor < 1 && <p role="status">{preview.factor ? 'Ağ sınırları nedeniyle düzeltme azaltıldı.' : 'Bu ayar birleşimi ağ sınırlarını aşıyor.'}</p>}
          <div className="personal-nose-actions">
            <button className="model-button rec-continue" type="button" disabled={busy || unchanged || !preview.factor} onClick={() => void save()}>
              {busy ? 'Kaydediliyor…' : 'Başlangıç geometrisine uygula'}
            </button>
            <button className="model-button" type="button" disabled={busy}
              onClick={() => { setValues(neutralCorrection); setMarks([]); setNotice('') }}>Düzeltmeleri sıfırla</button>
          </div>
          {notice && <p role="status">{notice}</p>}
        </div>
      </div>}
    </details>
  )
}
