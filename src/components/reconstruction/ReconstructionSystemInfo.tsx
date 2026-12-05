import type { ReconstructionJob } from '../../types/reconstruction'

export function ReconstructionSystemInfo({ device, serviceStatus = 'waiting' }: Pick<ReconstructionJob, 'device' | 'serviceStatus'>) {
  const hardware = [device?.cpu, device?.gpu].filter(Boolean).join(', ')
  const statusText = { waiting: 'Bağlantı Bekleniyor', active: 'Aktif', unavailable: 'Bağlantı Kurulamadı' }[serviceStatus]

  return (
    <section className="rec-system-info">
      <h3>Sistem Bilgileri</h3>
      <p>Cihaz: <span className={device ? 'rec-device' : ''}>{device?.name ?? 'Bilgi Bekleniyor'}{hardware && ` (${hardware})`}</span></p>
      <p>Analiz Servisi: <span className={serviceStatus === 'active' ? 'rec-active' : ''}>{statusText}</span></p>
    </section>
  )
}
