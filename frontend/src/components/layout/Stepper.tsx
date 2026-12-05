import { Check } from 'lucide-react'
import { Link } from 'react-router-dom'

const steps = [
  'Fotoğraf Yükleme',
  '3D Model Oluşturma',
  'Burun Simülasyonu',
  'Karşılaştırma ve Dışa Aktarma',
]

export function Stepper({ currentStep = 1, uploadTo = '/', reconstructionTo = '/reconstruction', simulationTo = '/simulation' }: {
  currentStep?: 1 | 2 | 3 | 4
  uploadTo?: string
  reconstructionTo?: string
  simulationTo?: string
}) {
  return (
    <nav aria-label="Simülasyon aşamaları">
      <ol className="stepper">
        {steps.map((label, index) => {
          const backTo = index + 1 < currentStep ? [uploadTo, reconstructionTo, simulationTo][index] : undefined
          const content = (
            <>
              {index < (currentStep === 4 ? 3 : 2) && <Check size={20} strokeWidth={2.4} aria-hidden="true" />}
              <span>{index + 1}. {label}</span>
            </>
          )
          return (
            <li key={label} className={`step step--${index + 1}`} aria-current={index + 1 === currentStep ? 'step' : undefined}>
              {backTo
                ? <Link to={backTo} className="step-link">{content}</Link>
                : content}
            </li>
          )
        })}
      </ol>
    </nav>
  )
}
