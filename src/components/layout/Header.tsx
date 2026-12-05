import logo from '../../assets/logo.svg'
import { Stepper } from './Stepper'

export function Header({ currentStep = 1, uploadTo, reconstructionTo, simulationTo }: {
  currentStep?: 1 | 2 | 3 | 4
  uploadTo?: string
  reconstructionTo?: string
  simulationTo?: string
}) {
  const theme = ['', ' site-header--reconstruction', ' site-header--studio', ' site-header--comparison'][currentStep - 1]
  return (
    <header className={`site-header${theme}`}>
      <div className="brand flex items-center">
        <img src={logo} width="35" height="42" alt="" />
        <div className="brand-name">
          <span>AI-Powered 3D Rhinoplasty</span>
          <span>Simulation Platform</span>
        </div>
      </div>
      <Stepper currentStep={currentStep} uploadTo={uploadTo} reconstructionTo={reconstructionTo} simulationTo={simulationTo} />
    </header>
  )
}
