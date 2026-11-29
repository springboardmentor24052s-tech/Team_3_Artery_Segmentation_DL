import { Activity } from 'lucide-react'

import './ModelAnalytics.css'

export default function ModelAnalytics() {
  return (
    <div className="analytics-page">
      <div className="analytics-heading">
        <div>
          <span className="analytics-label">MODEL STATUS</span>
          <h1>Model Analytics</h1>
          <p>Performance metrics are not reported without a verified evaluation record.</p>
        </div>
        <span className="analytics-status">Research</span>
      </div>

      <div className="analytics-model-card">
        <div>
          <span>AVAILABLE CHECKPOINT</span>
          <h2>FrozenFineTuned MultiScaleResidualUNet</h2>
          <p>Stenosis detection and localization only; not an artery segmentation model.</p>
        </div>
        <Activity size={32} color="#58a6e7" />
      </div>

    </div>
  )
}
