import { useEffect, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from 'recharts'
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Clock3,
  Cpu,
  Database,
  RefreshCw
} from 'lucide-react'

import { apiGet } from '../Services/api'
import './ModelAnalytics.css'

const segmentationMetrics = [
  ['Saved Validation Dice', 'dice'],
  ['Mean Image Dice', 'meanImageDice'],
  ['IoU', 'iou'],
  ['Precision', 'precision'],
  ['Recall / Sensitivity', 'recall'],
  ['Specificity', 'specificity'],
  ['Pixel Accuracy', 'pixelAccuracy'],
  ['Mean Hausdorff Distance', 'hausdorffDistance'],
  ['Mean Surface Distance', 'surfaceDistance']
]

const ratioMetrics = new Set([
  'Saved Validation Dice',
  'Mean Image Dice',
  'IoU',
  'Precision',
  'Recall / Sensitivity',
  'Specificity',
  'Pixel Accuracy'
])

function metricValue(value, label) {
  if (value == null || !Number.isFinite(Number(value))) return 'Unavailable'
  if (label === 'Percentage') return `${Number(value).toFixed(2)}%`
  if (label.includes('Distance')) return `${Number(value).toFixed(6)} px`
  if (ratioMetrics.has(label)) return `${(Number(value) * 100).toFixed(4)}%`
  return Number(value).toFixed(4)
}

function displayCount(value) {
  return value == null ? 'Unavailable' : Number(value).toLocaleString()
}

function ModelAnalytics() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true

    apiGet('/model-analytics')
      .then(result => {
        if (active) setData(result)
      })
      .catch(loadError => {
        if (active) setError(loadError.message || 'Unable to load model analytics.')
      })
      .finally(() => {
        if (active) setLoading(false)
      })

    return () => {
      active = false
    }
  }, [])

  const reload = () => {
    setData(null)
    setError('')
    setLoading(true)
    apiGet('/model-analytics')
      .then(setData)
      .catch(loadError => {
        setError(loadError.message || 'Unable to load model analytics.')
      })
      .finally(() => setLoading(false))
  }

  const baseline = data?.models?.find(
    model => model.name === 'Baseline U-Net artery segmentation'
  )
  const attention = data?.models?.find(model => model.name === 'Attention U-Net')
  const stenosis = data?.stenosis
  const severityData = Object.entries(stenosis?.severityDistribution || {})
    .map(([severity, count]) => ({ severity, count }))
    .filter(item => item.count > 0)

  return (
    <div className="analytics-page">
      <div className="analytics-heading">
        <div>
          <span className="analytics-label">DATA SCIENCE WORKSPACE</span>
          <h1>Model Analytics</h1>
          <p>
            Verified checkpoint metadata and de-identified aggregate results
            from saved analysis runs.
          </p>
        </div>
        <button
          type="button"
          className="analytics-refresh"
          onClick={reload}
          disabled={loading}
        >
          <RefreshCw size={15} />
          Refresh
        </button>
      </div>

      {loading && (
        <div className="analytics-message" role="status">
          Loading model and aggregate analysis data…
        </div>
      )}

      {error && (
        <div className="analytics-message analytics-error" role="alert">
          <AlertCircle size={18} />
          <span>{error}</span>
        </div>
      )}

      {!loading && data && (
        <>
          <section className="analytics-section">
            <div className="analytics-section-heading">
              <h2><Cpu size={18} /> Model Overview</h2>
              <p>Checkpoint presence does not indicate that a model is currently loaded.</p>
            </div>
            <div className="analytics-model-grid">
              {data.models.map(model => (
                <article className="analytics-model-card" key={model.name}>
                  <div className="analytics-model-title">
                    <div>
                      <span className="analytics-model-task">{model.task}</span>
                      <h3>{model.name}</h3>
                    </div>
                    {model.checkpointPresent
                      ? <CheckCircle2 size={20} className="analytics-icon-available" />
                      : <AlertCircle size={20} className="analytics-icon-unavailable" />}
                  </div>
                  <dl>
                    <div><dt>Architecture</dt><dd>{model.architecture}</dd></div>
                    <div><dt>Version</dt><dd>{model.version || 'Not deployed'}</dd></div>
                    <div>
                      <dt>Checkpoint</dt>
                      <dd>
                        {model.checkpointPresent
                          ? model.checkpoint
                          : model.evaluation?.metrics
                            ? `${model.checkpoint} (validation record)`
                            : 'Unavailable'}
                      </dd>
                    </div>
                    <div><dt>Runtime loading</dt><dd>{model.loadingStatus}</dd></div>
                  </dl>
                  {model.evaluation && (
                    <p className="analytics-source">
                      Evaluation source: {model.evaluation.source || 'Unavailable'}
                    </p>
                  )}
                </article>
              ))}
            </div>
          </section>

          <section className="analytics-section">
            <div className="analytics-section-heading">
              <h2><Activity size={18} /> Segmentation Performance</h2>
              <p>
                Reported validation metrics for the best Baseline U-Net checkpoint.
              </p>
            </div>
            <div className="analytics-metric-grid">
              {segmentationMetrics.map(([label, key]) => (
                <article className="analytics-metric-card" key={key}>
                  <span>{label}</span>
                  <strong>{metricValue(baseline?.evaluation?.metrics?.[key], label)}</strong>
                </article>
              ))}
            </div>
            <p className="analytics-provenance">
              Dataset: {baseline?.evaluation?.dataset || 'Unavailable'} ·
              {' '}Split: {baseline?.evaluation?.split || 'Unavailable'} ·
              {' '}Validation threshold: {baseline?.evaluation?.threshold ?? 'Unavailable'} ·
              {' '}Checkpoint epoch: {baseline?.evaluation?.epoch ?? 'Unavailable'}
            </p>
          </section>

          <section className="analytics-section">
            <div className="analytics-section-heading">
              <h2><Database size={18} /> Model Comparison</h2>
              <p>
                Baseline: epoch {baseline?.evaluation?.epoch ?? 'Unavailable'},
                {' '}threshold {baseline?.evaluation?.threshold ?? 'Unavailable'} ·
                {' '}Attention: epoch {attention?.evaluation?.epoch ?? 'Unavailable'},
                {' '}threshold {attention?.evaluation?.threshold ?? 'Unavailable'}
              </p>
            </div>
            <div className="analytics-table-scroll">
              <table className="analytics-table">
                <thead>
                  <tr>
                    <th>Metric</th>
                    <th>Baseline U-Net</th>
                    <th>Attention U-Net</th>
                    <th>Comparison context</th>
                  </tr>
                </thead>
                <tbody>
                  {segmentationMetrics.map(([label, key]) => (
                    <tr key={key}>
                      <td>{label}</td>
                      <td>{metricValue(baseline?.evaluation?.metrics?.[key], label)}</td>
                      <td>{metricValue(attention?.evaluation?.metrics?.[key], label)}</td>
                      <td>
                        {data.comparison.split || 'Split unavailable'} split
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="analytics-section">
            <div className="analytics-section-heading">
              <h2><Activity size={18} /> Training and Validation</h2>
              <p>Checkpoint validation metrics are reported above; epoch-wise logs are unavailable.</p>
            </div>
            <div className="analytics-empty-state">
              <Clock3 size={19} />
              <div>
                <strong>No training curves recorded</strong>
                <p>
                  Best checkpoint epochs are listed above; loss and epoch-wise
                  training metrics are unavailable.
                </p>
              </div>
            </div>
          </section>

          <section className="analytics-section">
            <div className="analytics-section-heading">
              <h2><Activity size={18} /> Stenosis Detection Analytics</h2>
              <p>Aggregates include no patient, case, or image identifiers.</p>
            </div>
            <div className="analytics-metric-grid analytics-compact-grid">
              <article className="analytics-metric-card">
                <span>Analyzed Images</span>
                <strong>{displayCount(stenosis?.totalAnalyzedImages)}</strong>
              </article>
              <article className="analytics-metric-card">
                <span>Successful Predictions</span>
                <strong>{displayCount(stenosis?.successfulPredictions)}</strong>
              </article>
              <article className="analytics-metric-card">
                <span>Successful Measurements</span>
                <strong>{displayCount(stenosis?.successfulMeasurements)}</strong>
              </article>
              <article className="analytics-metric-card">
                <span>Unavailable Measurements</span>
                <strong>{displayCount(stenosis?.unavailableMeasurements)}</strong>
              </article>
              <article className="analytics-metric-card">
                <span>Failed Predictions</span>
                <strong>{displayCount(stenosis?.failedPredictions)}</strong>
                <small>{stenosis?.failureDataNote}</small>
              </article>
            </div>

            <div className="analytics-chart-grid">
              <article className="analytics-chart-card">
                <h3>Recorded Severity Distribution</h3>
                <p>Counts use the existing saved classifications without recalculating severity.</p>
                {severityData.length ? (
                  <div className="chart-area">
                    <ResponsiveContainer width="100%" height={260}>
                      <BarChart data={severityData} margin={{ top: 10, right: 12, left: 0, bottom: 5 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#29374a" />
                        <XAxis dataKey="severity" stroke="#9baac0" />
                        <YAxis allowDecimals={false} stroke="#9baac0" />
                        <Tooltip
                          contentStyle={{
                            background: '#111c2c',
                            border: '1px solid #34465d',
                            borderRadius: '8px',
                            color: '#e8eef8'
                          }}
                        />
                        <Bar dataKey="count" name="Findings" fill="#48a9e7" radius={[5, 5, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                ) : (
                  <div className="analytics-chart-empty">No recorded stenosis findings.</div>
                )}
              </article>

              <article className="analytics-chart-card">
                <h3>Narrowing Percentage</h3>
                <p>Descriptive ranges only; these bins do not alter severity classification.</p>
                <dl className="analytics-narrowing-list">
                  <div><dt>Measurements</dt><dd>{displayCount(stenosis?.narrowingPercentage?.count)}</dd></div>
                  <div><dt>Minimum</dt><dd>{metricValue(stenosis?.narrowingPercentage?.minimum, 'Percentage')}</dd></div>
                  <div><dt>Mean</dt><dd>{metricValue(stenosis?.narrowingPercentage?.mean, 'Percentage')}</dd></div>
                  <div><dt>Maximum</dt><dd>{metricValue(stenosis?.narrowingPercentage?.maximum, 'Percentage')}</dd></div>
                </dl>
                <div className="chart-area analytics-narrowing-chart">
                  <ResponsiveContainer width="100%" height={190}>
                    <BarChart
                      data={stenosis?.narrowingPercentage?.distribution || []}
                      margin={{ top: 8, right: 8, left: 0, bottom: 24 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#29374a" />
                      <XAxis dataKey="range" stroke="#9baac0" angle={-25} textAnchor="end" />
                      <YAxis allowDecimals={false} stroke="#9baac0" />
                      <Tooltip
                        contentStyle={{
                          background: '#111c2c',
                          border: '1px solid #34465d',
                          borderRadius: '8px',
                          color: '#e8eef8'
                        }}
                      />
                      <Bar dataKey="count" name="Measurements" fill="#a78bfa" radius={[5, 5, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </article>
            </div>
          </section>

          <section className="analytics-section">
            <div className="analytics-section-heading">
              <h2><Cpu size={18} /> Inference Performance and History</h2>
              <p>Runtime timing and device identity are not persisted with analysis runs.</p>
            </div>
            <div className="analytics-chart-grid">
              <article className="analytics-chart-card">
                <h3>Inference telemetry</h3>
                <dl className="analytics-narrowing-list">
                  <div><dt>Inference time</dt><dd>Unavailable</dd></div>
                  <div><dt>Execution device</dt><dd>Unavailable</dd></div>
                  <div><dt>Training history</dt><dd>Unavailable</dd></div>
                </dl>
              </article>
              <article className="analytics-chart-card">
                <h3>Registered model versions</h3>
                {data.modelVersions.length ? (
                  <ul className="analytics-version-list">
                    {data.modelVersions.map((version, index) => (
                      <li key={`${version.name}-${version.version}-${index}`}>
                        <strong>{version.name}</strong>
                        <span>{version.architecture || 'Architecture unavailable'} · {version.version}</span>
                        <small>{version.framework || 'Framework unavailable'}</small>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="analytics-chart-empty">
                    No model-version records have been created by completed analyses.
                  </p>
                )}
              </article>
            </div>
          </section>

          <div className="analytics-disclaimer">
            These model outputs and measurements are research results, not
            clinically validated diagnoses. No unavailable evaluation values
            are substituted with zero or generated training curves.
          </div>
        </>
      )}
    </div>
  )
}

export default ModelAnalytics
