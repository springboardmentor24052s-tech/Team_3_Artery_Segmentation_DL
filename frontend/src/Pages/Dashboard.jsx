
import { useEffect, useMemo, useState } from 'react'
import { useNavigate, useOutletContext } from 'react-router-dom'
import {
  Activity,
  ArrowRight,
  BellRing,
  CheckCircle2,
  Clock3,
  FilePlus2,
  Layers,
  ShieldCheck,
  Users,
  Brain,
  ChartNoAxesCombined,
  Database,
  Settings,
  FileText,
  Microscope
} from 'lucide-react'
import { apiGet } from '../Services/api'

function isStenosisRun(run) {
  return run.status === 'completed' &&
    (run.artifacts || []).some(
      artifact => artifact.artifact_type === 'stenosis_mask'
    )
}

function isSegmentationRun(run) {
  return run.status === 'completed' &&
    (
      (run.segments || []).some(
        segment => segment.label === 'baseline_unet_artery_mask'
      ) ||
      (run.artifacts || []).some(
        artifact => artifact.artifact_type === 'artery_segmentation_mask'
      )
    )
}

function DashboardCard({
  icon: Icon,
  title,
  description,
  buttonText,
  onClick
}) {
  return (
    <div
      className="overview-panel"
      style={{
        display: 'flex',
        flexDirection: 'column',
        gap: '12px'
      }}
    >
      <div className="overview-stat-icon">
        <Icon size={22} />
      </div>

      <h2>{title}</h2>

      <p style={{ color: '#94a3b8', fontSize: '13px' }}>
        {description}
      </p>

      <button
        type="button"
        className="overview-primary-btn"
        onClick={onClick}
        style={{ alignSelf: 'flex-start' }}
      >
        {buttonText} <ArrowRight size={15} />
      </button>
    </div>
  )
}

function RoleWelcome({ eyebrow, title, description }) {
  return (
    <div className="overview-topbar">
      <div>
        <span className="overview-eyebrow">{eyebrow}</span>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
    </div>
  )
}

export default function Dashboard() {
  const navigate = useNavigate()
  const { user } = useOutletContext()
  const role = user?.role

  const [cases, setCases] = useState([])
  const [analyses, setAnalyses] = useState({})
  const [imageCount, setImageCount] = useState(0)
  const [error, setError] = useState('')

  // Only roles with backend-authorized record access request patient data.
  const showClinicalData = [
    'clinician',
    'medical_researcher',
    'admin'
  ].includes(role)
  const [patientCount, setPatientCount] = useState(0)
  const [loading, setLoading] = useState(showClinicalData)

  useEffect(() => {
    if (!showClinicalData) return undefined

    let active = true

    async function loadDashboard() {
      try {
        setError('')
        setLoading(true)

        const [patients, caseRecords] = await Promise.all([
          apiGet('/patients'),
          apiGet('/cases')
        ])

        const patientById = new Map(
          patients.map(patient => [patient.id, patient])
        )

        const analysisByCase = {}

        const caseRows = await Promise.all(
          caseRecords.map(async record => {
            const patient = patientById.get(record.patient_id)

            const [runs, images] = await Promise.all([
              apiGet(`/cases/${encodeURIComponent(record.id)}/analysis-runs`),
              apiGet(`/images?case_id=${encodeURIComponent(record.id)}`)
            ])

            const latestStenosis = runs.find(isStenosisRun)
            const latestSegmentation = runs.find(isSegmentationRun)

            const latestCompleted = runs.find(
              run =>
                run.status === 'completed' &&
                (isStenosisRun(run) || isSegmentationRun(run))
            )

            if (latestCompleted) {
              const findings =
                latestStenosis?.stenosis_findings || []

              const measured = findings.filter(
                finding => finding.stenosis_percentage != null
              )

              const worst = measured.reduce(
                (current, finding) =>
                  Number(finding.stenosis_percentage) >
                  Number(current?.stenosis_percentage)
                    ? finding
                    : current,
                null
              )

              const mostSevere = measured.reduce((current, finding) => {
                const rank = {
                  Mild: 1,
                  Moderate: 2,
                  Severe: 3
                }

                return (rank[finding.severity] || 0) >
                  (rank[current] || 0)
                  ? finding.severity
                  : current
              }, 'Unavailable')

              analysisByCase[record.id] = {
                analysis: {
                  hasSegmentation: Boolean(latestSegmentation),
                  hasStenosis: Boolean(latestStenosis),
                  stenosis: latestStenosis
                    ? {
                        narrowing_percentage:
                          worst?.stenosis_percentage ?? null,
                        severity: mostSevere
                      }
                    : null
                },
                latestCompleted
              }
            }

            const hasCompletedRun = runs.some(
              run => run.status === 'completed'
            )

            const latestRunStatus = runs[0]?.status

            return {
              caseId: record.id,
              patientId: patient?.patient_code || 'Patient unavailable',
              age: patient?.age,
              gender: patient?.gender,
              riskFactors: patient?.risk_factors,
              uploadedImages: images.length,
              completedRuns: runs.filter(run => run.status === 'completed').length,
              status: hasCompletedRun
                ? 'Completed'
                : latestRunStatus === 'running'
                  ? 'In Progress'
                  : latestRunStatus === 'failed'
                    ? 'Failed'
                    : 'Pending'
            }
          })
        )

        if (active) {
          setPatientCount(patients.length)
          setImageCount(
            caseRows.reduce((total, item) => total + item.uploadedImages, 0)
          )
          setCases(caseRows)
          setAnalyses(analysisByCase)
        }
      } catch (loadError) {
        if (active) {
          setError(loadError.message || 'Unable to load dashboard data.')
        }
      } finally {
        if (active) setLoading(false)
      }
    }

    loadDashboard()

    return () => {
      active = false
    }
  }, [showClinicalData])

  const stats = useMemo(() => {
    const analyzedEntries = Object.values(analyses)

    const criticalCount = analyzedEntries.filter(
      item =>
        ['Severe', 'Critical'].includes(
          item?.analysis?.stenosis?.severity
        )
    ).length

    const pendingCount = cases.filter(
      item => item.status === 'Pending'
    ).length

    return {
      totalPatients: patientCount,
      totalCases: cases.length,
      totalImages: imageCount,
      analyzedCount: analyzedEntries.length,
      completedAnalyses: cases.reduce(
        (total, item) => total + item.completedRuns,
        0
      ),
      criticalCount,
      pendingCount
    }
  }, [patientCount, imageCount, cases, analyses])

  // ML ENGINEER DASHBOARD
  if (role === 'data_scientist') {
    return (
      <div>
        <RoleWelcome
          eyebrow="MODEL DEVELOPMENT WORKSPACE"
          title="AI & Model Analytics"
          description="Review registered model checkpoints and available evaluation results."
        />

        <div className="overview-welcome">
          <div>
            <div className="overview-live">
              <span />
              MODEL WORKSPACE ACTIVE
            </div>

            <h2>Welcome to the ML workspace</h2>

            <p>
              Review registered model checkpoints and de-identified
              aggregate analysis results. Patient and case records remain
              restricted by the existing data-access policy.
            </p>
          </div>

          <Brain size={54} className="overview-welcome-icon" />
        </div>

        <div className="overview-content-grid">
          <DashboardCard
            icon={ChartNoAxesCombined}
            title="Model Analytics"
            description="Review available model benchmarks and performance metrics."
            buttonText="Open Analytics"
            onClick={() => navigate('/model-analytics')}
          />
        </div>

        <div className="overview-footer">
          <ShieldCheck size={16} />
          <span>
            Model development access does not automatically grant access
            to identifiable patient records.
          </span>
        </div>
      </div>
    )
  }

  // ADMINISTRATOR DASHBOARD
  if (role === 'admin') {
    return (
      <div>
        <RoleWelcome
          eyebrow="PLATFORM ADMINISTRATION"
          title="Administrator Overview"
          description="Review platform activity and access the available management workspaces."
        />

        {error && (
          <div className="login-error" role="alert">
            {error}
          </div>
        )}
        {loading && (
          <div className="overview-loading-message" role="status">
            Loading dashboard data…
          </div>
        )}

        <div className="overview-stat-grid">
          <div className="overview-stat-card">
            <div className="overview-stat-icon">
              <Users size={20} />
            </div>
            <span className="overview-stat-value">
              {loading || error ? '—' : stats.totalPatients}
            </span>
            <h3>Accessible Patients</h3>
            <p>Patient records available to your account</p>
          </div>

          <div className="overview-stat-card">
            <div className="overview-stat-icon">
              <CheckCircle2 size={20} />
            </div>
            <span className="overview-stat-value">
              {loading || error ? '—' : stats.totalCases}
            </span>
            <h3>Imaging Cases</h3>
            <p>Cases currently accessible</p>
          </div>

          <div className="overview-stat-card">
            <div className="overview-stat-icon">
              <FilePlus2 size={20} />
            </div>
            <span className="overview-stat-value">
              {loading || error ? '—' : stats.totalImages}
            </span>
            <h3>Uploaded Images</h3>
            <p>Images linked to accessible cases</p>
          </div>

          <div className="overview-stat-card">
            <div className="overview-stat-icon">
              <Clock3 size={20} />
            </div>
            <span className="overview-stat-value">
              {loading || error ? '—' : stats.completedAnalyses}
            </span>
            <h3>Completed Analyses</h3>
            <p>Saved analysis runs</p>
          </div>

          <div className="overview-stat-card">
            <div className="overview-stat-icon">
              <BellRing size={20} />
            </div>
            <span className="overview-stat-value">
              {loading || error ? '—' : stats.pendingCount}
            </span>
            <h3>Pending Cases</h3>
            <p>Cases awaiting analysis</p>
          </div>

          <div className="overview-stat-card">
            <div className="overview-stat-icon">
              <BellRing size={20} />
            </div>
            <span className="overview-stat-value">
              {loading || error ? '—' : stats.criticalCount}
            </span>
            <h3>High-Risk Results</h3>
            <p>Measured severe regions; review required</p>
          </div>
        </div>

        <div className="overview-content-grid">
          <DashboardCard
            icon={Users}
            title="Patient & Case Records"
            description="Review the patient and imaging case records available to your account."
            buttonText="View Records"
            onClick={() => navigate('/cases')}
          />

          <DashboardCard
            icon={Settings}
            title="Platform Workspace"
            description="Access the current application modules and platform features."
            buttonText="Open Workspace"
            onClick={() => navigate('/overview')}
          />
        </div>
      </div>
    )
  }

  // MEDICAL RESEARCHER DASHBOARD
  if (role === 'medical_researcher') {
    return (
      <div>
        <RoleWelcome
          eyebrow="RESEARCH WORKSPACE"
          title="Medical Research Overview"
          description="Explore research datasets, saved analysis results and research outputs."
        />

        <div className="overview-welcome">
          <div>
            <div className="overview-live">
              <span />
              RESEARCH WORKSPACE
            </div>

            <h2>Artery imaging research</h2>

            <p>
              Access the research workspace for segmentation evaluation,
              stenosis detection studies and analysis outputs. Research
              access to identifiable patient records remains restricted.
            </p>
          </div>

          <Microscope size={54} className="overview-welcome-icon" />
        </div>

        {error && (
          <div className="login-error" role="alert">
            {error}
          </div>
        )}
        {loading && (
          <div className="overview-loading-message" role="status">
            Loading dashboard data…
          </div>
        )}

        <div className="overview-stat-grid">
          <div className="overview-stat-card">
            <div className="overview-stat-icon">
              <Users size={20} />
            </div>
            <span className="overview-stat-value">
              {loading || error ? '—' : stats.totalPatients}
            </span>
            <h3>Accessible Patients</h3>
            <p>Records available to your account</p>
          </div>

          <div className="overview-stat-card">
            <div className="overview-stat-icon">
              <Database size={20} />
            </div>
            <span className="overview-stat-value">
              {loading || error ? '—' : stats.totalCases}
            </span>
            <h3>Accessible Cases</h3>
            <p>Cases available to your account</p>
          </div>

          <div className="overview-stat-card">
            <div className="overview-stat-icon">
              <FilePlus2 size={20} />
            </div>
            <span className="overview-stat-value">
              {loading || error ? '—' : stats.totalImages}
            </span>
            <h3>Uploaded Images</h3>
            <p>Images linked to accessible cases</p>
          </div>

          <div className="overview-stat-card">
            <div className="overview-stat-icon">
              <CheckCircle2 size={20} />
            </div>
            <span className="overview-stat-value">
              {loading || error ? '—' : stats.completedAnalyses}
            </span>
            <h3>Completed Analyses</h3>
            <p>Saved analysis runs</p>
          </div>
        </div>

        <div className="overview-content-grid">
          <DashboardCard
            icon={Database}
            title="Research Datasets"
            description="Research data access and de-identified imaging dataset workspace."
            buttonText="Open Research Data"
            onClick={() => navigate('/cases')}
          />

          <DashboardCard
            icon={Activity}
            title="Artery Analysis"
            description="Research-oriented segmentation and stenosis evaluation workflow."
            buttonText="Open Analysis"
            onClick={() => navigate('/artery-analysis')}
          />

          <DashboardCard
            icon={FileText}
            title="Research Reports"
            description="Access the available saved analysis report workspace."
            buttonText="View Reports"
            onClick={() => navigate('/reports')}
          />
        </div>

        <div className="overview-footer">
          <ShieldCheck size={16} />
          <span>
            Research access to de-identified datasets and research-specific
            endpoints must be configured separately from clinical records.
          </span>
        </div>
      </div>
    )
  }

  // RADIOLOGIST / CLINICIAN DASHBOARD
  if (role !== 'clinician') {
    return (
      <div>
        <RoleWelcome
          eyebrow="WORKSPACE"
          title="Account Access"
          description="Your account role does not currently have a configured dashboard."
        />
      </div>
    )
  }

  return (
    <div>
      <div className="overview-topbar">
        <div>
          <span className="overview-eyebrow">
            CLINICAL COMMAND CENTER
          </span>

          <h1>VascularAI Diagnostic Overview</h1>

          <p>
            Patient cases and stenosis analysis summaries from saved
            backend records.
          </p>
        </div>

        <button
          type="button"
          className="overview-primary-btn"
          onClick={() => navigate('/cases')}
        >
          <FilePlus2 size={17} />
          Open Patient Cases
        </button>
      </div>

      <div className="overview-welcome">
        <div>
          <div className="overview-live">
            <span />
            ARTERY ANALYSIS · RESEARCH OUTPUT
          </div>

          <h2>Integrated artery analysis</h2>

          <p>
            Run Baseline U-Net segmentation and stenosis detection
            independently on the same case image, then review their
            saved results together.
          </p>
        </div>

        <Activity size={54} className="overview-welcome-icon" />
      </div>

      {error && (
        <div className="login-error" role="alert">
          {error}
        </div>
      )}
      {loading && (
        <div className="overview-loading-message" role="status">
          Loading dashboard data…
        </div>
      )}

      <div className="overview-stat-grid">
        <div className="overview-stat-card">
          <div className="overview-stat-icon">
            <Users size={20} />
          </div>

          <span className="overview-stat-value">
            {loading || error ? '—' : stats.totalPatients}
          </span>

          <h3>Accessible Patients</h3>
          <p>Patient records available to your account</p>
        </div>

        <div className="overview-stat-card">
          <div
            className="overview-stat-icon"
            style={{
              background: 'rgba(16, 185, 129, 0.14)',
              color: '#34d399'
            }}
          >
            <CheckCircle2 size={20} />
          </div>

          <span
            className="overview-stat-value"
            style={{ color: '#34d399' }}
          >
            {loading || error ? '—' : stats.totalCases}
          </span>

          <h3>Imaging Cases</h3>
          <p>Cases currently accessible</p>
        </div>

        <div className="overview-stat-card">
          <div
            className="overview-stat-icon"
            style={{
              background: 'rgba(239, 68, 68, 0.14)',
              color: '#f87171'
            }}
          >
            <BellRing size={20} />
          </div>

          <span
            className="overview-stat-value"
            style={{ color: '#f87171' }}
          >
            {loading || error ? '—' : stats.totalImages}
          </span>

          <h3>Uploaded Images</h3>
          <p>Images linked to accessible cases</p>
        </div>

        <div className="overview-stat-card">
          <div
            className="overview-stat-icon"
            style={{
              background: 'rgba(245, 158, 11, 0.14)',
              color: '#fbbf24'
            }}
          >
            <Clock3 size={20} />
          </div>

          <span
            className="overview-stat-value"
            style={{ color: '#fbbf24' }}
          >
            {loading || error ? '—' : stats.completedAnalyses}
          </span>

          <h3>Completed Analyses</h3>
          <p>Saved analysis runs</p>
        </div>

        <div className="overview-stat-card">
          <div
            className="overview-stat-icon"
            style={{
              background: 'rgba(245, 158, 11, 0.14)',
              color: '#fbbf24'
            }}
          >
            <Clock3 size={20} />
          </div>

          <span
            className="overview-stat-value"
            style={{ color: '#fbbf24' }}
          >
            {loading || error ? '—' : stats.pendingCount}
          </span>

          <h3>Pending Angiograms</h3>
          <p>Awaiting scan acquisition</p>
        </div>

        <div className="overview-stat-card">
          <div
            className="overview-stat-icon"
            style={{
              background: 'rgba(239, 68, 68, 0.14)',
              color: '#f87171'
            }}
          >
            <BellRing size={20} />
          </div>

          <span
            className="overview-stat-value"
            style={{ color: '#f87171' }}
          >
            {loading || error ? '—' : stats.criticalCount}
          </span>

          <h3>High-Risk Results</h3>
          <p>Measured severe regions; review required</p>
        </div>
      </div>

      <div className="overview-content-grid">
        <div className="overview-panel">
          <div className="overview-panel-heading">
            <div>
              <h2>Patient Case Telemetry</h2>
              <p>
                Saved narrowing and risk status from available angiograms
              </p>
            </div>

            <button
              type="button"
              className="overview-text-btn"
              onClick={() => navigate('/cases')}
            >
              View All <ArrowRight size={14} />
            </button>
          </div>

          <div className="overview-table-scroll">
            <table className="overview-table">
              <thead>
                <tr>
                  <th>Case / Patient</th>
                  <th>Narrowing</th>
                  <th>AI Risk Profile</th>
                  <th>Status</th>
                </tr>
              </thead>

              <tbody>
                {cases.slice(0, 6).map(item => {
                  const scan = analyses[item.caseId]?.analysis
                  const narrowing =
                    scan?.stenosis?.narrowing_percentage
                  const severity = scan?.stenosis?.severity

                  return (
                    <tr
                      key={item.caseId}
                      onClick={() =>
                        navigate('/artery-analysis', {
                          state: { caseId: item.caseId }
                        })
                      }
                      style={{ cursor: 'pointer' }}
                    >
                      <td>
                        <strong>{item.patientId}</strong>

                        <div
                          style={{
                            fontSize: '11px',
                            color: '#64748b'
                          }}
                        >
                          {item.caseId} · {item.age}y/{item.gender}
                        </div>
                      </td>

                      <td
                        style={{
                          fontFamily: 'JetBrains Mono, monospace',
                          fontWeight: 700,
                          color: narrowing != null
                            ? '#38bdf8'
                            : '#64748b'
                        }}
                      >
                        {narrowing != null
                          ? `${narrowing}% (${severity})`
                          : '—'}
                      </td>

                      <td
                        style={{
                          fontSize: '12px',
                          color: '#cbd5e1'
                        }}
                      >
                        {item.riskFactors || 'Awaiting Scan'}
                      </td>

                      <td>
                        <span
                          className={`overview-status ${
                            (item.status || 'pending')
                              .toLowerCase()
                              .replace(/\s+/g, '-')
                          }`}
                        >
                          {item.status || 'Pending'}
                        </span>
                      </td>
                    </tr>
                  )
                })}

                {!loading && error && (
                  <tr>
                    <td colSpan="4" style={{ textAlign: 'center', padding: '24px' }}>
                      Case data could not be loaded.
                    </td>
                  </tr>
                )}

                {!loading && !error && cases.length === 0 && (
                  <tr>
                    <td
                      colSpan="4"
                      style={{
                        textAlign: 'center',
                        padding: '24px'
                      }}
                    >
                      No imaging cases available.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>

        <div
          className="overview-panel"
          style={{
            display: 'flex',
            flexDirection: 'column',
            gap: '12px'
          }}
        >
          <div
            className="overview-panel-heading"
            style={{ marginBottom: '4px' }}
          >
            <div>
              <h2>Diagnostic Pipeline Modules</h2>
              <p>Access the available clinical tools</p>
            </div>
          </div>

          {[
            {
              title: '1. Patients & Cases',
              desc: 'Create and manage patient records and imaging cases.',
              path: '/cases',
              tag: 'Case Management'
            },
            {
              title: '2. Artery Analysis',
              desc: 'Run segmentation and stenosis detection models.',
              path: '/artery-analysis',
              tag: 'Analysis'
            },
          ].map(mod => (
            <div
              key={mod.title}
              onClick={() => navigate(mod.path)}
              style={{
                background: '#0b1220',
                border: '1px solid #1e293b',
                borderRadius: '12px',
                padding: '14px 16px',
                cursor: 'pointer',
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                gap: '12px'
              }}
            >
              <div>
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '8px'
                  }}
                >
                  <Layers size={15} color="#38bdf8" />
                  <strong style={{ fontSize: '13.5px' }}>
                    {mod.title}
                  </strong>
                </div>

                <p
                  style={{
                    margin: '4px 0 0',
                    fontSize: '12px',
                    color: '#94a3b8'
                  }}
                >
                  {mod.desc}
                </p>
              </div>

              <span
                style={{
                  fontSize: '10.5px',
                  fontWeight: 700,
                  color: '#38bdf8',
                  background: 'rgba(56,189,248,0.1)',
                  padding: '4px 9px',
                  borderRadius: '999px',
                  whiteSpace: 'nowrap'
                }}
              >
                {mod.tag}
              </span>
            </div>
          ))}
        </div>
      </div>

      <div className="overview-footer">
        <ShieldCheck size={16} style={{ flexShrink: 0 }} />

        <span>
          AI-assisted geometric lumen measurements are for clinical
          decision support and research only. Final stenosis grading
          requires cardiologist verification.
        </span>
      </div>
    </div>
  )
}
