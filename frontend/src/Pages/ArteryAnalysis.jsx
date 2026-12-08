import { useEffect, useMemo, useState } from 'react'
import { useLocation } from 'react-router-dom'
import {
  Activity,
  ArrowLeft,
  CheckCircle2,
  Image as ImageIcon,
  LoaderCircle,
  Play
} from 'lucide-react'

import { apiGet, apiPost, fetchImageUrl } from '../Services/api'
import './ArteryAnalysis.css'

const INITIAL_STAGES = {
  preprocessing: { status: 'idle', message: 'Not run' },
  segmentation: { status: 'idle', message: 'Not run' },
  vessel: { status: 'idle', message: 'Not run' },
  stenosis: { status: 'idle', message: 'Not run' }
}

const SEGMENTATION_LABEL = 'baseline_unet_artery_mask'

function hasArtifact(run, artifactType) {
  return (run?.artifacts || []).some(
    artifact => artifact.artifact_type === artifactType
  )
}

function isSegmentationRun(run) {
  return (run.segments || []).some(
    segment => segment.label === SEGMENTATION_LABEL
  ) || run.error_message?.startsWith('Segmentation failed')
}

function isStenosisRun(run) {
  return hasArtifact(run, 'stenosis_mask') ||
    run.error_message?.startsWith('Analysis failed')
}

function latestRun(runs, predicate) {
  return runs.find(predicate) || null
}

function mergeRun(runs, run) {
  return [run, ...runs.filter(item => item.id !== run.id)]
    .sort((left, right) =>
      new Date(right.started_at || 0) - new Date(left.started_at || 0)
    )
}

function artifactPath(run, artifactType) {
  return `/analysis-runs/${encodeURIComponent(run.id)}/artifacts/${encodeURIComponent(artifactType)}`
}

function StatusPill({ stage }) {
  return (
    <span className={`artery-status artery-status-${stage.status}`}>
      {stage.status}
    </span>
  )
}

export default function ArteryAnalysis({ initialCaseId = '', caseData, onBack }) {
  const location = useLocation()
  const currentUser = (() => {
    try {
      return JSON.parse(localStorage.getItem('current_user') || 'null')
    } catch {
      return null
    }
  })()
  const canUploadImage = ['clinician', 'admin'].includes(currentUser?.role)
  const requestedCaseId = initialCaseId ||
    location.state?.caseId ||
    new URLSearchParams(location.search).get('caseId') ||
    ''

  const [cases, setCases] = useState([])
  const [caseId, setCaseId] = useState(requestedCaseId)
  const [images, setImages] = useState([])
  const [runs, setRuns] = useState([])
  const [imageId, setImageId] = useState('')
  const [selectedFile, setSelectedFile] = useState(null)
  const [result, setResult] = useState(null)
  const [stages, setStages] = useState(INITIAL_STAGES)
  const [loading, setLoading] = useState(true)
  const [loadingCase, setLoadingCase] = useState(false)
  const [processing, setProcessing] = useState(false)
  const [error, setError] = useState('')
  const [loadError, setLoadError] = useState('')

  const selectedCase = useMemo(
    () => cases.find(item => item.id === caseId) || caseData || null,
    [caseData, caseId, cases]
  )

  useEffect(() => {
    let active = true
    async function loadCases() {
      try {
        const [patients, caseRecords] = await Promise.all([
          apiGet('/patients'),
          apiGet('/cases')
        ])
        const patientById = new Map(
          patients.map(patient => [patient.id, patient])
        )
        const caseOptions = caseRecords.map(record => ({
          ...record,
          patient: patientById.get(record.patient_id) || null
        }))
        if (active) {
          setCases(caseOptions)
          setCaseId(current =>
            requestedCaseId || current || caseOptions[0]?.id || ''
          )
        }
      } catch (loadError) {
        if (active) setError(loadError.message)
      } finally {
        if (active) setLoading(false)
      }
    }
    loadCases()
    return () => { active = false }
  }, [requestedCaseId])

  useEffect(() => {
    if (!caseId) return undefined

    let active = true
    async function loadCaseData() {
      try {
        const [caseImages, caseRuns] = await Promise.all([
          apiGet(`/images?case_id=${encodeURIComponent(caseId)}`),
          apiGet(`/cases/${encodeURIComponent(caseId)}/analysis-runs`)
        ])
        if (active) {
          setImages(caseImages)
          setRuns(caseRuns)
        }
      } catch (requestError) {
        if (active) setLoadError(requestError.message)
      } finally {
        if (active) setLoadingCase(false)
      }
    }
    loadCaseData()
    return () => { active = false }
  }, [caseId])

  useEffect(() => {
    if (!imageId) return undefined

    let active = true
    const objectUrls = []

    async function loadSavedResults() {
      const imageRecord = images.find(image => image.id === imageId)
      if (!imageRecord) return

      const imageRuns = runs.filter(run => run.image_id === imageId)
      const segmentationRun = latestRun(
        imageRuns,
        run => run.status === 'completed' && isSegmentationRun(run)
      )
      const stenosisRun = latestRun(
        imageRuns,
        run => run.status === 'completed' && isStenosisRun(run)
      )
      const latestSegmentationAttempt = latestRun(imageRuns, isSegmentationRun)
      const latestStenosisAttempt = latestRun(imageRuns, isStenosisRun)
      const urls = {}

      const loadArtifact = async (run, artifactType) => {
        if (!run || !hasArtifact(run, artifactType)) return null
        const url = await fetchImageUrl(artifactPath(run, artifactType))
        objectUrls.push(url)
        return url
      }
      const loadPreprocessedPreview = async () => {
        try {
          const url = await fetchImageUrl(
            `/images/${encodeURIComponent(imageId)}/preprocessed`
          )
          objectUrls.push(url)
          return url
        } catch (requestError) {
          if (requestError.message.includes('Preprocessed image not found')) {
            return null
          }
          throw requestError
        }
      }

      try {
        urls.preprocessed = await loadPreprocessedPreview()
        urls.original = imageRecord.file_format === 'dcm'
          ? await loadArtifact(segmentationRun, 'artery_input_preview')
          : await fetchImageUrl(
              `/images/${encodeURIComponent(imageId)}/content`
            )
        if (urls.original && imageRecord.file_format !== 'dcm') {
          objectUrls.push(urls.original)
        }
        if (!urls.original) {
          urls.original = urls.preprocessed
        }

        urls.segmentationMask = await loadArtifact(
          segmentationRun,
          'artery_segmentation_mask'
        )
        urls.segmentationOverlay = await loadArtifact(
          segmentationRun,
          'artery_segmentation_overlay'
        )
        urls.segmentationProbability = await loadArtifact(
          segmentationRun,
          'artery_probability_map'
        )
        urls.centerline = await loadArtifact(
          segmentationRun,
          'artery_centerline'
        )
        urls.widthHeatmap = await loadArtifact(
          segmentationRun,
          'vessel_width_heatmap'
        )
        urls.stenosisMask = await loadArtifact(stenosisRun, 'stenosis_mask')
        urls.stenosisOverlay = await loadArtifact(
          stenosisRun,
          'localization_overlay'
        )
        urls.stenosisProbability = await loadArtifact(
          stenosisRun,
          'probability_map'
        )

        let vesselAnalysis = null
        if (segmentationRun && hasArtifact(segmentationRun, 'vessel_analysis')) {
          vesselAnalysis = await apiGet(
            artifactPath(segmentationRun, 'vessel_analysis')
          )
        }

        if (active) {
          setResult({
            image: imageRecord,
            segmentationRun,
            stenosisRun,
            latestSegmentationAttempt,
            latestStenosisAttempt,
            vesselAnalysis,
            urls
          })
        }
      } catch (requestError) {
        objectUrls.forEach(URL.revokeObjectURL)
        if (active) setLoadError(requestError.message)
      }
    }

    loadSavedResults()
    return () => {
      active = false
      objectUrls.forEach(URL.revokeObjectURL)
    }
  }, [imageId, images, runs])

  const updateStage = (name, stage) => {
    setStages(current => ({ ...current, [name]: stage }))
  }

  const runAnalysis = async event => {
    event.preventDefault()
    if (!caseId || (!selectedFile && !imageId)) return

    setError('')
    setLoadError('')
    setResult(null)
    setProcessing(true)
    setStages(INITIAL_STAGES)

    let selectedImageId = imageId
    if (selectedFile) {
      try {
        const formData = new FormData()
        formData.append('file', selectedFile)
        formData.append('case_id', caseId)
        const uploaded = await apiPost('/images', formData)
        selectedImageId = uploaded.id
        setImages(current => [uploaded, ...current.filter(item => item.id !== uploaded.id)])
        setImageId(uploaded.id)
        setResult(null)
        setSelectedFile(null)
      } catch (uploadError) {
        setError(uploadError.message)
        setProcessing(false)
        return
      }
    }

    let preprocessingSucceeded = false
    updateStage('preprocessing', {
      status: 'running',
      message: 'Creating normalized grayscale input for stenosis inference'
    })
    try {
      await apiPost(
        `/images/${encodeURIComponent(selectedImageId)}/preprocess`,
        {}
      )
      preprocessingSucceeded = true
      updateStage('preprocessing', {
        status: 'completed',
        message: 'Normalized grayscale preview is ready'
      })
    } catch (preprocessingError) {
      updateStage('preprocessing', {
        status: 'failed',
        message: preprocessingError.message
      })
    }

    let segmentationRun = null
    updateStage('segmentation', {
      status: 'running',
      message: 'Running Baseline U-Net on the original angiogram'
    })
    try {
      const prediction = await apiPost(
        `/images/${encodeURIComponent(selectedImageId)}/segment`,
        {}
      )
      segmentationRun = await apiGet(
        `/analysis-runs/${encodeURIComponent(prediction.analysis_run_id)}`
      )
      setRuns(current => mergeRun(current, segmentationRun))
      updateStage('segmentation', {
        status: 'completed',
        message: 'Baseline U-Net mask saved'
      })
    } catch (segmentationError) {
      updateStage('segmentation', {
        status: 'failed',
        message: segmentationError.message
      })
    }

    if (segmentationRun) {
      updateStage('vessel', {
        status: 'running',
        message: 'Analyzing the saved Baseline U-Net mask'
      })
      try {
        const vesselResult = await apiPost(
          `/images/${encodeURIComponent(selectedImageId)}/analysis-runs/${encodeURIComponent(segmentationRun.id)}/vessel-analysis`,
          {}
        )
        const updatedRun = await apiGet(
          `/analysis-runs/${encodeURIComponent(segmentationRun.id)}`
        )
        setRuns(current => mergeRun(current, updatedRun))
        updateStage('vessel', {
          status: vesselResult.status,
          message: vesselResult.measurement_available
            ? `${vesselResult.centerline_pixels} centerline pixels · widths in pixels`
            : 'No centerline or diameter measurement available'
        })
      } catch (vesselError) {
        updateStage('vessel', {
          status: 'failed',
          message: vesselError.message
        })
      }
    } else {
      updateStage('vessel', {
        status: 'unavailable',
        message: 'Requires a successful Baseline U-Net segmentation'
      })
    }

    if (preprocessingSucceeded) {
      updateStage('stenosis', {
        status: 'running',
        message: 'Running stenosis model on the normalized original angiogram'
      })
      try {
        const prediction = await apiPost(
          `/images/${encodeURIComponent(selectedImageId)}/predict`,
          {}
        )
        const stenosisRun = await apiGet(
          `/analysis-runs/${encodeURIComponent(prediction.analysis_run_id)}`
        )
        setRuns(current => mergeRun(current, stenosisRun))
        updateStage('stenosis', {
          status: 'completed',
          message: 'Stenosis output saved from the original angiogram input'
        })
      } catch (stenosisError) {
        updateStage('stenosis', {
          status: 'failed',
          message: stenosisError.message
        })
      }
    } else {
      updateStage('stenosis', {
        status: 'unavailable',
        message: 'Requires successful grayscale preprocessing'
      })
    }

    try {
      const refreshedRuns = await apiGet(
        `/cases/${encodeURIComponent(caseId)}/analysis-runs`
      )
      setRuns(refreshedRuns)
    } catch (refreshError) {
      setLoadError(`Analysis finished, but saved history could not be refreshed: ${refreshError.message}`)
    }
    setProcessing(false)
  }

  const handleCaseChange = event => {
    setCaseId(event.target.value)
    setImageId('')
    setSelectedFile(null)
    setImages([])
    setRuns([])
    setResult(null)
    setStages(INITIAL_STAGES)
    setLoadError('')
    setLoadingCase(true)
  }

  const handleFileChange = event => {
    setSelectedFile(event.target.files?.[0] || null)
    setImageId('')
    setResult(null)
    setStages(INITIAL_STAGES)
  }

  const currentStages = Object.entries(stages)

  return (
    <div className="artery-analysis">
      <header className="artery-analysis-heading">
        <div>
          {onBack && (
            <button type="button" className="artery-back-button" onClick={onBack}>
              <ArrowLeft size={15} /> Back to Patients & Cases
            </button>
          )}
          <span className="eyebrow">CASE-SCOPED · INDEPENDENT MODEL RUNS</span>
          <h1>Artery Analysis</h1>
          {selectedCase && (
            <p className="artery-patient-label">
              Patient: {selectedCase.patient?.patient_code || selectedCase.patientId || 'Patient unavailable'}
            </p>
          )}
          <p>
            Review Baseline U-Net segmentation, mask-based vessel analysis, and
            independent stenosis detection for one angiogram.
          </p>
        </div>
        {result && (result.segmentationRun || result.stenosisRun) && (
          <span className="artery-saved-badge">
            <CheckCircle2 size={15} /> Results saved to the selected case
          </span>
        )}
      </header>

      {error && <div className="login-error" role="alert">{error}</div>}
      {loadError && <div className="login-error" role="alert">{loadError}</div>}

      <section className="artery-control-card">
        <div className="artery-section-heading">
          <Activity size={19} />
          <div>
            <h2>Select a case and angiogram</h2>
            <p>
              {canUploadImage
                ? 'Upload an image or choose one already associated with this case.'
                : 'Choose an existing angiogram associated with this approved case.'}
            </p>
          </div>
        </div>
        <form className="artery-controls" onSubmit={runAnalysis}>
          <label>
            <span>Patient case</span>
            <select
              value={caseId}
              onChange={handleCaseChange}
              disabled={loading || processing || cases.length === 0}
              required
            >
              <option value="">Select a case</option>
              {cases.map(item => (
                <option key={item.id} value={item.id}>
                  {item.patient?.patient_code || 'Patient unavailable'} · {item.id.slice(0, 8)}
                </option>
              ))}
            </select>
          </label>
          <label>
            <span>Existing angiogram</span>
            <select
              value={imageId}
              onChange={event => {
                setImageId(event.target.value)
                setSelectedFile(null)
                setResult(null)
                setStages(INITIAL_STAGES)
              }}
              disabled={!caseId || loadingCase || processing || images.length === 0}
            >
              <option value="">Select an uploaded image</option>
              {images.map(image => (
                <option key={image.id} value={image.id}>
                  {image.original_filename} · {new Date(image.uploaded_at).toLocaleDateString()}
                </option>
              ))}
            </select>
          </label>
          {canUploadImage && (
            <label className="artery-file-control">
              <span>Or upload a new angiogram</span>
              <input
                type="file"
                accept=".png,.jpg,.jpeg,.dcm"
                onChange={handleFileChange}
                disabled={!caseId || processing}
              />
            </label>
          )}
          <button
            type="submit"
            className="overview-primary-btn"
            disabled={!caseId || processing || (!imageId && !selectedFile)}
          >
            {processing
              ? <><LoaderCircle size={16} className="artery-spinner" /> Running available stages…</>
              : <><Play size={16} /> Run artery analysis</>}
          </button>
        </form>
        {selectedFile && (
          <p className="artery-selected-file">
            Selected: {selectedFile.name}
          </p>
        )}
        {!loading && cases.length === 0 && (
          <p className="artery-muted">Create a patient and case before running an analysis.</p>
        )}
      </section>

      <section className="artery-status-card" aria-live="polite">
        <div className="artery-section-heading">
          <Activity size={19} />
          <div>
            <h2>Workflow status</h2>
            <p>
              Baseline U-Net uses the original RGB image (threshold 0.50).
              Stenosis uses normalized grayscale 512 × 512 input (threshold 0.90);
              it does not receive the segmentation mask.
            </p>
          </div>
        </div>
        <div className="artery-stage-grid">
          {currentStages.map(([name, stage], index) => (
            <div className="artery-stage" key={name}>
              <div className="artery-stage-title">
                <span>{index + 1}. {name === 'vessel' ? 'Vessel analysis' : name[0].toUpperCase() + name.slice(1)}</span>
                <StatusPill stage={stage} />
              </div>
              <p>{stage.message}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="artery-results-card">
        <div className="artery-section-heading">
          <ImageIcon size={19} />
          <div>
            <h2>Combined results</h2>
            <p>
              {result?.image?.original_filename || images.find(image => image.id === imageId)?.original_filename || 'Select an image to view saved results.'}
            </p>
          </div>
        </div>

        {result ? (
          <>
            <div className="artery-run-metadata">
              <span>Case: {result.segmentationRun?.case_id || result.stenosisRun?.case_id || caseId}</span>
              <span>Image: {result.image.id}</span>
              <span>Segmentation run: {result.segmentationRun?.id || 'Unavailable'}</span>
              <span>Stenosis run: {result.stenosisRun?.id || 'Unavailable'}</span>
            </div>
            <div className="artery-results-grid">
              <figure>
                <figcaption>Original angiogram</figcaption>
                {result.urls.original
                  ? <img src={result.urls.original} alt="Original uploaded angiogram" />
                  : <div className="artery-image-placeholder">Original image preview unavailable</div>}
              </figure>
              <figure>
                <figcaption>Preprocessed grayscale image</figcaption>
                {result.urls.preprocessed
                  ? <img src={result.urls.preprocessed} alt="Preprocessed normalized grayscale angiogram" />
                  : <div className="artery-image-placeholder">Preprocessing preview unavailable</div>}
              </figure>
              <figure>
                <figcaption>Predicted artery segmentation mask</figcaption>
                {result.urls.segmentationMask
                  ? <img src={result.urls.segmentationMask} alt="Baseline U-Net artery mask" />
                  : <div className="artery-image-placeholder">Segmentation result unavailable</div>}
              </figure>
              <figure>
                <figcaption>Segmentation overlay</figcaption>
                {result.urls.segmentationOverlay
                  ? <img src={result.urls.segmentationOverlay} alt="Artery segmentation overlay" />
                  : <div className="artery-image-placeholder">Segmentation overlay unavailable</div>}
              </figure>
              <figure>
                <figcaption>Vessel centerline</figcaption>
                {result.urls.centerline
                  ? <img src={result.urls.centerline} alt="Centerline derived from the artery mask" />
                  : <div className="artery-image-placeholder">Centerline unavailable</div>}
              </figure>
              <figure>
                <figcaption>Vessel width heatmap</figcaption>
                {result.urls.widthHeatmap
                  ? <img src={result.urls.widthHeatmap} alt="Pixel-width heatmap derived from the artery mask" />
                  : <div className="artery-image-placeholder">Vessel width analysis unavailable</div>}
              </figure>
              <figure>
                <figcaption>Stenosis localization</figcaption>
                {result.urls.stenosisOverlay
                  ? <img src={result.urls.stenosisOverlay} alt="Stenosis regions localized on the angiogram" />
                  : <div className="artery-image-placeholder">Stenosis localization unavailable</div>}
              </figure>
              <figure>
                <figcaption>Predicted stenosis mask</figcaption>
                {result.urls.stenosisMask
                  ? <img src={result.urls.stenosisMask} alt="Stenosis model prediction mask" />
                  : <div className="artery-image-placeholder">Stenosis mask unavailable</div>}
              </figure>
              <figure>
                <figcaption>Stenosis probability map</figcaption>
                {result.urls.stenosisProbability
                  ? <img src={result.urls.stenosisProbability} alt="Stenosis model probability map" />
                  : <div className="artery-image-placeholder">Stenosis probability map unavailable</div>}
              </figure>
            </div>

            <div className="artery-metrics-grid">
              <article>
                <h3>Vessel analysis</h3>
                {result.vesselAnalysis ? (
                  <>
                    <p>Status: {result.vesselAnalysis.status}</p>
                    <p>Centerline pixels: {result.vesselAnalysis.centerline_pixels}</p>
                    <p>Mask pixels: {result.vesselAnalysis.mask_pixels}</p>
                    <p>
                      Width range (px): {result.vesselAnalysis.measurement_available
                        ? `${result.vesselAnalysis.minimum_width_px} – ${result.vesselAnalysis.maximum_width_px}`
                        : 'Unavailable'}
                    </p>
                    <p>Median width (px): {result.vesselAnalysis.median_width_px ?? 'Unavailable'}</p>
                    <small>{result.vesselAnalysis.note}</small>
                  </>
                ) : (
                  <p>Vessel measurements are not available for this segmentation run.</p>
                )}
              </article>
              <article>
                <h3>Stenosis findings</h3>
                {result.stenosisRun ? (
                  Array.isArray(result.stenosisRun.stenosis_findings) ? (
                    result.stenosisRun.stenosis_findings.length ? (
                      <ul>
                        {result.stenosisRun.stenosis_findings.map((finding, index) => {
                          const regionMatch = finding.segment_location?.match(/^region-(\d+)$/i)
                          const details = finding.measurement_details || {}
                          const hasDiameterMeasurement =
                            details.minimum_diameter_pixels != null ||
                            details.reference_diameter_pixels != null

                          return (
                            <li key={finding.id || `${finding.segment_location || 'region'}-${index}`}>
                              <strong>
                                {regionMatch
                                  ? `Region ${regionMatch[1]}`
                                  : finding.segment_location || `Region ${index + 1}`}
                              </strong>
                              <div className="artery-stenosis-values">
                                <span>
                                  Narrowing percentage:{' '}
                                  {finding.stenosis_percentage == null ||
                                  finding.stenosis_percentage === '' ||
                                  !Number.isFinite(Number(finding.stenosis_percentage))
                                    ? 'Unavailable'
                                    : `${finding.stenosis_percentage}%`}
                                </span>
                                <span>Severity: {finding.severity || 'Unavailable'}</span>
                              </div>
                              {hasDiameterMeasurement ? (
                                <small>
                                  {details.minimum_diameter_pixels ?? 'Unavailable'} px minimum ·{' '}
                                  {details.reference_diameter_pixels ?? 'Unavailable'} px reference
                                </small>
                              ) : (
                                <small>Experimental measurement unavailable</small>
                              )}
                            </li>
                          )
                        })}
                      </ul>
                    ) : (
                      <p>No stenosis regions were detected in the saved run.</p>
                    )
                  ) : (
                    <p>Stenosis findings are unavailable for this saved run.</p>
                  )
                ) : (
                  <p>Stenosis results are unavailable for this image.</p>
                )}
              </article>
            </div>

            <p className="artery-disclaimer">
              Vessel widths and stenosis measurements are experimental pixel-based outputs,
              not clinically validated diagnoses. No physical calibration is applied.
            </p>
          </>
        ) : (
          <div className="artery-empty-results">
            <ImageIcon size={28} />
            <p>
              {imageId
                ? 'No saved analysis is available for this image yet.'
                : 'Choose or upload an angiogram to view combined analysis results.'}
            </p>
          </div>
        )}
      </section>

      {result && (
        <section className="artery-history-card">
          <h2>Saved model execution status</h2>
          <div className="artery-history-grid">
            <div>
              <strong>Baseline U-Net</strong>
              <span>{result.latestSegmentationAttempt?.status || 'Not run'}</span>
              <small>{result.latestSegmentationAttempt?.completed_at || result.latestSegmentationAttempt?.error_message || result.segmentationRun?.started_at || 'No saved execution'}</small>
            </div>
            <div>
              <strong>Stenosis model</strong>
              <span>{result.latestStenosisAttempt?.status || 'Not run'}</span>
              <small>{result.latestStenosisAttempt?.completed_at || result.latestStenosisAttempt?.error_message || result.stenosisRun?.started_at || 'No saved execution'}</small>
            </div>
          </div>
        </section>
      )}
    </div>
  )
}
