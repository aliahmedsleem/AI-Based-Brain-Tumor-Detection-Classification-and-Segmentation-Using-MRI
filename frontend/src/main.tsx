import React, { useState, useRef } from 'react'
import { createRoot } from 'react-dom/client'
import {
  Activity, Brain, LayoutDashboard, Scan, FileText, Settings,
  UploadCloud, ShieldCheck, Database, AlertCircle, ZoomIn, ZoomOut, RotateCcw,
} from 'lucide-react'
import './style.css'

type StudyMetadata = {
  study_id: string
  filename: string
  source_modality?: string | null
  shape: number[]
  original_shape: number[]
  volume_count: number
  selected_volume: number
  notice: string | null
  voxel_spacing_mm: number[]
  analysis_available: false
  orientation: string
  previews: Record<'sagittal' | 'coronal' | 'axial', string>
  slice_indices: Record<'sagittal' | 'coronal' | 'axial', number>
}

type Plane = 'sagittal' | 'coronal' | 'axial'
type View = { zoom: number; x: number; y: number; brightness: number; contrast: number }
const defaultView = (): View => ({ zoom: 1, x: 0, y: 0, brightness: 100, contrast: 100 })

const items = [
  { name: 'Dashboard', icon: LayoutDashboard },
  { name: 'MRI Analysis', icon: Scan },
  { name: 'Studies', icon: Database },
  { name: '2D Classification', icon: Brain },
  { name: 'Model Performance', icon: Brain },
  { name: 'Model Registry', icon: Brain },
  { name: 'Reports', icon: FileText },
  { name: 'Settings', icon: Settings },
]

async function parseApiResponse(response: Response, fallback: string) {
  const raw = await response.text()
  let body: any
  try {
    body = JSON.parse(raw)
  } catch {
    throw new Error(response.ok
      ? 'Server returned an invalid response.'
      : `Server error (HTTP ${response.status}). Check the FastAPI terminal for details.`)
  }
  if (!response.ok) {
    const detail = body?.detail
    throw new Error(typeof detail === 'string' ? detail : fallback)
  }
  return body
}

type ClassificationResult = {
  predicted_class: string
  class_scores: Record<string, number>
  notice: string
}
const classNames: Record<string, string> = {
  glioma: 'Glioma', meningioma: 'Meningioma', no_tumor: 'No tumor predicted', pituitary: 'Pituitary tumor'
}

function ModelRegistryPanel() {
  const [models, setModels] = useState<any[]>([])
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  async function refresh() {
    setBusy(true)
    setError('')
    try {
      const response = await fetch('/api/ai/models')
      if (!response.ok) throw new Error('Unable to load model inventory')
      const data = await response.json()
      setModels(data.models)
    } catch (err) {
      setModels([])
      setError(err instanceof Error ? err.message : 'Inventory unavailable')
    } finally { setBusy(false) }
  }
  return <section className="panel">
    <h2>Model Registry</h2>
    <p>Local research models. Checkpoint presence does not establish inference readiness or clinical validity.</p>
    <button disabled={busy} onClick={refresh}>{busy ? 'Checking…' : 'Load / Refresh Models'}</button>
    {error && <p role="alert">{error}</p>}
    {models.map(model => <article key={model.id} className="report-document">
      <h3>{model.architecture}</h3>
      <dl className="report-details">
        <div><dt>Task</dt><dd>{model.task}</dd></div>
        <div><dt>Checkpoint</dt><dd>{model.checkpoint_present ? 'Present — unverified' : 'Missing'}</dd></div>
        <div><dt>Size</dt><dd>{model.checkpoint_bytes == null ? 'Unavailable' : (model.checkpoint_bytes / 1048576).toFixed(2) + ' MiB'}</dd></div>
        <div><dt>Requested device</dt><dd>{model.requested_device}</dd></div>
        <div><dt>Input</dt><dd>{model.input_formats.join(', ')}</dd></div>
        <div><dt>Clinical validation</dt><dd>Not established</dd></div>
      </dl>
    </article>)}
  </section>
}

function ModelPerformancePanel() {
  const [data, setData] = useState<any>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  async function refresh() {
    setLoading(true)
    setError('')
    setData(null)
    try {
      const response = await fetch('/api/ai/classifier-performance')
      setData(await parseApiResponse(response, 'Unable to load model performance'))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load performance')
    } finally { setLoading(false) }
  }
  const metrics = data?.metrics
  const pct = (value: number) => Number.isFinite(value) ? (value * 100).toFixed(2) + '%' : 'Unavailable'
  return <section className="panel">
    <h2>Model Performance</h2>
    <p>EfficientNet-B0 — actual local training artifacts only.</p>
    <button className="primary" disabled={loading} onClick={refresh}>{loading ? 'Checking…' : 'Load / Refresh Results'}</button>
    {error && <p role="alert">{error}</p>}
    {data && !data.available && <p>{data.reason}</p>}
    {data?.available && metrics && <article className="report-document">
      <p className="report-warning">Research only. Clinical validity not established.</p>
      <p>Evaluation scope: {metrics.evaluation_scope}</p>
      <div className="report-stats">
        <div><span>Test accuracy</span><strong>{pct(metrics.test_accuracy)}</strong></div>
        <div><span>Test macro F1</span><strong>{pct(metrics.test_macro_f1)}</strong></div>
        <div><span>Best validation F1</span><strong>{pct(metrics.best_validation_macro_f1)}</strong></div>
      </div>
      <h3>Per-class performance</h3>
      <div style={{overflowX:'auto'}}><table><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead><tbody>
      {metrics.classes.map((label: string) => <tr key={label}><td>{classNames[label] || label}</td><td>{pct(metrics.per_class[label].precision)}</td><td>{pct(metrics.per_class[label].recall)}</td><td>{pct(metrics.per_class[label].f1)}</td><td>{metrics.per_class[label].support}</td></tr>)}
      </tbody></table></div>
      <h3>Confusion matrix</h3><p>Rows: true class. Columns: predicted class.</p>
      <div style={{overflowX:'auto'}}><table><thead><tr><th>True / Predicted</th>{metrics.classes.map((label: string) => <th key={label}>{classNames[label] || label}</th>)}</tr></thead><tbody>
      {metrics.confusion_matrix.map((row: number[], i: number) => <tr key={i}><th>{classNames[metrics.classes[i]] || metrics.classes[i]}</th>{row.map((value,j) => <td key={j}>{value}</td>)}</tr>)}
      </tbody></table></div>
      <h3>Validation macro F1 by epoch</h3>
      {data.history.map((entry: any) => <div key={entry.epoch}><label>Epoch {entry.epoch}: {pct(entry.validation_macro_f1)}</label><progress style={{width:'100%'}} max={1} value={entry.validation_macro_f1}/></div>)}
      <h3>Training loss history</h3>
      <dl className="report-details">{data.history.map((entry: any) => <div key={entry.epoch}><dt>Epoch {entry.epoch}</dt><dd>{Number(entry.train_batch_weighted_loss).toFixed(4)}</dd></div>)}</dl>
    </article>}
  </section>
}

function ClassificationPanel() {
  const [image, setImage] = useState<File | null>(null)
  const [confirmed, setConfirmed] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [prediction, setPrediction] = useState<ClassificationResult | null>(null)
  async function classify() {
    if (!image || !confirmed || busy) return
    setBusy(true)
    setPrediction(null)
    setError('')
    try {
      const data = new FormData()
      data.append('file', image)
      const response = await fetch('/api/ai/classify-image?mri_confirmed=true', {method: 'POST', body: data})
      setPrediction(await parseApiResponse(response, 'Classification failed'))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Classification failed')
    } finally {
      setBusy(false)
    }
  }
  return <section className="panel report-page">
    <div className="panel-heading"><div><h2>2D MRI Classification</h2><p>Independent image-level research analysis (PNG or JPEG).</p></div></div>
    <input type="file" accept="image/png,image/jpeg" disabled={busy} onChange={event => {
      setImage(event.target.files?.[0] || null); setConfirmed(false); setPrediction(null); setError('')
    }}/>
    <p><label><input type="checkbox" checked={confirmed} disabled={!image || busy} onChange={event => {setConfirmed(event.target.checked); setPrediction(null)}}/> I confirm this is an appropriate MRI image for the trained classifier.</label></p>
    <button className="primary" disabled={!image || !confirmed || busy} onClick={classify}>{busy ? 'Analyzing…' : 'Classify MRI'}</button>
    {error && <p className="error" role="alert">{error}</p>}
    {prediction && <article className="report-document">
      <div className="report-topline"><Brain size={30}/><div><strong>NeuroScope AI</strong><span>2D MRI Classification Report</span></div></div>
      <p className="report-warning">RESEARCH USE ONLY — Not a clinical diagnosis.</p>
      <p><b>Source image:</b> {image?.name}</p>
      <h3>AI Findings</h3>
      <p><b>Predicted image class:</b> {classNames[prediction.predicted_class] || 'Unknown'}</p>
      <h4>Uncalibrated model scores</h4>
      <dl className="report-details">{Object.entries(prediction.class_scores).map(([label, score]) => <div key={label}><dt>{classNames[label] || label}</dt><dd>{(score * 100).toFixed(2)}%</dd></div>)}</dl>
      <p>{prediction.notice}</p>
      <p>3D tumor size and anatomical location are not assessed in this report. No automatic linkage to another study.</p>
      <button className="secondary" onClick={() => window.print()}>Print / Save as PDF</button>
    </article>}
  </section>
}

function App() {
  const [page, setPage] = useState('Dashboard')
  const [file, setFile] = useState<File | null>(null)
  const [result, setResult] = useState<StudyMetadata | null>(null)
  const [busy, setBusy] = useState(false)
  const sliceRequests = useRef<Partial<Record<Plane, AbortController>>>({})
  const [error, setError] = useState('')
  const [studyLabel, setStudyLabel] = useState('')
  const [studyNote, setStudyNote] = useState('')
  const [reportData, setReportData] = useState<any>(null)
  const [sliceClassBusy, setSliceClassBusy] = useState(false)
  const [sliceClassError, setSliceClassError] = useState('')
  const [sliceClassResult, setSliceClassResult] = useState<any>(null)
  const [sliceClassConfirmed, setSliceClassConfirmed] = useState(false)
  const [reportBusy, setReportBusy] = useState(false)
  const [reportError, setReportError] = useState('')
  const [referenceFile, setReferenceFile] = useState<File | null>(null)
  const [referenceBusy, setReferenceBusy] = useState(false)
  const [referenceResult, setReferenceResult] = useState<any>(null)
  const [atlasFile, setAtlasFile] = useState<File | null>(null)
  const [atlasMapping, setAtlasMapping] = useState('')
  const [atlasReviewed, setAtlasReviewed] = useState(false)
  const [atlasBusy, setAtlasBusy] = useState(false)
  const [atlasResult, setAtlasResult] = useState<any>(null)
  const [volumeIndex, setVolumeIndex] = useState(0)
  const [sessionMessage, setSessionMessage] = useState('')
  const [preprocessSummary, setPreprocessSummary] = useState<{nonzero_voxels:number; normalized_mean:number; normalized_std:number; clipping_percentiles:number[]} | null>(null)
  const [preprocessBusy, setPreprocessBusy] = useState(false)
  const [segmentBusy, setSegmentBusy] = useState(false)
  const [segmentation, setSegmentation] = useState<{segmented_voxels:number; estimated_mask_volume_ml:number; notice:string} | null>(null)
  const [confirmFlair, setConfirmFlair] = useState(false)
  const [showOverlay, setShowOverlay] = useState(true)
  const [overlayOpacity, setOverlayOpacity] = useState(55)
  const [views, setViews] = useState<Record<Plane, View>>({ sagittal: defaultView(), coronal: defaultView(), axial: defaultView() })
  const drag = useRef<{ plane: Plane; x: number; y: number } | null>(null)
  function updateView(plane: Plane, patch: Partial<View>) {
    setViews(previous => ({ ...previous, [plane]: { ...previous[plane], ...patch } }))
  }

  async function classifyActiveSlice() {
    if (!result || !sliceClassConfirmed || sliceClassBusy) return
    setSliceClassBusy(true)
    setSliceClassError('')
    setSliceClassResult(null)
    setReportData(null)
    try {
      const response = await fetch(`/api/studies/${encodeURIComponent(result.study_id)}/ai/classify-slice?index=${result.slice_indices.axial}&research_confirmed=true`, {method: 'POST'})
      setSliceClassResult(await parseApiResponse(response, 'Slice classification failed'))
    } catch (err) {
      setSliceClassError(err instanceof Error ? err.message : 'Slice classification failed')
    } finally {
      setSliceClassBusy(false)
    }
  }

  async function inspect() {
    if (!file || sliceClassBusy) return
    setSliceClassResult(null)
    setSliceClassError('')
    setSliceClassConfirmed(false)
    Object.values(sliceRequests.current).forEach(controller => controller?.abort())
    setBusy(true)
    setError('')
    setResult(null)
    setSegmentation(null)
    setReportData(null)
    setReferenceResult(null)
    setReferenceFile(null)
    setShowOverlay(true)
    setViews({ sagittal: defaultView(), coronal: defaultView(), axial: defaultView() })
    const data = new FormData()
    data.append('file', file)
    try {
      const response = await fetch(`/api/studies/inspect?volume_index=${volumeIndex}`, { method: 'POST', body: data })
      const body = await parseApiResponse(response, 'MRI inspection failed')
      setResult(body as StudyMetadata)
      setPreprocessSummary(null)
      setStudyLabel(file.name)
      setStudyNote('')
      setSessionMessage('')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unexpected error')
    } finally {
      setBusy(false)
    }
  }

  async function changeSlice(plane: Plane, index: number, overlay = showOverlay, opacity = overlayOpacity) {
    if (!result) return
    const studyId = result.study_id
    sliceRequests.current[plane]?.abort()
    const controller = new AbortController()
    sliceRequests.current[plane] = controller
    setError('')
    setResult(previous => previous ? { ...previous, slice_indices: { ...previous.slice_indices, [plane]: index } } : null)
    try {
      const url = `/api/studies/${encodeURIComponent(studyId)}/slice/${plane}?index=${index}&overlay=${overlay}&opacity=${opacity / 100}`
      const response = await fetch(url, { signal: controller.signal })
      const body = await parseApiResponse(response, 'Unable to render MRI slice')
      if (controller.signal.aborted) return
      setResult(previous => previous?.study_id === studyId
        ? { ...previous, previews: { ...previous.previews, [plane]: body.preview } }
        : previous)
    } catch (err) {
      if (controller.signal.aborted) return
      setError(err instanceof Error ? err.message : 'Slice rendering failed')
    }
  }

  async function runPreprocessing() {
    if (!result) return
    setPreprocessBusy(true)
    setError('')
    try {
      const response = await fetch(`/api/studies/${encodeURIComponent(result.study_id)}/preprocess/summary`, { method: 'POST' })
      const body = await parseApiResponse(response, 'Preprocessing failed')
      setPreprocessSummary(body)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Preprocessing failed')
    } finally {
      setPreprocessBusy(false)
    }
  }

  async function refreshOverlay(next: boolean, opacity = overlayOpacity) {
    if (!result || !segmentation) return
    setShowOverlay(next)
    setOverlayOpacity(opacity)
    const studyId = result.study_id
    Object.values(sliceRequests.current).forEach(controller => controller?.abort())
    try {
      const planes: Plane[] = ['axial', 'coronal', 'sagittal']
      const images = await Promise.all(planes.map(async plane => {
        const index = result.slice_indices[plane]
        const response = await fetch(`/api/studies/${encodeURIComponent(studyId)}/slice/${plane}?index=${index}&overlay=${next}&opacity=${opacity / 100}`)
        const body = await parseApiResponse(response, 'Unable to update overlay')
        return [plane, body.preview] as const
      }))
      setResult(previous => previous?.study_id === studyId ? {
        ...previous, previews: { ...previous.previews, ...Object.fromEntries(images) }
      } : previous)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to toggle overlay')
    }
  }

  async function localizeAtlas() {
    if (!result || !segmentation || !atlasFile || !atlasReviewed) return
    setAtlasBusy(true)
    setReportError('')
    try {
      const form = new FormData()
      form.append('file', atlasFile)
      form.append('labels_json', atlasMapping)
      form.append('registration_verified', 'true')
      const response = await fetch(`/api/studies/${encodeURIComponent(result.study_id)}/ai/localize-atlas`, {method: 'POST', body: form})
      const body = await parseApiResponse(response, 'Atlas localization failed')
      setAtlasResult(body)
      setReportData(null)
    } catch (err) {
      setReportError(err instanceof Error ? err.message : 'Atlas localization failed')
    } finally {
      setAtlasBusy(false)
    }
  }

  async function compareReference() {
    if (!result || !segmentation || !referenceFile) return
    setReferenceBusy(true)
    setReportError('')
    const form = new FormData()
    form.append('file', referenceFile)
    try {
      const response = await fetch(`/api/studies/${encodeURIComponent(result.study_id)}/ai/compare-reference`, {method: 'POST', body: form})
      const body = await parseApiResponse(response, 'Ground truth comparison failed')
      setReferenceResult(body)
      setReportData(null)
    } catch (err) {
      setReportError(err instanceof Error ? err.message : 'Ground truth comparison failed')
    } finally {
      setReferenceBusy(false)
    }
  }

  async function loadResearchReport() {
    if (!result || !segmentation) return
    setReportBusy(true)
    setReportError('')
    try {
      const response = await fetch(`/api/studies/${encodeURIComponent(result.study_id)}/ai/report`)
      const body = await parseApiResponse(response, 'Unable to load research report')
      setReportData(body)
    } catch (err) {
      setReportError(err instanceof Error ? err.message : 'Report loading failed')
    } finally {
      setReportBusy(false)
    }
  }

  async function exportMask() {
    if (!result || !segmentation) return
    setError('')
    try {
      const response = await fetch(`/api/studies/${encodeURIComponent(result.study_id)}/ai/mask.nii.gz`)
      if (!response.ok) {
        await parseApiResponse(response, 'Unable to export NIfTI mask')
        return
      }
      const blob = await response.blob()
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.download = 'neuroscope_whole_tumor_mask.nii.gz'
      link.click()
      setTimeout(() => URL.revokeObjectURL(url), 1000)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'NIfTI export failed')
    }
  }

  async function exportReport() {
    if (!result || !segmentation) return
    setError('')
    try {
      const response = await fetch(`/api/studies/${encodeURIComponent(result.study_id)}/ai/report`)
      const body = await parseApiResponse(response, 'Unable to export research report')
      const blob = new Blob([JSON.stringify(body, null, 2)], { type: 'application/json' })
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.download = 'neuroscope_research_report.json'
      link.click()
      URL.revokeObjectURL(url)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Report export failed')
    }
  }

  async function runSegmentation() {
    if (!result || !confirmFlair || (result.source_modality && result.source_modality !== "FLAIR")) return
    const studyId = result.study_id
    setSegmentBusy(true)
    setError('')
    try {
      const response = await fetch(`/api/studies/${encodeURIComponent(studyId)}/ai/segment?modality=flair`, { method: 'POST' })
      const body = await parseApiResponse(response, 'Research segmentation or automatic atlas registration failed')
      Object.values(sliceRequests.current).forEach(controller => controller?.abort())
      setResult(previous => previous?.study_id === studyId
        ? { ...previous, previews: body.previews, slice_indices: body.slice_indices } : previous)
      setSegmentation(body)
      setReportData(null)
      setReferenceResult(null)
      setShowOverlay(true)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Research segmentation failed')
    } finally {
      setSegmentBusy(false)
    }
  }

  async function releaseStudy() {
    if (!result) return
    const studyId = result.study_id
    try {
      const response = await fetch(`/api/studies/${encodeURIComponent(studyId)}`, { method: 'DELETE' })
      await parseApiResponse(response, 'Unable to release study')
      Object.values(sliceRequests.current).forEach(controller => controller?.abort())
      setResult(null)
      setPreprocessSummary(null)
      setSegmentation(null)
      setReportData(null)
      setReferenceResult(null)
      setReferenceFile(null)
      setFile(null)
      setStudyLabel('')
      setStudyNote('')
      setSessionMessage('Study released from server memory.')
    } catch (err) {
      setSessionMessage(err instanceof Error ? err.message : 'Unable to release study')
    }
  }

  return <div className="shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-icon"><Brain size={23} /></div>
        <div><b>NeuroScope <span>AI</span></b><small>RESEARCH WORKSTATION</small></div>
      </div>
      <nav aria-label="Main navigation">{items.map(({ name, icon: Icon }) =>
        <button key={name} onClick={() => setPage(name)} className={page === name ? 'active' : ''}>
          <Icon size={19} />{name}
        </button>
      )}</nav>
      <div className="sidebar-bottom"><ShieldCheck size={17} /> Research use only<br />Not for clinical diagnosis</div>
    </aside>
    <main>
      <header>
        <div><div className="eyebrow">MEDICAL IMAGING / WORKSPACE</div>
          <h1>{page}</h1><p>AI-assisted brain MRI research platform</p></div>
        <div className="avatar" aria-label="Research user">R</div>
      </header>
      {page === 'Model Registry' ? <ModelRegistryPanel/> : page === 'Model Performance' ? <ModelPerformancePanel/> : page === '2D Classification' ? <ClassificationPanel/> : page === 'Reports' ? <section className="panel report-page">
        <div className="panel-heading"><div><h2>Research Segmentation Report</h2>
          <p>Session-based experimental MRI analysis. No clinical interpretation or persistent patient records.</p></div>
          <span className="tag">Research only</span></div>
        {!result || !segmentation ? <div className="study-empty">
          <FileText size={34}/><p>No completed segmentation in the active session. Run FLAIR research segmentation first.</p>
          <button className="primary" onClick={() => setPage('MRI Analysis')}>Open MRI Analysis</button>
        </div> : <>
          <div className="study-actions report-actions">
            <button className="primary" disabled={reportBusy} onClick={loadResearchReport}>
              {reportBusy ? 'Loading…' : reportData ? 'Refresh Report' : 'Generate Research Report'}
            </button>
            <button className="secondary" disabled={!reportData} onClick={() => window.print()}>Print / Save as PDF</button>
            <button className="secondary" onClick={exportReport}>Download JSON</button>
            <button className="secondary" onClick={exportMask}>Download NIfTI Mask</button>
          </div>
          <div className="preprocess-panel">
            <h3>Ground Truth Verification (optional)</h3>
            <p>Upload the corresponding BraTS *_seg.nii.gz for the same case. The system verifies shape and spatial affine before comparing whole-tumor masks.</p>
            <input type="file" accept=".nii,.gz" onChange={e => setReferenceFile(e.target.files?.[0] || null)} />
            <button className="secondary" disabled={!referenceFile || referenceBusy} onClick={compareReference}>
              {referenceBusy ? 'Comparing…' : 'Compare with Ground Truth'}
            </button>
            {referenceResult && <p role="status">Dice: {referenceResult.metrics.dice.toFixed(4)} · Precision: {referenceResult.metrics.precision.toFixed(4)} · Recall: {referenceResult.metrics.recall.toFixed(4)}. Click Refresh Report to include these results.</p>}
          </div>
          <div className="preprocess-panel">
            <h3>Optional manual atlas override — Advanced Research</h3>
            <p>Requires an externally registered and visually verified anatomical atlas resampled to this MRI grid. Do not upload an unregistered template atlas. No anatomical result is generated without these prerequisites.</p>
            <label>Registered atlas NIfTI <input type="file" accept=".nii,.gz" onChange={e => { setAtlasFile(e.target.files?.[0] || null); setAtlasReviewed(false) }} /></label>
            <label>Load atlas mapping JSON file <input type="file" accept=".json,application/json" onChange={async e => { const f = e.target.files?.[0]; if (f) { try { const raw = JSON.parse(await f.text()); setAtlasMapping(JSON.stringify(raw.mapping || raw, null, 2)); setAtlasReviewed(false) } catch { setAtlasMapping(""); setReportError("Invalid atlas mapping JSON") } } }} /></label>
            <label>Atlas label mapping JSON (for example: {"{"}"10":{"{"}"lobe":"frontal","hemisphere":"Left"{"}"}{"}"})
              <textarea rows={4} value={atlasMapping} onChange={e => setAtlasMapping(e.target.value)} placeholder='{"10":{"lobe":"frontal","hemisphere":"Left"}}' />
            </label>
            <label><input type="checkbox" checked={atlasReviewed} onChange={e => setAtlasReviewed(e.target.checked)} /> I confirm the atlas-to-MRI registration was visually reviewed and its label definitions are verified.</label>
            <button className="secondary" disabled={!atlasFile || !atlasReviewed || !atlasMapping.trim() || atlasBusy} onClick={localizeAtlas}>{atlasBusy ? 'Computing overlap…' : 'Calculate Atlas Overlap'}</button>
            {atlasResult && <p role="status">Atlas coverage: {(atlasResult.coverage_fraction * 100).toFixed(1)}%. {atlasResult.lobes.map((region:any) => `${region.hemisphere} ${region.lobe}: ${(region.fraction_of_predicted_mask * 100).toFixed(1)}%`).join(' · ') || 'No mapped regions above reporting cutoff'}. Requires specialist confirmation.</p>}
          </div>
          {reportError && <p className="error" role="alert">{reportError}</p>}
          {reportData && <article className="report-document clinical-research-print">
            <div className="report-topline"><Brain size={30}/><div><strong>NeuroScope AI</strong><span>Experimental MRI Research Report</span></div></div>
            <h3>Brain MRI — Research Analysis</h3>
            <p className="report-warning"><b>RESEARCH USE ONLY.</b> Not for clinical diagnosis, treatment planning, or patient management.</p>
            <h3>AI Findings</h3>
            {reportData.ai_findings ? <section>
              <div className="report-finding"><span>Experimental analysis result</span><strong>{reportData.ai_findings.summary}</strong></div>
              <p><b>Predicted tumor type:</b> {reportData.ai_findings.tumor_type}</p>
              <p className="report-footnote">{reportData.ai_findings.interpretation} Specialist review is required.</p>
            </section> : <p>AI findings unavailable. Update the backend and regenerate the report.</p>}
            <h4>Linked axial classification (experimental)</h4>
            {reportData.linked_classification ? <section>
              <p>Axial slice: {reportData.linked_classification.axial_slice_index + 1}</p>
              <p>Predicted image class: {classNames[reportData.linked_classification.predicted_class] || 'Unknown'}</p>
              <dl className="report-details">{Object.entries(reportData.linked_classification.class_scores as Record<string, number>).map(([label, score]) => <div key={label}><dt>{classNames[label] || label}</dt><dd>{(score * 100).toFixed(2)}%</dd></div>)}</dl>
              <p className="report-warning">Uncalibrated scores. FLAIR slice domain compatibility is not validated; excluded from the combined conclusion.</p>
            </section> : <p>No linked classification performed.</p>}
            <div className="report-stats">
              <div><span>Estimated mask volume</span><strong>{reportData.estimated_mask_volume_ml.toFixed(3)} mL</strong><small>{reportData.estimated_mask_volume_mm3?.toLocaleString() ?? "Unavailable"} mm³</small></div>
              <div><span>Segmented voxels</span><strong>{reportData.segmented_voxels.toLocaleString()}</strong></div>
              <div><span>Threshold</span><strong>{reportData.threshold.toFixed(2)}</strong></div>
            </div>
            <h4>Study & Model Details</h4>
            <dl className="report-details">
              <div><dt>Source MRI file</dt><dd>{reportData.source_filename || "Unknown"}</dd></div><div><dt>Research study label</dt><dd>{studyLabel || 'Untitled session'}</dd></div>
              <div><dt>Model input modality</dt><dd>{reportData.modality}</dd></div>
              <div><dt>Filename modality evidence</dt><dd>{reportData.filename_modality || "Unknown (user attestation only)"}</dd></div>
              <div><dt>Segmentation task</dt><dd>{reportData.task.replaceAll('_', ' ')}</dd></div>
              <div><dt>Volume dimensions</dt><dd>{reportData.image_shape.join(' × ')} voxels</dd></div>
              <div><dt>Voxel spacing</dt><dd>{reportData.voxel_spacing_mm.join(' × ')} mm</dd></div>
              <div><dt>Postprocessing</dt><dd>{reportData.postprocessing.replaceAll('_', ' ')}</dd></div>
            </dl>
            <h4>Predicted Region — Image-Space Measurements</h4>
            <div className="report-stats">
              <div><span>Bounding-box extent (image axes)</span><strong>{reportData.mask_geometry.bounding_box_extent_mm?.join(' × ') || 'Not available'} mm</strong></div>
              <div><span>Centroid (voxel coordinates)</span><strong>{reportData.mask_geometry.centroid_voxel?.join(', ') || 'Not available'}</strong></div>
              <div><span>World centroid (RAS, mm)</span><strong>{reportData.mask_geometry.centroid_world_ras_mm?.join(', ') || 'Not available'}</strong></div>
            </div>
            <p><b>Anatomical region:</b> {reportData.anatomical_localization?.dominant_lobe ? `${reportData.anatomical_localization.dominant_lobe.hemisphere} ${reportData.anatomical_localization.dominant_lobe.lobe} (atlas estimate)` : "Not determined — requires atlas registration and specialist assessment."}</p>
            <p><b>Hemisphere:</b> {reportData.mask_geometry.hemisphere}</p>
            <p className="report-footnote">Bounding-box extent is not a clinical maximum diameter. Scanner/world coordinates do not independently establish a brain lobe or laterality.</p>
            <h4>Atlas-Estimated Anatomical Location</h4>
            {reportData.anatomical_localization ? <>
              <p><b>Atlas coverage:</b> {(reportData.anatomical_localization.coverage_fraction * 100).toFixed(1)}% of predicted mask. Registration QA: {reportData.anatomical_localization.registration_qa || "unreviewed"}.</p>
              <p><b>Highest mapped overlap:</b> {reportData.anatomical_localization.lobes.length ? `${reportData.anatomical_localization.lobes[0].hemisphere} ${reportData.anatomical_localization.lobes[0].lobe} (${(reportData.anatomical_localization.lobes[0].fraction_of_predicted_mask * 100).toFixed(1)}% of mask)` : "Not determined"} — research estimate, not confirmed location.</p>
              <p><b>Estimated dominant lobe:</b> {reportData.anatomical_localization.dominant_lobe ? `${reportData.anatomical_localization.dominant_lobe.hemisphere} ${reportData.anatomical_localization.dominant_lobe.lobe} (${(reportData.anatomical_localization.dominant_lobe_fraction * 100).toFixed(1)}% of predicted mask)` : "Not determined — insufficient atlas coverage or no dominant mapped lobe"}</p>
              <p><b>Unmapped region:</b> {(reportData.anatomical_localization.unmapped_fraction * 100).toFixed(1)}% of predicted mask.</p>
              <ul>{reportData.anatomical_localization.lobes.map((region:any) =>
                <li key={`${region.hemisphere}-${region.lobe}`}>{region.hemisphere} {region.lobe}: {(region.fraction_of_predicted_mask * 100).toFixed(1)}% of predicted mask</li>
              )}</ul>
              {reportData.anatomical_localization.qc_images && <details><summary>Automatic registration QC (unreviewed)</summary>{Object.entries(reportData.anatomical_localization.qc_images as Record<string,string>).map(([plane,src]) => <figure key={plane}><img style={{width:"100%"}} src={src} alt={plane + " registration QC"}/><figcaption>{plane}: source, aligned template, atlas boundary</figcaption></figure>)}</details>}
              <p className="report-footnote">Atlas-based estimates depend on registration and atlas definitions; not independently verified or clinically validated.</p>
            </> : <p>Automatic localization unavailable: {reportData.atlas_error || "No localization result for this study."}</p>}
            <h4>Reference Mask Verification</h4>
            {reportData.ground_truth_comparison ? <p>
              Dice: {reportData.ground_truth_comparison.dice.toFixed(4)} · Precision: {reportData.ground_truth_comparison.precision.toFixed(4)} · Recall: {reportData.ground_truth_comparison.recall.toFixed(4)}
            </p> : <p>Not performed. Upload a matching BraTS reference segmentation to calculate overlap metrics.</p>}
            <h4>Specialist Review (not automated)</h4>
            <p>For neuroradiologist / neuro-oncologist: confirm anatomical lobe and hemisphere, lesion morphology, involvement of critical structures, differential diagnosis, and whether additional MRI sequences or clinical information are required.</p>
            <h4>Source MRI and Predicted Tumor Overlay</h4>
            <p className="report-footnote">Images from the uploaded FLAIR volume. Each plane shows its largest predicted mask cross-section (central slice if the mask is empty). Pink indicates predicted whole-tumor region, not a verified boundary.</p>
            {reportData.mri_images ? reportData.mri_images.map((image:any) => <section className="report-mri-pair" key={image.plane}>
              <h4>{image.plane.toUpperCase()} · slice {image.index + 1} · {image.mask_pixels.toLocaleString()} mask pixels</h4>
              <div className="report-images"><figure><img src={image.original} alt={image.plane + ' original MRI'}/><figcaption>Original MRI</figcaption></figure><figure><img src={image.overlay} alt={image.plane + ' predicted mask overlay'}/><figcaption>Predicted region</figcaption></figure></div>
            </section>) : <p>Report images unavailable. Update the backend and refresh the report.</p>}
            {studyNote && <><h4>Research Notes (local session)</h4><p className="report-notes">{studyNote}</p></>}
            <h4>Methodological Limitations</h4>
            <ul>{reportData.limitations.map((item:string) => <li key={item}>{item}</li>)}</ul>
            <p className="report-footnote">Generated from the current temporary study session. The displayed mask is an experimental model prediction, not a verified tumor boundary.</p>
          </article>}
        </>}
      </section> : page === 'Studies' ? <section className="panel">
        <div className="panel-heading"><div><h2>Active MRI Study</h2>
          <p>Manage the current temporary research session. No patient registry or permanent storage is enabled.</p></div>
          <span className="tag">Session only</span></div>
        {result ? <div className="study-manager">
          <div className="study-fields">
            <label>Study label<input maxLength={100} value={studyLabel} onChange={e => setStudyLabel(e.target.value)} placeholder="Research study label" /></label>
            <label>Research notes (local to this page)<textarea maxLength={1000} rows={4} value={studyNote} onChange={e => setStudyNote(e.target.value)} placeholder="Optional notes; avoid patient identifiers" /></label>
          </div>
          <div className="study-summary">
            <p><b>Original file:</b> {result.filename}</p>
            <p><b>Volume:</b> {result.shape.join(' × ')} voxels</p>
            <p><b>Orientation:</b> {result.orientation}</p>
            <p><b>AI analysis:</b> {segmentation ? `Experimental mask: ${segmentation.estimated_mask_volume_ml} mL` : "Not run"}</p>
            <p><b>Retention:</b> Temporary in-memory session, expires after 10 minutes idle; one active study per server.</p>
          </div>
          <div className="study-actions">
            <button className="primary" onClick={() => setPage('MRI Analysis')}>Open MRI Viewer</button>
            <button className="danger-button" onClick={releaseStudy}>Release Study</button>
          </div>
        </div> : <div className="study-empty"><Database size={34} /><p>No active study. Inspect a NIfTI volume to start a temporary session.</p>
          <button className="primary" onClick={() => setPage('MRI Analysis')}>Upload MRI</button></div>}
        {sessionMessage && <p role="status">{sessionMessage}</p>}
      </section> : page === 'Dashboard' ? <>
        <section className="notice"><AlertCircle size={21} /><div><b>Development environment</b>
          <div>Experimental local AI segmentation is available when a compatible checkpoint is configured. No diagnostic results are generated.</div></div></section>
        <div className="metrics">
          {([
            ['Studies processed', '0', Database],
            ['Completed analyses', '0', Activity],
            ['Models deployed', '0', Brain],
            ['Pending reviews', '0', FileText],
          ] as const).map(([label, value, Icon]) =>
            <article className="metric" key={label}>
              <div className="metric-icon"><Icon size={21} /></div>
              <span>{label}</span><strong>{value}</strong><small>Awaiting research data</small>
            </article>
          )}
        </div>
        <section className="panel"><h2>Start a new MRI study</h2>
          <p>Upload a NIfTI volume to inspect its dimensions and voxel spacing.</p>
          <button className="primary" onClick={() => setPage('MRI Analysis')}>Open MRI Workspace →</button>
        </section>
      </> : page === 'MRI Analysis' ?
        <section className="panel">
          <div className="panel-heading"><div><h2>MRI Study Inspection</h2>
            <p>MRI inspection and optional research-only FLAIR whole-tumor segmentation. Separate experimental classification is available when its checkpoint is configured.</p></div>
            <span className="tag">NIfTI</span></div>
          <label className="drop"><UploadCloud size={36} />
            <strong>{file ? file.name : 'Choose a brain MRI volume'}</strong>
            <span>Supported: .nii, .nii.gz · Up to 256 MiB</span>
            <input type="file" accept=".nii,.gz"
              onChange={e => { Object.values(sliceRequests.current).forEach(controller => controller?.abort()); setFile(e.target.files?.[0] || null); setResult(null); setSegmentation(null); setConfirmFlair(false); setVolumeIndex(0); setError('') }} />
          </label>
          <label className="volume-selector">4D volume index (0-based; use 0 for ordinary 3D MRI)
            <input type="number" min={0} max={999} step={1} value={volumeIndex} disabled={busy}
              onChange={e => setVolumeIndex(Math.max(0, Math.floor(Number(e.target.value) || 0)))} />
          </label>
          <button className="primary" disabled={!file || busy} onClick={inspect}>
            {busy ? 'Inspecting…' : 'Inspect MRI Metadata'}
          </button>
          {error && <div role="alert" className="error">{error}</div>}
          {result && <div className="result"><h3>Image metadata</h3>
            {result.notice && <p role="status" className="volume-notice">{result.notice}</p>}
            <p><b>Filename modality:</b> {result.source_modality || "Unknown — user confirmation required"}</p>
            <p>Source dimensions: {result.original_shape.join(' × ')}</p>
            <p>Selected volume: {result.selected_volume + 1} of {result.volume_count}</p>
            <p>Dimensions: {result.shape.join(' × ')}</p>
            <p>Voxel spacing: {result.voxel_spacing_mm.map(v => v.toFixed(2)).join(' × ')} mm</p>
            <p>Orientation: {result.orientation} (canonical)</p>
            <div className="preprocess-panel">
              <h3>Experimental AI segmentation</h3>
              <p>Research-only binary whole-tumor mask. Requires a locally configured trained model and a genuine FLAIR MRI volume. Not for diagnosis.</p>
              {result.source_modality && result.source_modality !== "FLAIR" && <p className="error" role="alert">This file is labeled {result.source_modality}. The model accepts FLAIR only. Upload the matching _flair.nii.gz file.</p>}
              <label><input type="checkbox" disabled={Boolean(result.source_modality && result.source_modality !== "FLAIR")} checked={confirmFlair} onChange={e => setConfirmFlair(e.target.checked)} /> I confirm this volume is FLAIR MRI and contains no patient identifiers.</label>
              <div><button className="primary" disabled={!confirmFlair || segmentBusy || Boolean(result.source_modality && result.source_modality !== "FLAIR")} onClick={runSegmentation}>
                {segmentBusy ? 'Segmenting on GPU…' : 'Run Research Segmentation'}
              </button></div>
              {segmentation && <div role="status">
                <p><b>Estimated mask volume:</b> {segmentation.estimated_mask_volume_ml} mL</p>
                <p><b>Segmented voxels:</b> {segmentation.segmented_voxels.toLocaleString()}</p>
                <p><b>Threshold:</b> 0.90 · Largest connected component</p>
                <p>{segmentation.notice}</p>
                <label><input type="checkbox" checked={showOverlay} onChange={e => refreshOverlay(e.target.checked)} /> Show red segmentation overlay</label>
                <label>Overlay opacity: {overlayOpacity}%
                  <input type="range" min={0} max={100} step={5} value={overlayOpacity}
                    disabled={!showOverlay} onChange={e => setOverlayOpacity(Number(e.target.value))}
                    onPointerUp={() => refreshOverlay(showOverlay, overlayOpacity)}
                    onKeyUp={() => refreshOverlay(showOverlay, overlayOpacity)} />
                </label>
                <div className="study-actions">
                  <button className="secondary" onClick={exportReport}>Export Research Report (JSON)</button>
                  <button className="secondary" onClick={exportMask}>Export Segmentation Mask (.nii.gz)</button>
                </div>
              </div>}
            </div>
            <div className="preprocess-panel">
              <h3>Experimental axial classification</h3>
              <p>Current axial slice: {result.slice_indices.axial + 1}. Compatibility with the classifier training domain is not established.</p>
              <label><input type="checkbox" checked={sliceClassConfirmed} disabled={sliceClassBusy} onChange={e => setSliceClassConfirmed(e.target.checked)}/> I understand this is an experimental image-level prediction.</label>
              <div><button className="secondary" disabled={!sliceClassConfirmed || sliceClassBusy || busy || segmentBusy} onClick={classifyActiveSlice}>{sliceClassBusy ? 'Classifying…' : 'Classify Current Axial Slice'}</button></div>
              {sliceClassError && <p role="alert">{sliceClassError}</p>}
              {sliceClassResult?.study_id === result.study_id && <p>Slice {sliceClassResult.axial_slice_index + 1}: {classNames[sliceClassResult.predicted_class] || 'Unknown'} — experimental only.</p>}
            </div>
            <div className="preprocess-panel">
              <h3>Research preprocessing</h3>
              <p>Inspect intensity normalization statistics. This does not detect, classify or segment tumors.</p>
              <button className="secondary" disabled={preprocessBusy} onClick={runPreprocessing}>
                {preprocessBusy ? 'Processing…' : 'Run Preprocessing Check'}
              </button>
              {preprocessSummary && <div className="preprocess-stats">
                <p>Nonzero voxels: {preprocessSummary.nonzero_voxels.toLocaleString()}</p>
                <p>Normalized mean: {preprocessSummary.normalized_mean.toFixed(4)}</p>
                <p>Normalized standard deviation: {preprocessSummary.normalized_std.toFixed(4)}</p>
                <p>Clipping percentiles: {preprocessSummary.clipping_percentiles.join(' – ')}</p>
              </div>}
            </div>
            <div className="mri-grid">{(['axial','coronal','sagittal'] as const).map(plane =>
              <figure key={plane} className="mri-plane"><figcaption>{plane.toUpperCase()} · slice {result.slice_indices[plane] + 1}</figcaption>
                <div className="mri-viewport"
                  onPointerDown={e => { if (e.button !== 0) return; e.currentTarget.setPointerCapture(e.pointerId); drag.current = { plane, x: e.clientX, y: e.clientY } }}
                  onPointerMove={e => {
                    if (!drag.current || drag.current.plane !== plane) return
                    const { x, y } = drag.current
                    drag.current = { plane, x: e.clientX, y: e.clientY }
                    setViews(previous => ({ ...previous, [plane]: { ...previous[plane], x: previous[plane].x + e.clientX - x, y: previous[plane].y + e.clientY - y } }))
                  }}
                  onPointerUp={() => { drag.current = null }}
                  onPointerCancel={() => { drag.current = null }}
                  onWheel={e => { if (!e.ctrlKey) return; e.preventDefault(); updateView(plane, { zoom: Math.max(1, Math.min(5, views[plane].zoom + (e.deltaY < 0 ? .2 : -.2))) }) }}
                  aria-label={`${plane} MRI image; drag to pan`}>
                  <img draggable={false} src={result.previews[plane]} alt={`${plane} MRI slice preview`}
                    style={{ transform: `translate(${views[plane].x}px, ${views[plane].y}px) scale(${views[plane].zoom})`,
                      filter: `brightness(${views[plane].brightness}%) contrast(${views[plane].contrast}%)` }} />
                </div>
                <div className="viewer-tools">
                  <button type="button" aria-label={`Zoom in ${plane}`} onClick={() => updateView(plane, { zoom: Math.min(5, views[plane].zoom + .25) })}><ZoomIn size={17} /></button>
                  <span>{Math.round(views[plane].zoom * 100)}%</span>
                  <button type="button" aria-label={`Zoom out ${plane}`} onClick={() => updateView(plane, { zoom: Math.max(1, views[plane].zoom - .25) })}><ZoomOut size={17} /></button>
                  <button type="button" aria-label={`Reset ${plane} view`} onClick={() => updateView(plane, defaultView())}><RotateCcw size={17} /></button>
                </div>
                <div className="image-adjustments">
                  <label>Brightness <span>{views[plane].brightness}%</span><input type="range" min="50" max="200" value={views[plane].brightness}
                    onChange={e => updateView(plane, { brightness: Number(e.target.value) })} /></label>
                  <label>Contrast <span>{views[plane].contrast}%</span><input type="range" min="50" max="200" value={views[plane].contrast}
                    onChange={e => updateView(plane, { contrast: Number(e.target.value) })} /></label>
                </div>
                <label className="slice-control"><span>Slice {result.slice_indices[plane] + 1} / {result.shape[plane === 'sagittal' ? 0 : plane === 'coronal' ? 1 : 2]}</span>
                  <input type="range" min={0} max={result.shape[plane === 'sagittal' ? 0 : plane === 'coronal' ? 1 : 2] - 1}
                    value={result.slice_indices[plane]} disabled={busy}
                    onChange={e => changeSlice(plane, Number(e.target.value))} aria-label={`${plane} slice`} /></label>
              </figure>
            )}</div>
            <p className="preview-note">Interactive slice navigation, zoom, drag-to-pan, brightness and contrast. Slices are rendered from a temporary in-memory session without re-uploading the volume. Sessions expire after 10 minutes of inactivity. Red overlay indicates experimental segmentation when enabled; not a diagnosis.</p>
          </div>}
        </section> :
        <section className="panel empty"><h2>{page}</h2>
          <p>This module is planned for the next development phase. No patient records or AI outputs are fabricated.</p>
          <button className="secondary" onClick={() => setPage('MRI Analysis')}>Go to MRI Analysis</button>
        </section>}
      <footer>NeuroScope AI · Graduation Research Project · Prototype v0.17</footer>
    </main>
  </div>
}

createRoot(document.getElementById('root')!).render(<React.StrictMode><App /></React.StrictMode>)
