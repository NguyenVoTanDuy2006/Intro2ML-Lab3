import { useEffect, useRef, useState } from 'react';
import { fetchModels, fetchPageSegmenters, inspectImage, maxImageBytes, TranscriptionError } from './api';
import type { ImageInspection, InspectionMode, ModelCatalog, PageSegmenter, PaddingColor, TranscriptionErrorCode } from './api';
import { segmenterNameKeys } from './messages';
import { LocalizedText, PreferenceControls, usePreferences } from './preferences';

const modelNames: Record<string, string> = {
  m1: 'M1', m2: 'M2', m3: 'M3', 'm4-global': 'M4 Global', 'm4-local': 'M4 Local',
};

export default function InspectionDemo() {
  const { t } = usePreferences();
  const [catalog, setCatalog] = useState<ModelCatalog | null>(null);
  const [segmenters, setSegmenters] = useState<PageSegmenter[] | null>(null);
  const [selectedModel, setSelectedModel] = useState<string>();
  const [selectedSegmenter, setSelectedSegmenter] = useState<PageSegmenter>();
  const [mode, setMode] = useState<InspectionMode>('multiple');
  const [contrast, setContrast] = useState(150);
  const [preprocessBeforeSplit, setPreprocessBeforeSplit] = useState(false);
  const [upscale, setUpscale] = useState(false);
  const [paddingColor, setPaddingColor] = useState<PaddingColor>('white');
  const [file, setFile] = useState<File>();
  const [sourceUrl, setSourceUrl] = useState('');
  const [result, setResult] = useState<ImageInspection>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<TranscriptionErrorCode>();
  const request = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchModels(controller.signal).then(setCatalog).catch(() => {
      if (!controller.signal.aborted) setCatalog({ models: [], default_model: null });
    });
    fetchPageSegmenters(controller.signal).then(setSegmenters).catch(() => {
      if (!controller.signal.aborted) setSegmenters([]);
    });
    return () => controller.abort();
  }, []);

  useEffect(() => () => {
    request.current?.abort();
    if (sourceUrl) URL.revokeObjectURL(sourceUrl);
  }, [sourceUrl]);

  const activeModel = selectedModel ?? catalog?.default_model ?? undefined;
  const activeSegmenter = selectedSegmenter ?? segmenters?.[0];

  function chooseFile(next: File | undefined) {
    request.current?.abort();
    request.current = null;
    setBusy(false);
    setResult(undefined);
    setError(undefined);
    setFile(next);
    setSourceUrl(next && next.size <= maxImageBytes ? URL.createObjectURL(next) : '');
    if (next && next.size > maxImageBytes) setError('image_too_large');
  }

  async function inspect() {
    if (!file || !activeModel || (mode === 'multiple' && !activeSegmenter)
        || file.size > maxImageBytes || busy) return;
    const controller = new AbortController();
    request.current = controller;
    setBusy(true);
    setResult(undefined);
    setError(undefined);
    try {
      const inspection = await inspectImage(
        file, controller.signal, mode, mode === 'multiple' ? activeSegmenter : undefined,
        activeModel, paddingColor, upscale, contrast, mode === 'multiple' && preprocessBeforeSplit,
      );
      if (!controller.signal.aborted) setResult(inspection);
    } catch (cause) {
      if (!controller.signal.aborted) {
        setError(cause instanceof TranscriptionError ? cause.code
          : cause instanceof TypeError ? 'network_error' : 'unknown_error');
      }
    } finally {
      if (!controller.signal.aborted) {
        setBusy(false);
        request.current = null;
      }
    }
  }

  function modelName(model: string) {
    return model === 'configured' ? t('configuredModel') : modelNames[model] ?? model;
  }

  function segmenterName(value: PageSegmenter) {
    return t(segmenterNameKeys[value]);
  }

  return (
    <>
      <header className="site-header">
        <div className="site-header-inner">
          <p className="brand"><LocalizedText message="appName" /></p>
          <a className="secondary site-link" href="/"><LocalizedText message="backToDemo" /></a>
          <PreferenceControls />
        </div>
      </header>
      <main className="main-content">
        <header className="page-heading">
          <h1><LocalizedText message="inspectionHeading" /></h1>
          <p className="muted"><LocalizedText message="inspectionIntro" /></p>
          <div className="inspection-controls">
            <div className="ocr-picker">
              <label htmlFor="inspection-mode"><LocalizedText message="imageMode" /></label>
              <select id="inspection-mode" value={mode} disabled={busy}
                onChange={(event) => {
                  setMode(event.currentTarget.value === 'single' ? 'single' : 'multiple');
                  setResult(undefined);
                }}>
                <option value="single">{t('singleLineMode')}</option>
                <option value="multiple">{t('multipleLinesMode')}</option>
              </select>
            </div>
            <div className="ocr-picker">
              <label htmlFor="inspection-padding"><LocalizedText message="paddingColorLabel" /></label>
              <select id="inspection-padding" value={paddingColor} disabled={busy}
                onChange={(event) => {
                  setPaddingColor(event.currentTarget.value === 'black' ? 'black' : 'white');
                  setResult(undefined);
                }}>
                <option value="white">{t('whitePadding')}</option>
                <option value="black">{t('blackPadding')}</option>
              </select>
            </div>
            <div className="ocr-picker">
              <label>
                <input type="checkbox" checked={upscale} disabled={busy}
                  onChange={(event) => {
                    setUpscale(event.currentTarget.checked);
                    setResult(undefined);
                  }} />
                <LocalizedText message="upscaleLabel" />
              </label>
            </div>
            <div className="ocr-picker">
              <label htmlFor="inspection-contrast">
                <LocalizedText message="contrastLabel" /> <output htmlFor="inspection-contrast">{contrast}%</output>
              </label>
              <input id="inspection-contrast" type="range" min={100} max={300} step={10}
                value={contrast} disabled={busy}
                onChange={(event) => {
                  setContrast(event.currentTarget.valueAsNumber);
                  setResult(undefined);
                }} />
            </div>
            {mode === 'multiple' && <div className="ocr-picker">
              <label>
                <input type="checkbox" checked={preprocessBeforeSplit} disabled={busy}
                  onChange={(event) => {
                    setPreprocessBeforeSplit(event.currentTarget.checked);
                    setResult(undefined);
                  }} />
                <LocalizedText message="preprocessBeforeSplit" />
              </label>
            </div>}
            {mode === 'multiple' && <div className="ocr-picker">
              <label htmlFor="inspection-segmenter"><LocalizedText message="segmenterLabel" /></label>
              <select id="inspection-segmenter" value={activeSegmenter ?? ''}
                disabled={!segmenters?.length || busy}
                onChange={(event) => {
                  setSelectedSegmenter(segmenters?.find((value) => value === event.currentTarget.value));
                  setResult(undefined);
                }}>
                {!activeSegmenter && <option value="">{t(segmenters === null ? 'loadingSegmenters' : 'noSegmenters')}</option>}
                {segmenters?.map((value) => <option key={value} value={value}>{segmenterName(value)}</option>)}
              </select>
            </div>}
            <div className="ocr-picker">
              <label htmlFor="inspection-model"><LocalizedText message="modelLabel" /></label>
              <select id="inspection-model" value={activeModel ?? ''} disabled={!catalog?.models.length || busy}
                onChange={(event) => {
                  setSelectedModel(event.target.value);
                  setResult(undefined);
                }}>
                {!activeModel && <option value="">{t(catalog ? 'defaultModel' : 'loadingModels')}</option>}
                {catalog?.models.map((model) => <option key={model} value={model}>{modelName(model)}</option>)}
              </select>
            </div>
          </div>
          {mode === 'multiple' && activeSegmenter && <p className="muted inspection-remote-hint">
            {activeSegmenter === 'kraken' || activeSegmenter === 'projection'
              ? <LocalizedText message="localSegmentationHint" />
              : <LocalizedText message="remoteUploadHint" values={{ provider: segmenterName(activeSegmenter) }} />}
          </p>}
        </header>

        <section className="inspection-upload" aria-labelledby="inspection-upload-title">
          <h2 id="inspection-upload-title"><LocalizedText message="inspectImageLabel" /></h2>
          <label className="inspection-file-picker">
            <span className="secondary"><LocalizedText message="choose" /></span>
            <span className="muted">{file?.name ?? t('noInspectionImage')}</span>
            <input type="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png"
              onChange={(event) => {
                chooseFile(event.currentTarget.files?.[0]);
                event.currentTarget.value = '';
              }} />
          </label>
          <p className="muted"><LocalizedText message="inspectUploadHint" /></p>
          {sourceUrl && <img className="inspection-original" src={sourceUrl} alt={file?.name ?? ''} />}
          <div className="row inspection-actions">
            <button className="primary" type="button"
              disabled={!file || !activeModel || (mode === 'multiple' && !activeSegmenter)
                || busy || file.size > maxImageBytes}
              onClick={() => void inspect()}>
              <LocalizedText message={busy ? 'inspectingImage' : 'runInspection'} />
            </button>
          </div>
          {error && <p className="alert" role="alert"><LocalizedText message={error} /></p>}
        </section>

        {result && <section className="inspection-results" aria-labelledby="inspection-results-title">
          <div className="result-heading">
            <div>
              <h2 id="inspection-results-title"><LocalizedText message="transcript" /></h2>
              <p className="muted">
                {mode === 'multiple' && activeSegmenter && <><LocalizedText message="resultSegmenter" values={{
                  segmenter: segmenterName(activeSegmenter),
                }} /> · </>}
                <LocalizedText message="resultModel" values={{ model: modelName(activeModel!) }} />
              </p>
            </div>
          </div>
          <ol className="inspection-lines" role="list">
            {result.lines.map((line) => (
              <li className="inspection-line" key={line.number}>
                <div className="inspection-line-heading">
                  <h3><LocalizedText message="inspectionLine" values={{ number: line.number }} /></h3>
                  <span className="muted">
                    <LocalizedText message="modelInputDimensions" />
                    {line.padding_color && <> · <LocalizedText message={line.padding_color === 'black' ? 'blackPadding' : 'whitePadding'} /></>}
                    {line.padding_tblr && <> · <LocalizedText message="paddingDetails" values={{
                      top: line.padding_tblr[0], bottom: line.padding_tblr[1],
                      left: line.padding_tblr[2], right: line.padding_tblr[3],
                    }} /></>}
                  </span>
                </div>
                <div className="inspection-previews">
                  <figure>
                    <figcaption><LocalizedText message="sourceLineCrop" /></figcaption>
                    {line.crop_preview
                      ? <img src={line.crop_preview} alt={t('lineCropAlt', { number: line.number })} />
                      : <span className="muted"><LocalizedText message="noPreview" /></span>}
                  </figure>
                  <figure>
                    <figcaption><LocalizedText message="preprocessedInput" /></figcaption>
                    {line.preprocessed_preview
                      ? <img src={line.preprocessed_preview} alt={t('preprocessedLineAlt', { number: line.number })} />
                      : <span className="muted"><LocalizedText message="noPreview" /></span>}
                  </figure>
                </div>
                <div className="inspection-transcript">
                  <strong><LocalizedText message="transcript" /></strong>
                  {line.transcript
                    ? <p lang="en">{line.transcript}</p>
                    : <p className="alert" role="status"><LocalizedText message={line.error ?? 'inference_failed'} /></p>}
                </div>
              </li>
            ))}
          </ol>
        </section>}
        <footer className="muted"><LocalizedText message="sessionOnly" /></footer>
      </main>
    </>
  );
}
