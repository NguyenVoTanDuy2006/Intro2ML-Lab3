import { useEffect, useRef, useState } from 'react';
import {
  fetchModels, fetchPageSegmenters, maxImageBytes, releaseSegmentation, segmentPage, transcribe,
  transcribeSegmentation, TranscriptionError,
} from './api';
import type { ImageMode, ModelCatalog, PageSegmentation, PageSegmenter, PreprocessingSettings, TranscriptionErrorCode } from './api';
import { LocalizedText, PreferenceControls, usePreferences } from './preferences';

const maxItems = 10;
const modelNames: Record<string, string> = {
  m1: 'M1', m2: 'M2', m3: 'M3', 'm4-global': 'M4 Global', 'm4-local': 'M4 Local',
};
const demoLines = [
  'The quick brown fox jumps over the lazy dog.',
  'Pack my box with five dozen liquor jugs.',
  'A quiet morning is a good time to write.',
  'Every notebook tells a different story.',
  'The train arrived just before sunset.',
  'Please leave the window open.',
  'I wrote a letter to an old friend.',
  'The last page is still blank.',
  'A small bird landed on the fence.',
  'We will meet again on Monday.',
];

type Operation = 'segment' | 'page-ocr' | 'line-ocr';

type ImageItem = {
  id: number;
  file: File;
  preview: string;
  status: 'queued' | 'processing' | 'complete' | 'error';
  operation?: Operation;
  text?: string;
  hasRecognizedText?: boolean;
  resultModel?: string;
  preprocessedPreviews?: { number: number; src: string }[];
  segmentation?: PageSegmentation & { segmenter: PageSegmenter };
  resultSegmentationId?: string;
  error?: TranscriptionErrorCode;
};

type Batch = {
  controller: AbortController;
  previews: Map<number, string>;
  segmentations: Set<string>;
  nextId: number;
  queue: Promise<void>;
};

type CopyTarget = 'all' | `transcript-${number}` | `sample-${number}`;

export default function App() {
  const { t } = usePreferences();
  const [catalog, setCatalog] = useState<ModelCatalog | null>(null);
  const [selectedModel, setSelectedModel] = useState<string>();
  const [preprocessing, setPreprocessing] = useState<PreprocessingSettings>({
    contrast: 100, upscale: false, paddingColor: 'white',
  });
  const [mode, setMode] = useState<ImageMode>('line');
  const [pageSegmenters, setPageSegmenters] = useState<PageSegmenter[] | null>(null);
  const [segmenter, setSegmenter] = useState<PageSegmenter>();
  const [items, setItems] = useState<ImageItem[]>([]);
  const [submitted, setSubmitted] = useState(false);
  const [pageIndex, setPageIndex] = useState(0);
  const [previewItem, setPreviewItem] = useState<ImageItem | null>(null);
  const [samples, setSamples] = useState<Record<number, string>>({});
  const [omittedCount, setOmittedCount] = useState(0);
  const [feedback, setFeedback] = useState<{ target: CopyTarget; result: 'copied' | 'copyFailed' }>();
  const batch = useRef<Batch | null>(null);
  const filePicker = useRef<HTMLInputElement>(null);
  const stepHeading = useRef<HTMLHeadingElement>(null);
  const resetDialog = useRef<HTMLDialogElement>(null);

  function clearBatch() {
    const previous = batch.current;
    batch.current = null;
    previous?.controller.abort();
    previous?.segmentations.forEach(releaseSegmentation);
    previous?.previews.forEach((url) => {
      if (url) URL.revokeObjectURL(url);
    });
  }

  useEffect(() => {
    function onPageHide() {
      clearBatch();
      setItems([]);
      setMode('line');
      setSegmenter(undefined);
      setSubmitted(false);
      setPageIndex(0);
      setPreviewItem(null);
      setSamples({});
      setOmittedCount(0);
      setFeedback(undefined);
      resetDialog.current?.close();
    }
    window.addEventListener('pagehide', onPageHide);
    return () => {
      window.removeEventListener('pagehide', onPageHide);
      clearBatch();
    };
  }, []);

  useEffect(() => {
    stepHeading.current?.focus();
  }, [submitted]);

  useEffect(() => {
    const controller = new AbortController();
    fetchModels(controller.signal).then((models) => {
      if (!controller.signal.aborted) setCatalog(models);
    }).catch(() => {
      if (!controller.signal.aborted) setCatalog({ models: [], default_model: null });
    });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (mode !== 'page') return;
    const controller = new AbortController();
    fetchPageSegmenters(controller.signal).then((available) => {
      if (!controller.signal.aborted) setPageSegmenters(available);
    }).catch(() => {
      if (!controller.signal.aborted) setPageSegmenters([]);
    });
    return () => controller.abort();
  }, [mode]);

  useEffect(() => {
    if (feedback?.result !== 'copied') return;
    const timer = window.setTimeout(() => setFeedback(undefined), 2500);
    return () => window.clearTimeout(timer);
  }, [feedback]);

  function updateItem(id: number, patch: Partial<ImageItem>) {
    setItems((current) => current.map((item) => item.id === id ? { ...item, ...patch } : item));
  }

  function enqueue(
    item: ImageItem, activeBatch: Batch, operation: Operation, pageSegmenter?: PageSegmenter, model?: string,
  ) {
    const { signal } = activeBatch.controller;
    updateItem(item.id, { status: 'queued', operation, error: undefined });
    activeBatch.queue = activeBatch.queue.then(async () => {
      if (signal.aborted) return;
      updateItem(item.id, { status: 'processing' });
      try {
        if (operation === 'segment' && pageSegmenter) {
          const segmentation = await segmentPage(item.file, signal, pageSegmenter);
          if (signal.aborted) {
            releaseSegmentation(segmentation.id);
            return;
          }
          if (item.segmentation) {
            activeBatch.segmentations.delete(item.segmentation.id);
            releaseSegmentation(item.segmentation.id);
          }
          activeBatch.segmentations.add(segmentation.id);
          updateItem(item.id, { status: 'complete', segmentation: { ...segmentation, segmenter: pageSegmenter } });
        } else if (operation === 'page-ocr' && item.segmentation) {
          const segmentationId = item.segmentation.id;
          const lines = await transcribeSegmentation(segmentationId, signal, model, preprocessing);
          if (signal.aborted) return;
          const preprocessedPreviews = lines.flatMap((line) => line.preprocessed_preview
            ? [{ number: line.number, src: line.preprocessed_preview }]
            : []);
          const text = lines.map((line) => line.transcript ?? t('failedLine', { number: line.number })).join('\n');
          if (lines.every((line) => line.error)) {
            updateItem(item.id, item.text === undefined
              ? { status: 'error', error: 'inference_failed', text, resultSegmentationId: segmentationId, preprocessedPreviews }
              : { status: 'error', error: 'inference_failed' });
            return;
          }
          updateItem(item.id, {
            status: 'complete', text, hasRecognizedText: true, resultModel: model, resultSegmentationId: segmentationId, preprocessedPreviews,
          });
        } else if (operation === 'line-ocr') {
          const result = await transcribe(item.file, signal, model, preprocessing);
          if (!signal.aborted) {
            updateItem(item.id, {
              status: 'complete', text: result.transcript, hasRecognizedText: true, resultModel: model,
              preprocessedPreviews: result.preprocessed_preview ? [{ number: 1, src: result.preprocessed_preview }] : [],
            });
          }
        }
      } catch (error) {
        if (signal.aborted) return;
        const code = error instanceof TranscriptionError ? error.code
          : error instanceof TypeError ? 'network_error' : 'unknown_error';
        if (code === 'model_unavailable' && operation === 'line-ocr') {
          setSamples((current) => current[item.id] !== undefined ? current : {
            ...current, [item.id]: demoLines[(item.id - 1) % demoLines.length],
          });
        }
        updateItem(item.id, {
          status: 'error', error: code,
          ...(error instanceof TranscriptionError && error.preprocessedPreview && item.text === undefined
            ? { preprocessedPreviews: [{ number: 1, src: error.preprocessedPreview }] } : {}),
        });
      }
    });
  }

  function addFiles(files: File[]) {
    if (submitted || !files.length) return;
    const activeBatch = batch.current ??= {
      controller: new AbortController(), previews: new Map(), segmentations: new Set(),
      nextId: 1, queue: Promise.resolve(),
    };
    const available = maxItems - activeBatch.previews.size;
    setOmittedCount(Math.max(0, files.length - available));
    const added = files.slice(0, available).map((file): ImageItem => {
      const preview = file.size <= maxImageBytes ? URL.createObjectURL(file) : '';
      const id = activeBatch.nextId++;
      activeBatch.previews.set(id, preview);
      return { id, file, preview, status: 'queued' };
    });
    setItems((current) => [...current, ...added]);
  }

  function removeImage(id: number) {
    const activeBatch = batch.current;
    if (submitted || !activeBatch?.previews.has(id)) return;
    const preview = activeBatch.previews.get(id);
    if (preview) URL.revokeObjectURL(preview);
    activeBatch.previews.delete(id);

    const index = items.findIndex((item) => item.id === id);
    const neighbor = items[index + 1] ?? items[index - 1];
    const nextFocus = neighbor ? document.getElementById('remove-image-' + neighbor.id) : filePicker.current;
    nextFocus?.focus();
    setItems((current) => current.filter((item) => item.id !== id));
    setOmittedCount(0);
  }

  function startOcr() {
    const activeBatch = batch.current;
    if (submitted || !activeBatch || !canFinish) return;
    setSubmitted(true);
    const operation = mode === 'page' ? 'segment' : 'line-ocr';
    items.forEach((item) => enqueue(item, activeBatch, operation, activeSegmenter, activeModel));
  }

  function runAgain(item: ImageItem, operation: Operation) {
    const activeBatch = batch.current;
    if (!activeBatch || item.status === 'queued' || item.status === 'processing') return;
    if (operation === 'segment' && !activeSegmenter) return;
    setFeedback(undefined);
    enqueue(item, activeBatch, operation, activeSegmenter, activeModel);
  }

  function recognizePages() {
    const activeBatch = batch.current;
    if (!activeBatch) return;
    setFeedback(undefined);
    recognizablePages.forEach((item) => enqueue(item, activeBatch, 'page-ocr', activeSegmenter, activeModel));
  }

  function reset() {
    clearBatch();
    setItems([]);
    setMode('line');
    setSegmenter(undefined);
    setSubmitted(false);
    setPageIndex(0);
    setPreviewItem(null);
    setSamples({});
    setOmittedCount(0);
    setFeedback(undefined);
  }

  async function copy(text: string, target: CopyTarget) {
    const activeBatch = batch.current;
    try {
      await navigator.clipboard.writeText(text);
      if (batch.current === activeBatch) setFeedback({ target, result: 'copied' });
    } catch {
      if (batch.current === activeBatch) setFeedback({ target, result: 'copyFailed' });
    }
  }

  const completedCount = items.filter((item) => item.hasRecognizedText).length;
  const editableCount = items.filter((item) => item.text !== undefined).length;
  const sampleCount = Object.keys(samples).length;
  const useDemoCopy = editableCount === 0 && sampleCount > 0;
  const copyPageCount = useDemoCopy ? sampleCount : editableCount;
  const copiedTarget = feedback?.result === 'copied' ? feedback.target : undefined;
  const currentItem = items[pageIndex];
  const currentSample = currentItem && samples[currentItem.id];
  const currentText = currentItem?.text;
  const isCurrentItemBusy = currentItem?.status === 'queued' || currentItem?.status === 'processing';
  const recognizablePages = items.filter((item) => item.segmentation && item.error !== 'segmentation_expired'
    && item.status !== 'queued' && item.status !== 'processing');
  const batchBusy = items.some((item) => item.status === 'queued' || item.status === 'processing');
  const activeModel = selectedModel ?? catalog?.default_model ?? undefined;
  const activeSegmenter = segmenter && pageSegmenters?.includes(segmenter) ? segmenter : pageSegmenters?.[0];
  const canFinish = items.length > 0 && (mode === 'line' ? !!catalog : !!activeSegmenter);
  const showModelHint = submitted && (catalog?.models.length ?? 0) > 1;

  function modelName(model: string) {
    return model === 'configured' ? t('configuredModel') : modelNames[model] ?? model;
  }

  function segmenterName(value: PageSegmenter) {
    return value === 'azure' ? 'Azure Document Intelligence' : 'OCR.space';
  }

  function copyAll() {
    const lines = items.map((item) => {
      if (useDemoCopy) return samples[item.id] ?? '';
      return item.text ?? '';
    });
    void copy(lines.join('\n'), 'all');
  }

  return (
    <>
      <header className="site-header">
        <div className="site-header-inner">
          <p className="brand"><LocalizedText message="appName" /></p>
          <a className="secondary site-link" href="/inspect"><LocalizedText message="inspectionDemoLink" /></a>
          <PreferenceControls />
        </div>
      </header>
      <main className="main-content">
        <header className="page-heading">
          <h1 ref={stepHeading} tabIndex={-1}><LocalizedText message={submitted ? 'ocrHeading' : 'heading'} /></h1>
          {!submitted && (
            <>
              <p className="muted"><LocalizedText message={mode === 'page' ? 'pageIntro' : 'intro'} /></p>
              <div className="row ocr-picker">
                <label htmlFor="image-mode"><LocalizedText message="imageMode" /></label>
                <select id="image-mode" value={mode}
                  onChange={(event) => setMode(event.currentTarget.value === 'page' ? 'page' : 'line')}>
                  <option value="line">{t('lineImage')}</option>
                  <option value="page">{t('pageImage')}</option>
                </select>
              </div>
            </>
          )}
          {mode === 'page' && activeSegmenter && pageSegmenters && (
            <>
              <div className="row ocr-picker">
                <label htmlFor="page-segmenter"><LocalizedText message="segmenterLabel" /></label>
                <select id="page-segmenter" value={activeSegmenter}
                  aria-describedby="remote-upload-hint"
                  onChange={(event) => {
                    const selected = event.currentTarget.value;
                    setSegmenter(pageSegmenters.find((value) => value === selected));
                  }}>
                  {pageSegmenters.map((value) => <option key={value} value={value}>{segmenterName(value)}</option>)}
                </select>
              </div>
              <p id="remote-upload-hint" className="muted">
                <LocalizedText message="remoteUploadHint" values={{ provider: segmenterName(activeSegmenter) }} />
              </p>
            </>
          )}
          {mode === 'page' && !activeSegmenter && <p className="muted" role="status">
            <LocalizedText message={pageSegmenters === null ? 'loadingSegmenters' : 'noSegmenters'} />
          </p>}
          <div className="row ocr-picker">
            <label htmlFor="ocr-model"><LocalizedText message="modelLabel" /></label>
            <select id="ocr-model" value={activeModel ?? ''} disabled={!catalog?.models.length}
              aria-describedby={showModelHint ? 'model-retry-hint' : undefined}
              onChange={(event) => setSelectedModel(event.target.value)}>
              {!activeModel && <option value="">{t(catalog ? 'defaultModel' : 'loadingModels')}</option>}
              {catalog?.models.map((model) => <option key={model} value={model}>{modelName(model)}</option>)}
            </select>
          </div>
          {showModelHint && (
            <p id="model-retry-hint" className="muted">
              <LocalizedText message={mode === 'page' ? 'pageModelHint' : 'modelRetryHint'} />
            </p>
          )}
        </header>

        {!submitted ? (
          <>
            <label className="dropzone"
              onDragOver={(event) => event.preventDefault()}
              onDrop={(event) => { event.preventDefault(); addFiles(Array.from(event.dataTransfer.files)); }}>
              <input ref={filePicker} type="file" multiple accept=".jpg,.jpeg,.png,image/jpeg,image/png"
                aria-describedby="upload-hint"
                onChange={(event) => {
                  addFiles(Array.from(event.target.files ?? []));
                  event.target.value = '';
                }} />
              <span className="primary"><LocalizedText message="choose" /></span>
              <strong><LocalizedText message="drop" /></strong>
              <span className="muted" id="upload-hint"><LocalizedText message="uploadHint" /></span>
            </label>
            {omittedCount > 0 && <p className="upload-warning" role="alert">
              <LocalizedText message="batchLimit" values={{ count: omittedCount, limit: maxItems }} />
            </p>}
            <section className="upload-gallery" aria-labelledby="selected-title">
              <div className="gallery-heading">
                <h2 id="selected-title"><LocalizedText message="selectedImages" /></h2>
                <span className="muted">{items.length}/{maxItems}</span>
              </div>
              {items.length ? (
                <ol className="selected-images" role="list">
                  {items.map((item) => (
                    <li key={item.id} className="selected-image">
                      <div className="source-panel">
                        {item.preview ? <Preview url={item.preview} name={item.file.name}
                          onOpen={() => setPreviewItem(item)} />
                          : <span className="muted"><LocalizedText message="image_too_large" /></span>}
                      </div>
                      <button id={'remove-image-' + item.id} type="button" className="remove-image"
                        aria-label={t('removeImage', { name: item.file.name })} onClick={() => removeImage(item.id)}>
                        <span aria-hidden="true">×</span>
                      </button>
                      <p className="selected-name">{item.file.name}</p>
                    </li>
                  ))}
                </ol>
              ) : <p className="gallery-empty muted"><LocalizedText message="noSelectedImages" /></p>}
            </section>
            <div className="row upload-actions">
              {items.length > 0 && <button className="quiet" onClick={() => resetDialog.current?.showModal()}>
                <LocalizedText message="newBatch" />
              </button>}
              <button className="primary" disabled={!canFinish} onClick={startOcr}>
                <LocalizedText message="finishUpload" />
              </button>
            </div>
          </>
        ) : (
          <section className="results" aria-labelledby="results-title">
            <div className="result-heading">
              <div>
                <h2 id="results-title"><LocalizedText message="transcript" /></h2>
                <p className="muted">
                  <LocalizedText message="progress" values={{ complete: completedCount, total: items.length }} />
                </p>
              </div>
              <div className="row">
                <button className="quiet" onClick={() => resetDialog.current?.showModal()}>
                  <LocalizedText message="newBatch" />
                </button>
                {mode === 'page' && items.length > 1 && (
                  <button className="secondary" disabled={batchBusy || !recognizablePages.length || !catalog}
                    onClick={recognizePages}>
                    <LocalizedText message="recognizeAllPages" />
                  </button>
                )}
                <button className="primary copy-all" disabled={!copyPageCount} onClick={copyAll}>
                  <LocalizedText message={copiedTarget === 'all' ? 'copiedButton' : 'copyAll'} />
                </button>
              </div>
            </div>
            {useDemoCopy ? <p className="notice"><LocalizedText message="demoCopyAll" /></p>
              : !editableCount && <p className="muted"><LocalizedText message="noText" /></p>}
            {copyPageCount > 0 && copyPageCount < items.length
              && <p className="muted"><LocalizedText message="emptyCopyPages" /></p>}
            <p className={feedback?.result === 'copyFailed' ? 'feedback' : 'sr-only'} role="status">
              {feedback && <LocalizedText message={feedback.result} />}
            </p>
            {currentItem && (
              <>
                <nav className="row ocr-pagination" aria-label={t('ocrPages')}>
                  <button className="secondary" disabled={pageIndex === 0}
                    onClick={() => setPageIndex((index) => Math.max(index - 1, 0))}>
                    <LocalizedText message="previousImage" />
                  </button>
                  <span role="status">
                    <LocalizedText message="imagePage" values={{ current: pageIndex + 1, total: items.length }} />
                  </span>
                  <button className="secondary" disabled={pageIndex === items.length - 1}
                    onClick={() => setPageIndex((index) => Math.min(index + 1, items.length - 1))}>
                    <LocalizedText message="nextImage" />
                  </button>
                </nav>
                <article className="transcription ocr-page" key={currentItem.id}>
                  <h3>{currentItem.file.name}</h3>
                  <div className="workspace-grid">
                    <div className="source-panel">
                      {currentItem.preview ? <Preview url={currentItem.preview} name={currentItem.file.name}
                        onOpen={() => setPreviewItem(currentItem)} />
                        : <span className="muted"><LocalizedText message="noPreview" /></span>}
                    </div>
                    <div className="result-panel">
                      {!!currentItem.preprocessedPreviews?.length && (
                        <section className="line-crops preprocessed-results" aria-labelledby="preprocessed-results-title">
                          <h4 id="preprocessed-results-title"><LocalizedText message="preprocessedInput" /></h4>
                          <ol role="list">
                            {currentItem.preprocessedPreviews.map(({ number, src }) => (
                              <li key={number}>
                                <span className="line-number"><LocalizedText message="lineNumber" values={{ number }} /></span>
                                <img src={src} alt={t('preprocessedLineAlt', { number })} loading="lazy" decoding="async" />
                              </li>
                            ))}
                          </ol>
                        </section>
                      )}
                      {currentItem.status !== 'complete' && (
                        <p className={currentItem.status === 'error' ? 'alert' : 'muted'} role="status">
                          <LocalizedText message={currentItem.status === 'error'
                            ? currentItem.error ?? 'unknown_error'
                            : currentItem.status === 'processing' && currentItem.operation === 'segment'
                              ? 'segmenting' : currentItem.status} />
                        </p>
                      )}
                      {currentItem.resultModel && <p className="muted">
                        <LocalizedText message="resultModel" values={{ model: modelName(currentItem.resultModel) }} />
                      </p>}
                      {currentItem.segmentation && <p className="muted">
                        <LocalizedText message="resultSegmenter" values={{
                          segmenter: segmenterName(currentItem.segmentation.segmenter),
                        }} />
                      </p>}
                      {currentItem.resultSegmentationId && currentItem.segmentation
                        && currentItem.resultSegmentationId !== currentItem.segmentation.id && (
                        <p className="muted"><LocalizedText message="oldSegmentationText" /></p>
                      )}
                      {currentText === undefined && currentSample !== undefined && (
                        <div className="sample-editor">
                          <div className="text-box">
                            <div className="text-box-toolbar">
                              <label htmlFor="sample-text"><LocalizedText message="sampleText" /></label>
                              <CopyButton copied={copiedTarget === `sample-${currentItem.id}`}
                                onClick={() => void copy(currentSample, `sample-${currentItem.id}`)} />
                            </div>
                            <textarea id="sample-text" lang="en" rows={2} aria-describedby="sample-help" value={currentSample}
                              onChange={(event) => {
                                const text = event.currentTarget.value;
                                setSamples((current) => ({ ...current, [currentItem.id]: text }));
                              }} />
                          </div>
                          <p id="sample-help" className="muted"><LocalizedText message="sampleHelp" /></p>
                        </div>
                      )}
                      {mode === 'page' ? (
                        <div className="row">
                          <button type="button" className="primary"
                            disabled={isCurrentItemBusy || !currentItem.segmentation || !catalog
                              || currentItem.error === 'segmentation_expired'}
                            onClick={() => runAgain(currentItem, 'page-ocr')}>
                            <LocalizedText message={currentItem.resultSegmentationId
                              && currentItem.resultSegmentationId === currentItem.segmentation?.id
                              ? 'recognizeAgain' : 'recognizePage'} />
                          </button>
                          <button type="button" className="secondary" disabled={isCurrentItemBusy || !activeSegmenter}
                            onClick={() => runAgain(currentItem, 'segment')}>
                            <LocalizedText message="segmentAgain" />
                          </button>
                        </div>
                      ) : (
                        <button type="button" className="secondary" disabled={isCurrentItemBusy}
                          onClick={() => runAgain(currentItem, 'line-ocr')}>
                          <LocalizedText message="retry" />
                        </button>
                      )}
                    </div>
                  </div>
                  {currentText !== undefined && (
                    <div className="text-box result-transcript">
                      <div className="text-box-toolbar">
                        <label htmlFor="ocr-transcript"><LocalizedText message="transcript" /></label>
                        <CopyButton copied={copiedTarget === `transcript-${currentItem.id}`}
                          onClick={() => void copy(currentText, `transcript-${currentItem.id}`)} />
                      </div>
                      <textarea id="ocr-transcript" lang="en" rows={mode === 'page' ? 8 : 2} value={currentText}
                        readOnly={isCurrentItemBusy}
                        onChange={(event) => updateItem(currentItem.id, { text: event.target.value })} />
                    </div>
                  )}
                  {currentItem.segmentation?.lines.some((line) => line.crop_preview) && (
                    <section className="line-crops" aria-labelledby="line-crops-title">
                      <h4 id="line-crops-title"><LocalizedText message="lineCrops" /></h4>
                      <ol role="list">
                        {currentItem.segmentation.lines.map((line) => (
                          <li key={line.number}>
                            <span className="line-number">
                              <LocalizedText message="lineNumber" values={{ number: line.number }} />
                            </span>
                            {line.crop_preview ? <img src={line.crop_preview} alt={t('lineCropAlt', { number: line.number })}
                              loading="lazy" decoding="async" />
                              : <span className="muted"><LocalizedText message="noPreview" /></span>}
                          </li>
                        ))}
                      </ol>
                    </section>
                  )}
                </article>
              </>
            )}
          </section>
        )}
        <section className="inspection-upload preprocessing-settings" aria-labelledby="preprocessing-title">
          <h2 id="preprocessing-title"><LocalizedText message="preprocessingSettings" /></h2>
          <p className="muted"><LocalizedText message="preprocessingSettingsHint" /></p>
          <div className="inspection-controls">
            <div className="ocr-picker">
              <label htmlFor="demo-contrast">
                <LocalizedText message="contrastLabel" /> <output htmlFor="demo-contrast">{preprocessing.contrast}%</output>
              </label>
              <input id="demo-contrast" type="range" min={100} max={300} step={10}
                value={preprocessing.contrast} onChange={(event) => {
                  setPreprocessing({ ...preprocessing, contrast: event.currentTarget.valueAsNumber });
                }} />
            </div>
            <div className="ocr-picker">
              <label>
                <input type="checkbox" checked={preprocessing.upscale} onChange={(event) => {
                  setPreprocessing({ ...preprocessing, upscale: event.currentTarget.checked });
                }} />
                <LocalizedText message="upscaleLabel" />
              </label>
            </div>
            <div className="ocr-picker">
              <label htmlFor="demo-padding"><LocalizedText message="paddingColorLabel" /></label>
              <select id="demo-padding" value={preprocessing.paddingColor} onChange={(event) => {
                setPreprocessing({
                  ...preprocessing, paddingColor: event.currentTarget.value === 'black' ? 'black' : 'white',
                });
              }}>
                <option value="white">{t('whitePadding')}</option>
                <option value="black">{t('blackPadding')}</option>
              </select>
            </div>
          </div>
        </section>
        <footer className="muted"><LocalizedText message="sessionOnly" /></footer>
      </main>
      <dialog ref={resetDialog} className="confirm-card" aria-labelledby="reset-title" aria-describedby="reset-description">
        <h2 id="reset-title"><LocalizedText message="newBatch" /></h2>
        <p id="reset-description"><LocalizedText message="resetConfirm" /></p>
        <div className="row dialog-actions">
          <button className="secondary" autoFocus onClick={() => resetDialog.current?.close()}>
            <LocalizedText message="cancel" />
          </button>
          <button className="primary danger-button" onClick={() => {
            resetDialog.current?.close();
            reset();
          }}><LocalizedText message="newBatch" /></button>
        </div>
      </dialog>
      {previewItem && <ImageDialog item={previewItem} onClose={() => setPreviewItem(null)} />}
    </>
  );
}

function CopyButton({ copied, onClick }: { copied: boolean; onClick: () => void }) {
  return <button type="button" className="quiet text-copy" onClick={onClick}>
    <span className="copy-icon" aria-hidden="true" />
    <LocalizedText message={copied ? 'copiedButton' : 'copy'} />
  </button>;
}

function Preview({ url, name, onOpen }: { url: string; name: string; onOpen: () => void }) {
  const { t } = usePreferences();
  const [failed, setFailed] = useState(false);
  return failed ? <span className="muted"><LocalizedText message="noPreview" /></span>
    : <button type="button" className="preview-button" aria-label={t('preview', { name })} onClick={onOpen}>
      <img src={url} alt="" onError={() => setFailed(true)} />
    </button>;
}

function ImageDialog({ item, onClose }: { item: ImageItem; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    if (dialog.current && !dialog.current.open) dialog.current.showModal();
  }, []);

  return <dialog ref={dialog} className="preview-dialog" aria-labelledby="preview-title" onClose={onClose}>
    <div className="preview-heading">
      <h2 id="preview-title">{item.file.name}</h2>
      <button type="button" className="secondary" autoFocus onClick={() => dialog.current?.close()}>
        <LocalizedText message="closePreview" />
      </button>
    </div>
    <img src={item.preview} alt={item.file.name} />
  </dialog>;
}
