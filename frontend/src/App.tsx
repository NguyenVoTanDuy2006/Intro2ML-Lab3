import { useEffect, useRef, useState } from 'react';
import { maxImageBytes, transcribe, TranscriptionError } from './api';
import type { TranscriptionErrorCode } from './api';
import { LocalizedText, PreferenceControls, usePreferences } from './preferences';

const maxItems = 10;
type ImageItem = {
  id: number;
  file: File;
  preview: string;
  status: 'queued' | 'processing' | 'complete' | 'error';
  text: string;
  error?: TranscriptionErrorCode;
};

type Batch = {
  controller: AbortController;
  previews: Map<number, string>;
  nextId: number;
  queue: Promise<void>;
};

export default function App() {
  const { t } = usePreferences();
  const [items, setItems] = useState<ImageItem[]>([]);
  const [submitted, setSubmitted] = useState(false);
  const [previewItem, setPreviewItem] = useState<ImageItem | null>(null);
  const [omittedCount, setOmittedCount] = useState(0);
  const [feedback, setFeedback] = useState<'copied' | 'copyFailed'>();
  const batch = useRef<Batch | null>(null);
  const filePicker = useRef<HTMLInputElement>(null);
  const stepHeading = useRef<HTMLHeadingElement>(null);
  const resetDialog = useRef<HTMLDialogElement>(null);

  function clearBatch() {
    const previous = batch.current;
    batch.current = null;
    previous?.controller.abort();
    previous?.previews.forEach((url) => {
      if (url) URL.revokeObjectURL(url);
    });
  }

  useEffect(() => {
    function onPageHide() {
      clearBatch();
      setItems([]);
      setSubmitted(false);
      setPreviewItem(null);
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

  function updateItem(id: number, patch: Partial<ImageItem>) {
    setItems((current) => current.map((item) => item.id === id ? { ...item, ...patch } : item));
  }

  function enqueue(item: ImageItem, activeBatch: Batch) {
    const { signal } = activeBatch.controller;
    activeBatch.queue = activeBatch.queue.then(async () => {
      if (signal.aborted) return;
      updateItem(item.id, { status: 'processing' });
      try {
        const text = await transcribe(item.file, signal);
        if (!signal.aborted) updateItem(item.id, { status: 'complete', text });
      } catch (error) {
        if (signal.aborted) return;
        const code = error instanceof TranscriptionError ? error.code
          : error instanceof TypeError ? 'network_error' : 'unknown_error';
        updateItem(item.id, { status: 'error', error: code });
      }
    });
  }

  function addFiles(files: File[]) {
    if (submitted || !files.length) return;
    const activeBatch = batch.current ??= {
      controller: new AbortController(), previews: new Map(), nextId: 1, queue: Promise.resolve(),
    };
    const available = maxItems - activeBatch.previews.size;
    setOmittedCount(Math.max(0, files.length - available));
    const added = files.slice(0, available).map((file): ImageItem => {
      const preview = file.size <= maxImageBytes ? URL.createObjectURL(file) : '';
      const id = activeBatch.nextId++;
      activeBatch.previews.set(id, preview);
      return { id, file, preview, status: 'queued', text: '' };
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
    if (submitted || !activeBatch || !items.length) return;
    setSubmitted(true);
    items.forEach((item) => enqueue(item, activeBatch));
  }

  function reset() {
    clearBatch();
    setItems([]);
    setSubmitted(false);
    setPreviewItem(null);
    setOmittedCount(0);
    setFeedback(undefined);
  }

  async function copy(text: string) {
    const activeBatch = batch.current;
    try {
      await navigator.clipboard.writeText(text);
      if (batch.current === activeBatch) setFeedback('copied');
    } catch {
      if (batch.current === activeBatch) setFeedback('copyFailed');
    }
  }

  function download() {
    const lines = items.map((item) => item.status === 'complete' ? item.text : '');
    const url = URL.createObjectURL(new Blob([lines.join('\n') + '\n'], { type: 'text/plain;charset=utf-8' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'ban-chep-lab3.txt';
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  }

  const completed = items.filter((item) => item.status === 'complete');

  return (
    <>
      <header className="site-header">
        <div className="site-header-inner">
          <p className="brand"><LocalizedText message="appName" /></p>
          <PreferenceControls />
        </div>
      </header>
      <main className="main-content">
        <header className="page-heading">
          <h1 ref={stepHeading} tabIndex={-1}><LocalizedText message={submitted ? 'ocrHeading' : 'heading'} /></h1>
          {!submitted && <p className="muted"><LocalizedText message="intro" /></p>}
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
              <button className="primary" disabled={!items.length} onClick={startOcr}>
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
                  <LocalizedText message="progress" values={{ complete: completed.length, total: items.length }} />
                </p>
              </div>
              <div className="row">
                <button className="quiet" onClick={() => resetDialog.current?.showModal()}>
                  <LocalizedText message="newBatch" />
                </button>
                <button className="secondary" disabled={!completed.length}
                  onClick={() => void copy(completed.map((item) => item.text).join('\n'))}>
                  <LocalizedText message="copyAll" />
                </button>
                <button className="primary" disabled={!completed.length} onClick={download}>
                  <LocalizedText message="download" />
                </button>
              </div>
            </div>
            <p className="muted">
              <LocalizedText message={!completed.length ? 'noText'
                : completed.length < items.length ? 'incompleteExport' : 'completeExport'} />
            </p>
            <p className="feedback" role="status">{feedback && <LocalizedText message={feedback} />}</p>
            <ol className="transcriptions">
              {items.map((item) => (
                <li key={item.id}>
                  <article className="transcription">
                    <h3>{item.file.name}</h3>
                    <div className="workspace-grid">
                      <div className="source-panel">
                        {item.preview ? <Preview key={item.preview} url={item.preview} name={item.file.name}
                          onOpen={() => setPreviewItem(item)} />
                          : <span className="muted"><LocalizedText message="noPreview" /></span>}
                      </div>
                      <div className="result-panel">
                        {item.status === 'complete' ? (
                          <>
                            <label htmlFor={'transcript-' + item.id}><LocalizedText message="transcript" /></label>
                            <input id={'transcript-' + item.id} lang="en" value={item.text}
                              onChange={(event) => updateItem(item.id, { text: event.target.value })} />
                            <button className="secondary" onClick={() => void copy(item.text)}>
                              <LocalizedText message="copy" />
                            </button>
                          </>
                        ) : (
                          <p className={item.status === 'error' ? 'alert' : 'muted'} role="status">
                            <LocalizedText message={item.status === 'error' ? item.error ?? 'unknown_error' : item.status} />
                          </p>
                        )}
                        {item.status === 'error' && (
                          <button className="secondary" onClick={() => {
                            if (!batch.current) return;
                            updateItem(item.id, { status: 'queued', error: undefined });
                            enqueue(item, batch.current);
                          }}><LocalizedText message="retry" /></button>
                        )}
                      </div>
                    </div>
                  </article>
                </li>
              ))}
            </ol>
          </section>
        )}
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
