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
  previews: string[];
  queue: Promise<void>;
};

export default function App() {
  const [items, setItems] = useState<ImageItem[]>([]);
  const [limitReached, setLimitReached] = useState(false);
  const [feedback, setFeedback] = useState<'copied' | 'copyFailed'>();
  const batch = useRef<Batch | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const resetDialog = useRef<HTMLDialogElement>(null);

  function clearBatch() {
    const previous = batch.current;
    batch.current = null;
    previous?.controller.abort();
    previous?.previews.filter(Boolean).forEach((url) => URL.revokeObjectURL(url));
  }

  useEffect(() => {
    function onPageHide() {
      clearBatch();
      setItems([]);
      setLimitReached(false);
      setFeedback(undefined);
      resetDialog.current?.close();
    }
    window.addEventListener('pagehide', onPageHide);
    return () => {
      window.removeEventListener('pagehide', onPageHide);
      clearBatch();
    };
  }, []);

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
        updateItem(item.id, {
          status: 'error',
          error: error instanceof TranscriptionError ? error.code
            : error instanceof TypeError ? 'network_error' : 'unknown_error',
        });
      }
    });
  }

  function addFiles(files: File[]) {
    if (!files.length) return;
    const activeBatch = batch.current ??= { controller: new AbortController(), previews: [], queue: Promise.resolve() };
    const available = maxItems - activeBatch.previews.length;
    setLimitReached(files.length > available);
    const added = files.slice(0, available).map((file): ImageItem => {
      const preview = file.size <= maxImageBytes ? URL.createObjectURL(file) : '';
      const id = activeBatch.previews.push(preview);
      return { id, file, preview, status: 'queued', text: '' };
    });
    setItems((current) => [...current, ...added]);
    added.forEach((item) => enqueue(item, activeBatch));
  }

  function reset() {
    clearBatch();
    setItems([]);
    setLimitReached(false);
    setFeedback(undefined);
    input.current?.focus();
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
          <h1><LocalizedText message="heading" /></h1>
          <p className="muted"><LocalizedText message="intro" /></p>
        </header>

        <label className="dropzone"
          onDragOver={(event) => event.preventDefault()}
          onDrop={(event) => { event.preventDefault(); addFiles(Array.from(event.dataTransfer.files)); }}>
          <input ref={input} type="file" multiple accept=".jpg,.jpeg,.png,image/jpeg,image/png"
            aria-describedby="upload-hint"
            onChange={(event) => {
              addFiles(Array.from(event.target.files ?? []));
              event.target.value = '';
            }} />
          <span className="primary"><LocalizedText message="choose" /></span>
          <strong><LocalizedText message="drop" /></strong>
          <span className="muted" id="upload-hint"><LocalizedText message="uploadHint" /></span>
        </label>
        {limitReached && <p className="notice" role="alert"><LocalizedText message="batchLimit" /></p>}

        {items.length > 0 && (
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
                        {item.preview ? <Preview key={item.preview} url={item.preview} name={item.file.name} />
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
    </>
  );
}

function Preview({ url, name }: { url: string; name: string }) {
  const { t } = usePreferences();
  const [failed, setFailed] = useState(false);
  return failed ? <span className="muted"><LocalizedText message="noPreview" /></span>
    : <img src={url} alt={t('preview', { name })} onError={() => setFailed(true)} />;
}
