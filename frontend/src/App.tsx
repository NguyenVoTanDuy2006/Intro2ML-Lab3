import { useEffect, useRef, useState } from 'react';
import { maxImageBytes, transcribe, TranscriptionError } from './api';
import type { TranscriptionErrorCode } from './api';
import { t } from './messages';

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
  const batch = useRef<Batch | null>(null);
  const input = useRef<HTMLInputElement>(null);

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
    input.current?.focus();
  }

  const completed = items.filter((item) => item.status === 'complete');

  return (
    <>
      <main className="main-content">
        <header className="page-heading">
          <p className="brand">{t('appName')}</p>
          <h1>{t('heading')}</h1>
          <p className="muted">{t('intro')}</p>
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
          <span className="primary">{t('choose')}</span>
          <strong>{t('drop')}</strong>
          <span className="muted" id="upload-hint">{t('uploadHint')}</span>
        </label>
        {limitReached && <p className="notice" role="alert">{t('batchLimit')}</p>}

        {items.length > 0 && (
          <section className="results" aria-labelledby="results-title">
            <div className="result-heading">
              <div>
                <h2 id="results-title">{t('transcript')}</h2>
                <p className="muted">{t('progress', { complete: completed.length, total: items.length })}</p>
              </div>
              <div className="row">
                <button className="quiet" onClick={reset}>
                  {t('newBatch')}
                </button>
              </div>
            </div>
            <ol className="transcriptions">
              {items.map((item) => (
                <li key={item.id}>
                  <article className="transcription">
                    <h3>{item.file.name}</h3>
                    <div className="workspace-grid">
                      <div className="source-panel">
                        {item.preview ? <Preview key={item.preview} url={item.preview} name={item.file.name} />
                          : <span className="muted">{t('noPreview')}</span>}
                      </div>
                      <div className="result-panel">
                        {item.status === 'complete' ? (
                          <p lang="en">{item.text}</p>
                        ) : (
                          <p className={item.status === 'error' ? 'alert' : 'muted'} role="status">
                            {t(item.status === 'error' ? item.error ?? 'unknown_error' : item.status)}
                          </p>
                        )}
                      </div>
                    </div>
                  </article>
                </li>
              ))}
            </ol>
          </section>
        )}
        <footer className="muted">{t('sessionOnly')}</footer>
      </main>
    </>
  );
}

function Preview({ url, name }: { url: string; name: string }) {
  const [failed, setFailed] = useState(false);
  return failed ? <span className="muted">{t('noPreview')}</span>
    : <img src={url} alt={t('preview', { name })} onError={() => setFailed(true)} />;
}
