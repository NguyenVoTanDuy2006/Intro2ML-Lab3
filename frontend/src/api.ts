export const maxImageBytes = 25_000_000;

const serverErrors = [
  'image_too_large', 'unsupported_format', 'invalid_image',
  'empty_transcript', 'model_unavailable', 'inference_failed', 'no_lines',
  'azure_unavailable', 'azure_image_size', 'azure_rate_limited', 'azure_timeout', 'azure_failed',
] as const;
export type TranscriptionErrorCode = typeof serverErrors[number] | 'network_error' | 'unknown_error';

export class TranscriptionError extends Error {
  constructor(readonly code: TranscriptionErrorCode) {
    super(code);
  }
}

export type ModelCatalog = { models: string[]; default_model: string | null };
export type ImageMode = 'line' | 'page';
export type PageSegmenter = 'local' | 'azure';
type PageLine = { number: number } & (
  { transcript: string; error?: never } |
  { transcript?: never; error: 'empty_transcript' | 'inference_failed' }
);

export async function fetchModels(signal: AbortSignal): Promise<ModelCatalog> {
  const response = await fetch('/api/models', { signal, cache: 'no-store' });
  if (!response.ok) throw new Error('Could not load OCR models');
  return response.json();
}

async function uploadImage(
  file: File, signal: AbortSignal, mode: ImageMode, model?: string, segmenter: PageSegmenter = 'local',
) {
  if (file.size > maxImageBytes) throw new TranscriptionError('image_too_large');

  const form = new FormData();
  form.append('file', file);
  const endpoint = mode === 'page' ? '/api/page-transcriptions' : '/api/transcriptions';
  const params = new URLSearchParams();
  if (model) params.set('model', model);
  if (mode === 'page' && segmenter === 'azure') params.set('segmenter', segmenter);
  const url = params.size ? `${endpoint}?${params}` : endpoint;
  const response = await fetch(url, { method: 'POST', body: form, signal });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const code = serverErrors.find((error) => error === data?.code);
    throw new TranscriptionError(code ?? 'unknown_error');
  }
  return data;
}

export async function transcribe(file: File, signal: AbortSignal, model?: string): Promise<string> {
  const data = await uploadImage(file, signal, 'line', model);
  if (typeof data?.transcript !== 'string' || !data.transcript.trim()) {
    throw new TranscriptionError('empty_transcript');
  }
  return data.transcript;
}

export async function transcribePage(
  file: File, signal: AbortSignal, model?: string, segmenter: PageSegmenter = 'local',
): Promise<PageLine[]> {
  const data = await uploadImage(file, signal, 'page', model, segmenter);
  if (!Array.isArray(data?.lines) || !data.lines.length) throw new TranscriptionError('unknown_error');
  return data.lines;
}

export async function fetchAzureAvailability(signal: AbortSignal): Promise<boolean> {
  const response = await fetch('/api/page-segmenters', { signal, cache: 'no-store' });
  if (!response.ok) return false;
  const segmenters: unknown = await response.json();
  return Array.isArray(segmenters) && segmenters.includes('azure');
}
