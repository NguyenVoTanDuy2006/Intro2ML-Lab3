export const maxImageBytes = 25_000_000;

const serverErrors = [
  'image_too_large', 'unsupported_format', 'invalid_image',
  'empty_transcript', 'model_unavailable', 'inference_failed', 'no_lines',
  'azure_unavailable', 'azure_image_size', 'azure_rate_limited', 'azure_timeout', 'azure_failed',
  'segmenter_unavailable',
  'ocr_space_unavailable', 'ocr_space_auth', 'ocr_space_image_size', 'ocr_space_rate_limited',
  'ocr_space_timeout', 'ocr_space_failed',
  'kraken_unavailable', 'kraken_timeout', 'kraken_failed',
  'segmentation_expired', 'segmentation_too_large',
] as const;
export type TranscriptionErrorCode = typeof serverErrors[number] | 'network_error' | 'unknown_error';

export class TranscriptionError extends Error {
  constructor(readonly code: TranscriptionErrorCode, readonly preprocessedPreview?: string) {
    super(code);
  }
}

export type ModelCatalog = { models: string[]; default_model: string | null };
export type ImageMode = 'line' | 'page';
const pageSegmenters = ['azure', 'ocr-space', 'kraken', 'projection'] as const;
export type PageSegmenter = typeof pageSegmenters[number];
export type InspectionMode = 'single' | 'multiple';
export type PaddingColor = 'black' | 'white';
export type PreprocessingSettings = { paddingColor: PaddingColor; upscale: boolean; contrast: number };
export type SegmentedLine = { number: number; crop_preview?: string };
export type PageSegmentation = { id: string; lines: SegmentedLine[] };
export type InspectionLine = {
  number: number;
  box: [number, number, number, number];
  crop_preview?: string;
  preprocessed_preview?: string;
  padding_color?: PaddingColor;
  padding_tblr?: [number, number, number, number];
  transcript?: string;
  error?: 'empty_transcript' | 'inference_failed';
};
export type ImageInspection = { lines: InspectionLine[] };
type PageLine = SegmentedLine & { preprocessed_preview?: string } & (
  { transcript: string; error?: never } |
  { transcript?: never; error: 'empty_transcript' | 'inference_failed' }
);

export async function fetchModels(signal: AbortSignal): Promise<ModelCatalog> {
  const response = await fetch('/api/models', { signal, cache: 'no-store' });
  if (!response.ok) throw new Error('Could not load OCR models');
  return response.json();
}

async function post(url: string, signal: AbortSignal, body?: FormData) {
  const response = await fetch(url, { method: 'POST', body, signal });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const code = serverErrors.find((error) => error === data?.code);
    throw new TranscriptionError(code ?? 'unknown_error', data?.preprocessed_preview);
  }
  return data;
}

function imageForm(file: File) {
  if (file.size > maxImageBytes) throw new TranscriptionError('image_too_large');
  const form = new FormData();
  form.append('file', file);
  return form;
}

function transcriptionQuery(model?: string, settings?: PreprocessingSettings) {
  const query = new URLSearchParams();
  if (model) query.set('model', model);
  if (settings) {
    query.set('padding_color', settings.paddingColor);
    query.set('upscale', String(settings.upscale));
    query.set('contrast', String(settings.contrast));
  }
  return query.size ? `?${query}` : '';
}

export async function transcribe(file: File, signal: AbortSignal, model?: string, settings?: PreprocessingSettings): Promise<{ transcript: string; preprocessed_preview?: string }> {
  const query = transcriptionQuery(model, settings);
  const data = await post(`/api/transcriptions${query}`, signal, imageForm(file));
  if (typeof data?.transcript !== 'string' || !data.transcript.trim()) {
    throw new TranscriptionError('empty_transcript');
  }
  return data;
}

export async function inspectImage(
  file: File, signal: AbortSignal, mode: InspectionMode, segmenter?: PageSegmenter, model?: string,
  paddingColor: PaddingColor = 'white', upscale = false, contrast = 100, preprocessBeforeSplit = false,
): Promise<ImageInspection> {
  const query = new URLSearchParams({ mode });
  if (segmenter) query.set('segmenter', segmenter);
  if (model) query.set('model', model);
  query.set('padding_color', paddingColor);
  query.set('upscale', String(upscale));
  query.set('contrast', String(contrast));
  query.set('preprocess_before_split', String(preprocessBeforeSplit));
  const data = await post(`/api/inspections?${query.toString()}`, signal, imageForm(file));
  if (!Array.isArray(data?.lines) || !data.lines.length) throw new TranscriptionError('unknown_error');
  return data;
}

export async function segmentPage(
  file: File, signal: AbortSignal, segmenter: PageSegmenter,
): Promise<PageSegmentation> {
  const data = await post(`/api/page-segmentations?segmenter=${segmenter}`, signal, imageForm(file));
  if (typeof data?.id !== 'string' || !Array.isArray(data?.lines) || !data.lines.length) {
    throw new TranscriptionError('unknown_error');
  }
  return data;
}

export async function transcribeSegmentation(id: string, signal: AbortSignal, model?: string, settings?: PreprocessingSettings): Promise<PageLine[]> {
  const query = transcriptionQuery(model, settings);
  const data = await post(`/api/page-segmentations/${encodeURIComponent(id)}/transcriptions${query}`, signal);
  if (!Array.isArray(data?.lines) || !data.lines.length) throw new TranscriptionError('unknown_error');
  return data.lines;
}

export function releaseSegmentation(id: string) {
  void fetch(`/api/page-segmentations/${encodeURIComponent(id)}`, { method: 'DELETE', keepalive: true })
    .catch(() => {});
}

export async function fetchPageSegmenters(signal: AbortSignal): Promise<PageSegmenter[]> {
  const response = await fetch('/api/page-segmenters', { signal, cache: 'no-store' });
  if (!response.ok) return [];
  const segmenters: unknown = await response.json();
  return Array.isArray(segmenters)
    ? segmenters.filter((value): value is PageSegmenter => pageSegmenters.some((id) => id === value))
    : [];
}
