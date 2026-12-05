export const maxImageBytes = 25_000_000;

const serverErrors = [
  'image_too_large', 'unsupported_format', 'invalid_image',
  'empty_transcript', 'model_unavailable', 'inference_failed',
] as const;
export type TranscriptionErrorCode = typeof serverErrors[number] | 'network_error' | 'unknown_error';

export class TranscriptionError extends Error {
  constructor(readonly code: TranscriptionErrorCode) {
    super(code);
  }
}

export async function transcribe(file: File, signal: AbortSignal): Promise<string> {
  if (file.size > maxImageBytes) throw new TranscriptionError('image_too_large');

  const form = new FormData();
  form.append('file', file);
  const response = await fetch('/api/transcriptions', { method: 'POST', body: form, signal });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const code = serverErrors.find((error) => error === data?.code);
    throw new TranscriptionError(code ?? 'unknown_error');
  }
  if (typeof data?.transcript !== 'string' || !data.transcript.trim()) {
    throw new TranscriptionError('empty_transcript');
  }
  return data.transcript;
}
