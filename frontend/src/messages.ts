const vi = {
  appName: 'OCR chữ viết tay',
  heading: 'Nhận dạng chữ viết tay tiếng Anh',
  intro: 'Tải ảnh đã cắt theo từng dòng, rồi rà soát bản chép trước khi xuất văn bản.',
  choose: 'Chọn ảnh',
  drop: 'hoặc kéo thả vào đây',
  uploadHint: 'JPG hoặc PNG · Tối đa 10 ảnh · 25 MB mỗi ảnh',
  batchLimit: 'Nhóm chỉ chứa tối đa 10 ảnh. Hãy bắt đầu nhóm mới để thêm ảnh khác.',
  transcript: 'Bản chép',
  progress: '{complete}/{total} ảnh đã nhận dạng',
  newBatch: 'Bắt đầu nhóm mới',
  noPreview: 'Không có ảnh xem trước',
  preview: 'Ảnh xem trước của {name}',
  queued: 'Đang chờ xử lý…',
  processing: 'Đang nhận dạng…',
  sessionOnly: 'Ảnh và bản chép chỉ được giữ trong phiên trang này.',
  network_error: 'Không kết nối được với dịch vụ nhận dạng.',
  image_too_large: 'Ảnh vượt quá giới hạn 25 MB.',
  unsupported_format: 'Chỉ hỗ trợ ảnh JPG hoặc PNG.',
  invalid_image: 'Không đọc được ảnh.',
  empty_transcript: 'Không nhận dạng được chữ nào trong ảnh.',
  model_unavailable: 'Mô hình nhận dạng cục bộ chưa sẵn sàng.',
  inference_failed: 'Nhận dạng thất bại. Hãy thử lại ảnh này.',
  unknown_error: 'Không thể nhận dạng ảnh.',
};

export function t(key: keyof typeof vi, values: Record<string, string | number> = {}): string {
  return vi[key].replace(/\{(\w+)\}/g, (placeholder, name: string) => String(values[name] ?? placeholder));
}
