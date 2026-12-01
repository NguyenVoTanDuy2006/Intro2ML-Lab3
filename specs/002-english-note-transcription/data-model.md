# Data Model: English Handwritten Note Transcription

## Persistence Boundary

The application has no durable batch, image, or transcript records. The browser owns the active batch in page memory. The server accepts one image per request, uses request-scoped upload data for inference, returns a result/error, and closes the upload. No session identifier, database row, object-store key, or recovery token is created.

## Entities

### Batch Session

| Field | Type | Rules |
|---|---|---|
| items | ordered list of Image Items | 1–10 items; order is the user's selection order |
| lifecycle | active or cleared | Cleared on refresh, pagehide/navigation, or explicit new-batch reset |

The batch is a browser-only concept. It has no server ID and is not serialized to browser storage.

### Image Item

| Field | Type | Rules |
|---|---|---|
| item_id | client-generated opaque ID | Unique for each selection; filenames are not identifiers |
| position | integer | Stable zero-based or one-based order for the lifetime of the active batch |
| file | browser File object | JPEG/JPG or PNG; size at most 25,000,000 bytes |
| filename | string | Display metadata only; duplicate names are allowed |
| preview_url | object URL | Revoked when the item/batch is cleared |
| status | queued, processing, complete, error | Only this item changes when its request completes or is retried |
| original_text | string or absent | Set only after successful non-empty recognition |
| edited_text | string or absent | User-visible current value; initially equals original_text |
| error_code | string or absent | Stable code for UI mapping; no raw traceback or file contents |
| error_message | string or absent | Vietnamese user-facing message |
| attempt_count | integer | Incremented when recognition is attempted/retried |

### Transcript Value

A successful transcription is represented by the pair `original_text` and `edited_text`. Editing changes only `edited_text`; copy and TXT export read `edited_text`. A blank recognition result is an error rather than a successful empty transcript. For a pending or failed image, TXT export emits an empty line at that image's position.

## State Transitions

| Current state | Event | Next state | Effect |
|---|---|---|---|
| queued | worker begins request | processing | Keep item position and preview |
| processing | non-empty transcript returned | complete | Set original_text and edited_text |
| processing | validation/model/inference error | error | Set error code/message for this item only |
| error | user retries | processing | Resend only this File; preserve all other items and edits |
| any | page session ends/reset | cleared | Drop references and revoke preview URLs; no restoration |

## Validation and Export Rules

- Enforce at most 10 accepted items per batch. A rejected 11th item does not reorder or replace existing items.
- Enforce 25,000,000 bytes per image in both browser feedback and server validation.
- Validate actual decoded content as JPEG or PNG; a filename/MIME match alone is insufficient.
- Preserve independent identity when filenames repeat.
- Copy-one reads the selected item's edited_text. Copy-all includes completed edited_text values in original order. TXT includes exactly one line per accepted batch item, with empty slots for queued, processing, or error items.
- Store no image bytes, previews, or transcript in localStorage, sessionStorage, IndexedDB, service-worker cache, database, or durable server files.