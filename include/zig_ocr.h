/*
 * zig-ocr C ABI (versioned `_v1` symbols).
 *
 * Rules:
 * - Status codes (never exceptions/panics) cross the boundary.
 * - Option structs start with `size = sizeof(...)` so future fields stay ABI-compatible.
 * - Thread-local human-readable error strings are available via `ocr_last_error_v1()`.
 * - Memory allocated by zig-ocr is always freed via the paired `ocr_*_free_v1` function.
 */
#ifndef ZIG_OCR_H
#define ZIG_OCR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum zig_ocr_status {
  ZIG_OCR_OK = 0,
  ZIG_OCR_INVALID_ARGUMENT = 1,
  ZIG_OCR_IO_ERROR = 2,
  ZIG_OCR_INVALID_IMAGE = 3,
  ZIG_OCR_INVALID_MODEL = 4,
  ZIG_OCR_SLIVER_REJECTED = 5,
  ZIG_OCR_OUT_OF_MEMORY = 6,
  ZIG_OCR_UNSUPPORTED = 7
} zig_ocr_status;

typedef struct zig_ocr_model zig_ocr_model;
typedef struct zig_ocr_lexicon zig_ocr_lexicon;
typedef struct zig_ocr_ink_image zig_ocr_ink_image;

typedef struct zig_ocr_read_options {
  /* Must be >= 16 (v0.1.0 layout) or sizeof(zig_ocr_read_options) (40 bytes). */
  uint32_t size;
  /* Page segmentation mode: 0=line, 1=column, 2=block, 3=sparse, 4=auto, 5=multi. */
  uint8_t page_seg_mode;
  /* Preprocess preset: 0=none, 1=card_strip, 2=nlbin, 3=sauvola. */
  uint8_t preprocess_mode;
  /* 1 = strip archival form furniture (Name:/Vorname:/Wohnung:). */
  uint8_t clean_form_name;
  /* 0=NFC, 1=NFD, 2=none. */
  uint8_t unicode_norm;
  /* Target line height when preprocessing (default 120). */
  uint32_t target_height;
  /* CTC decoder beam width: 1=greedy, >1=prefix beam search. */
  uint32_t beam_width;
  /* Worker threads for multi-line pages (0 = auto, 1 = single-threaded). */
  uint32_t threads;
  /* Lexicon shallow-fusion weight (default 0.35 when <= 0). */
  float lexicon_weight;
  /* Optional prefix lexicon handle for beam-search shallow fusion. */
  const zig_ocr_lexicon *lexicon;
  /* 1 = automatically deskew full-page images before segmentation. */
  uint8_t auto_deskew;
  /* 1 = multi-view morphological test-time augmentation consensus on uncertain lines. */
  uint8_t tta;
  uint8_t _reserved[6];
} zig_ocr_read_options;

typedef struct zig_ocr_word {
  const char *text;
  size_t text_len;
  uint32_t left;
  uint32_t top;
  uint32_t width;
  uint32_t height;
  uint32_t line_idx;
  uint8_t confidence;
} zig_ocr_word;

typedef struct zig_ocr_result {
  const char *text;
  size_t text_len;
  const char *raw_text;
  size_t raw_text_len;
  const char *json;
  size_t json_len;
  uint32_t image_width;
  uint32_t image_height;
  uint8_t confidence;
  float entropy;
  uint8_t rejected_sliver;
  const zig_ocr_word *words;
  size_t word_count;
} zig_ocr_result;

typedef struct zig_ocr_preprocess_info {
  uint32_t orig_w;
  uint32_t orig_h;
  uint32_t out_w;
  uint32_t out_h;
  uint32_t band_y0;
  uint32_t band_y1;
  uint8_t quality_score;
} zig_ocr_preprocess_info;

/* C99 layout checks for the offsets read by Bun and the legacy options prefix. */
typedef char zig_ocr_prefix_layout[(offsetof(zig_ocr_read_options, threads) == 16) ? 1 : -1];
typedef char zig_ocr_info_layout[(sizeof(zig_ocr_preprocess_info) == 28 && offsetof(zig_ocr_preprocess_info, quality_score) == 24) ? 1 : -1];
#if UINTPTR_MAX == UINT64_MAX
typedef char zig_ocr_options_layout[(sizeof(zig_ocr_read_options) == 40 &&
    offsetof(zig_ocr_read_options, lexicon) == 24 && offsetof(zig_ocr_read_options, auto_deskew) == 32 &&
    offsetof(zig_ocr_read_options, tta) == 33) ? 1 : -1];
typedef char zig_ocr_result_layout[(sizeof(zig_ocr_result) == 88 && offsetof(zig_ocr_result, json) == 32 && sizeof(zig_ocr_word) == 40) ? 1 : -1];
#endif

/* Library version encoded as major * 10000 + minor * 100 + patch. */
uint32_t ocr_version_v1(void);

/* Thread-local NUL-terminated error message from the last failed C ABI call. */
const char *ocr_last_error_v1(void);

/* Load a .safetensors, .mlmodel, or .traineddata model from disk or memory. */
zig_ocr_status ocr_model_load_file_v1(const char *path, size_t path_len, zig_ocr_model **out_model);
zig_ocr_status ocr_model_load_bytes_v1(const uint8_t *bytes, size_t len, const char *hint, size_t hint_len, zig_ocr_model **out_model);
uint32_t ocr_model_classes_v1(const zig_ocr_model *model);
/* Optional per-model input and logit storage. Disabled by default. Pass
 * 0 to disable or at most 64 MiB for payloads plus fixed entry metadata.
 * Set or reset only between calls with exclusive access to the model.
 * Reconfiguring, quantizing or freeing the model releases all entries. */
zig_ocr_status ocr_model_cache_v1(zig_ocr_model *model, size_t bytes);
uint64_t ocr_model_cache_hits_v1(const zig_ocr_model *model);
zig_ocr_status ocr_model_quantize_int8_v1(zig_ocr_model *model);
zig_ocr_status ocr_model_info_v1(const zig_ocr_model *model, char **out_json, size_t *out_len);
void ocr_model_free_v1(zig_ocr_model *model);

/* Load a newline-delimited (or word\tcount TSV) lexicon for CTC prefix beam search fusion. */
zig_ocr_status ocr_lexicon_load_file_v1(const char *path, size_t path_len, zig_ocr_lexicon **out_lex);
zig_ocr_status ocr_lexicon_load_bytes_v1(const uint8_t *bytes, size_t len, zig_ocr_lexicon **out_lex);
void ocr_lexicon_free_v1(zig_ocr_lexicon *lex);

/* Recognize a single image using one or more loaded models (e.g. German + Fraktur). */
zig_ocr_status ocr_recognize_file_v1(
  const zig_ocr_model *const *models,
  size_t model_count,
  const char *img_path,
  size_t img_path_len,
  const zig_ocr_read_options *options,
  zig_ocr_result **out_result
);

zig_ocr_status ocr_recognize_bytes_v1(
  const zig_ocr_model *const *models,
  size_t model_count,
  const uint8_t *img_bytes,
  size_t img_len,
  const zig_ocr_read_options *options,
  zig_ocr_result **out_result
);

/* Recognize a newline-delimited list of image file paths in parallel across native worker threads,
 * without empty entries, carriage returns or embedded NUL, returning a JSON array of per-image reading objects (free with ocr_string_free_v1). */
zig_ocr_status ocr_recognize_batch_files_v1(
  const zig_ocr_model *const *models,
  size_t model_count,
  const char *paths_newline_utf8,
  size_t paths_len,
  const zig_ocr_read_options *options,
  char **out_json,
  size_t *out_len
);

/* Recognize a batch of encoded in-memory image buffers (PNG/JPEG/TIFF/BMP/PNM) packed into
 * a single contiguous `blobs` buffer with per-item `offsets` and `lengths` arrays in parallel
 * across native worker threads, returning a JSON array of full PageReading objects (including
 * lines and word bounding boxes). Free with ocr_string_free_v1. */
zig_ocr_status ocr_recognize_batch_bytes_v1(
  const zig_ocr_model *const *models,
  size_t model_count,
  const uint8_t *blobs,
  size_t blobs_len,
  const uint64_t *offsets,
  const uint64_t *lengths,
  size_t item_count,
  const zig_ocr_read_options *options,
  char **out_json,
  size_t *out_len
);

void ocr_result_free_v1(zig_ocr_result *result);

/* Segment a page image into JSON line bounding boxes without running recognition. */
zig_ocr_status ocr_segment_file_v1(
  const char *img_path,
  size_t img_path_len,
  uint8_t page_seg_mode,
  uint8_t auto_deskew,
  char **out_json,
  size_t *out_len
);

zig_ocr_status ocr_segment_bytes_v1(
  const uint8_t *img_bytes,
  size_t img_len,
  uint8_t page_seg_mode,
  uint8_t auto_deskew,
  char **out_json,
  size_t *out_len
);

/* Decode once for multiple projections. Input bytes may be released after
 * the call. On failure *out_image is NULL. Free a successful handle exactly
 * once after all reads. Passing NULL to free is safe. The same region, output
 * length and failure rules apply as for the encoded-byte functions below. */
zig_ocr_status ocr_ink_decode_v1(const uint8_t *bytes, size_t len, zig_ocr_ink_image **out_image);
void ocr_ink_free_v1(zig_ocr_ink_image *image);
zig_ocr_status ocr_ink_columns_v1(
  const zig_ocr_ink_image *image, uint32_t x, uint32_t y, uint32_t height,
  uint8_t white, uint32_t *columns, size_t width
);
zig_ocr_status ocr_ink_rows_v1(
  const zig_ocr_ink_image *image, uint32_t x, uint32_t y, uint32_t width,
  uint8_t white, uint32_t bands, uint32_t *sums, size_t count
);

/* Sum max(white - gray, 0) down each column, starting at (x, y).
 * Caller supplies width writable uint32_t entries. The entire rectangle
 * must fit in the decoded image. On failure columns is unchanged. */
zig_ocr_status ocr_project_ink_bytes_v1(
  const uint8_t *img_bytes,
  size_t img_len,
  uint32_t x,
  uint32_t y,
  uint32_t height,
  uint8_t white,
  uint32_t *columns,
  size_t width
);

/* Sum max(white - gray, 0) along each row, split into vertical bands.
 * Band i begins at floor(i * width / bands) relative to x. Supply
 * height * bands uint32_t entries in row-major order, 1 <= bands <= width.
 * On failure the output is unchanged. */
zig_ocr_status ocr_project_ink_rows_bytes_v1(
  const uint8_t *img_bytes,
  size_t img_len,
  uint32_t x,
  uint32_t y,
  uint32_t width,
  uint8_t white,
  uint32_t bands,
  uint32_t *sums,
  size_t count
);

/* Fixed-pitch stamp hypotheses in a pixel rectangle. Pitch is in pixels
 * (4..1024), 3 <= min_cells <= max_cells <= 12. Free JSON with ocr_string_free_v1. */
typedef struct {
  uint32_t x, y, width, height, pitch, min_cells, max_cells;
} zig_ocr_stamp_options;

zig_ocr_status ocr_segment_stamps_bytes_v1(
  const uint8_t *img_bytes,
  size_t img_len,
  const zig_ocr_stamp_options *options,
  char **out_json,
  size_t *out_len
);

/* Preprocess an archival card strip PNG -> cleaned PNG. */
zig_ocr_status ocr_preprocess_file_v1(
  const char *src_path,
  size_t src_len,
  const char *dst_path,
  size_t dst_len,
  uint32_t target_height,
  zig_ocr_preprocess_info *out_info
);

/* Preprocess an archival card strip completely in memory (encoded image bytes -> cleaned PNG bytes).
 * Free returned `out_png` with `ocr_bytes_free_v1`. */
zig_ocr_status ocr_preprocess_bytes_v1(
  const uint8_t *src_bytes,
  size_t src_len,
  uint32_t target_height,
  zig_ocr_preprocess_info *out_info,
  uint8_t **out_png,
  size_t *out_png_len
);

/* Trim dark microfilm edge band in-place on a PNG file. Writes 1 to *out_trimmed if trimmed. */
zig_ocr_status ocr_trim_film_edge_file_v1(
  const char *png_path,
  size_t path_len,
  uint8_t *out_trimmed,
  uint32_t *out_width
);

/* Trim dark microfilm edge band in memory. When trimmed, sets *out_trimmed=1 and allocates
 * PNG bytes in *out_png (free with ocr_bytes_free_v1); otherwise sets *out_png=NULL. */
zig_ocr_status ocr_trim_film_edge_bytes_v1(
  const uint8_t *src_bytes,
  size_t src_len,
  uint8_t *out_trimmed,
  uint32_t *out_width,
  uint8_t **out_png,
  size_t *out_png_len
);

/* Strip archival form furniture from a raw UTF-8 string. Free result with ocr_string_free_v1. */
zig_ocr_status ocr_clean_form_name_v1(
  const char *raw,
  size_t raw_len,
  char **out_text,
  size_t *out_len
);

void ocr_string_free_v1(char *ptr, size_t len);
void ocr_bytes_free_v1(uint8_t *ptr, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* ZIG_OCR_H */
