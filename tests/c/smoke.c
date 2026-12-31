/* Links the static libzig-ocr library through include/zig_ocr.h and verifies the C ABI end to end. */
#include <stdio.h>
#include <string.h>

#include "zig_ocr.h"

int main(void) {
  /* Version symbol links and returns valid encoded semver (0 for 0.0.0 is allowed pre-release). */
  (void)ocr_version_v1();

  const uint8_t gray[] = "P5\n3 2\n255\n" "\x00\x30\xff\x00\x60\x80";
  uint32_t sums[2] = {0, 0};
  if (ocr_project_ink_bytes_v1(gray, sizeof gray - 1, 1, 0, 2, 200, sums, 2) != ZIG_OCR_OK ||
      sums[0] != 256 || sums[1] != 72) return 1;
  if (ocr_project_ink_bytes_v1(gray, sizeof gray - 1, 2, 0, 2, 200, sums, 2) != ZIG_OCR_INVALID_ARGUMENT ||
      sums[0] != 256 || sums[1] != 72) return 1;

  if (ocr_project_ink_rows_bytes_v1(gray, sizeof gray - 1, 1, 0, 2, 200, 1, sums, 2) != ZIG_OCR_OK ||
      sums[0] != 152 || sums[1] != 176) return 1;
  if (ocr_project_ink_rows_bytes_v1(gray, sizeof gray - 1, 1, 1, 2, 200, 1, sums, 2) != ZIG_OCR_INVALID_ARGUMENT ||
      sums[0] != 152 || sums[1] != 176) return 1;
  if (ocr_project_ink_rows_bytes_v1(gray, sizeof gray - 1, 0, 0, 3, 200, 3, sums, 2) != ZIG_OCR_INVALID_ARGUMENT ||
      sums[0] != 152 || sums[1] != 176) return 1;

  zig_ocr_ink_image *ink = NULL;
  if (ocr_ink_decode_v1(gray, sizeof gray - 1, &ink) != ZIG_OCR_OK || !ink) return 1;
  if (ocr_ink_columns_v1(ink, 1, 0, 2, 200, sums, 2) != ZIG_OCR_OK ||
      sums[0] != 256 || sums[1] != 72) return 1;
  if (ocr_ink_rows_v1(ink, 1, 0, 2, 200, 1, sums, 2) != ZIG_OCR_OK ||
      sums[0] != 152 || sums[1] != 176) return 1;
  if (ocr_ink_rows_v1(ink, 1, 0, 2, 200, 0, sums, 2) != ZIG_OCR_INVALID_ARGUMENT ||
      ocr_ink_columns_v1(ink, 2, 0, 2, 200, sums, 2) != ZIG_OCR_INVALID_ARGUMENT ||
      sums[0] != 152 || sums[1] != 176) return 1;
  ocr_ink_free_v1(ink);
  if (ocr_ink_decode_v1(NULL, 0, &ink) != ZIG_OCR_INVALID_ARGUMENT || ink) return 1;
  ocr_ink_free_v1(NULL);

  /* Clean form name through C ABI. */
  const char *raw = "me: Abbing Vorname: Elisabeth Wohnu";
  char *cleaned = NULL;
  size_t cleaned_len = 0;
  if (ocr_clean_form_name_v1(raw, strlen(raw), &cleaned, &cleaned_len) != ZIG_OCR_OK) {
    fprintf(stderr, "clean failed: %s\n", ocr_last_error_v1());
    return 1;
  }
  if (cleaned_len != strlen("Abbing Elisabeth") || memcmp(cleaned, "Abbing Elisabeth", cleaned_len) != 0) {
    fprintf(stderr, "unexpected cleaned output: %.*s\n", (int)cleaned_len, cleaned);
    ocr_string_free_v1(cleaned, cleaned_len);
    return 2;
  }
  ocr_string_free_v1(cleaned, cleaned_len);

  /* Invalid arguments & corrupt model bytes must fail gracefully with status codes. */
  zig_ocr_model *model = NULL;
  const uint8_t bad[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
  if (ocr_model_load_bytes_v1(bad, sizeof bad, "bad.safetensors", 15, &model) == ZIG_OCR_OK) {
    ocr_model_free_v1(model);
    return 3;
  }
  if (ocr_model_load_file_v1(NULL, 0, &model) != ZIG_OCR_INVALID_ARGUMENT) {
    return 4;
  }
  if (!*ocr_last_error_v1() || model) return 5;
  const char *fixture = "src/model/fixtures/letter.safetensors";
  const char *image = "src/image/fixtures/bars.pgm";
  if (ocr_model_load_file_v1(fixture, strlen(fixture), &model) != ZIG_OCR_OK || *ocr_last_error_v1()) return 6;
  if (ocr_model_cache_v1(NULL, 0) != ZIG_OCR_INVALID_ARGUMENT) return 70;
  if (ocr_model_cache_v1(model, SIZE_MAX) != ZIG_OCR_INVALID_ARGUMENT) return 71;
  if (ocr_model_cache_hits_v1(model) || ocr_model_cache_v1(model, 1024 * 1024) != ZIG_OCR_OK) return 72;
  const zig_ocr_model *models[] = {model};
  /* Only the original 16-byte prefix exists in this caller. */
  uint64_t legacy[2] = {0, 0};
  zig_ocr_read_options opts = {0};
  opts.size = 16;
  memcpy(legacy, &opts, sizeof legacy);
  zig_ocr_result *first = NULL, *second = NULL;
  if (ocr_recognize_file_v1(models, 1, image, strlen(image), (const void *)legacy, &first) != ZIG_OCR_OK) return 7;
  FILE *fp = fopen(image, "rb");
  uint8_t data[4096];
  if (!fp) return 8;
  const size_t n = fread(data, 1, sizeof data, fp);
  fclose(fp);
  if (ocr_recognize_bytes_v1(models, 1, data, n, NULL, &second) != ZIG_OCR_OK) return 9;
  if (!ocr_model_cache_hits_v1(model)) return 73;
  if (ocr_model_cache_v1(model, 0) != ZIG_OCR_OK || ocr_model_cache_hits_v1(model)) return 74;
  const uint64_t offsets[] = {0,0}, lengths[] = {n,n};
  char *json = NULL;
  size_t len = 0;
  if (ocr_recognize_batch_bytes_v1(models, 1, data, n, offsets, lengths, 2, NULL, &json, &len) != ZIG_OCR_OK) return 10;
  const char *match = strstr(json, "\"text\":\"a\"");
  if (!match || !strstr(match + 1, "\"text\":\"a\"")) return 11;
  ocr_string_free_v1(json, len);
  if (ocr_recognize_batch_files_v1(models, 1, image, strlen(image), NULL, &json, &len) != ZIG_OCR_OK) return 12;
  if (!strstr(json, "\"text\":\"a\"")) return 13;
  ocr_string_free_v1(json, len);
  if (ocr_recognize_batch_files_v1(models, 1, "a\n\nb", 4, NULL, &json, &len) != ZIG_OCR_INVALID_ARGUMENT ||
      json || len || !*ocr_last_error_v1()) return 14;
  ocr_model_free_v1(model);
  memset(data, 0, sizeof data);
  if (strcmp(first->text, "a") || strcmp(second->text, first->text) || !first->word_count) return 15;
  ocr_result_free_v1(first);
  if (strcmp(second->words[0].text, "a")) return 16;
  ocr_result_free_v1(second);
  return 0;
}
