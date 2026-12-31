/**
 * Bun FFI binding for `zig-ocr` (`libzig-ocr`).
 *
 * Looks up the local Zig build (`zig-out/lib`) first, then `prebuilt/<platform>/`,
 * keeping models and prefix lexicons resident in native memory with zero subprocess
 * or Python overhead.
 */
import { existsSync, readFileSync } from 'node:fs'
import { arch, platform } from 'node:os'
import { join } from 'node:path'
import { CString, dlopen, FFIType, ptr, read, suffix, toArrayBuffer } from 'bun:ffi'

const NAME = 'zig-ocr'
const LIB_FILE = suffix === 'dll' ? `${NAME}.dll` : `lib${NAME}.${suffix}`
const BIN_FILE = platform() === 'win32' ? 'ocr.exe' : 'ocr'

export function platformSlug(): string | null {
  const key = `${platform()}-${arch()}`
  const slugs: Record<string, string> = {
    'darwin-arm64': 'darwin-arm64',
    'darwin-x64': 'darwin-x64',
    'linux-arm64': 'linux-arm64',
    'linux-x64': 'linux-x64',
    'win32-x64': 'windows-x64',
    'win32-arm64': 'windows-arm64',
    'freebsd-x64': 'freebsd-x64',
  }
  return slugs[key] ?? null
}

/** Linux exposes usable AVX state via the avx flag. Require v3 on every CPU. */
export function supportsX86V3(info: string): boolean {
  const cpus = [...info.matchAll(/^flags\s*:\s*(.*)$/gm)]
  const required = 'lm cmov cx8 cx16 fxsr mmx sse sse2 pni ssse3 sse4_1 sse4_2 popcnt lahf_lm avx avx2 bmi1 bmi2 f16c fma movbe xsave'.split(' ')
  return cpus.length > 0 && cpus.every(([, line]) => {
    const flags = new Set(line!.trim().split(/\s+/))
    return required.every(flag => flags.has(flag)) && (flags.has('abm') || flags.has('lzcnt'))
  })
}

/** Linux arm64 AT_HWCAP covers all usable CPUs. Require FP, ASIMD and
 * ASIMDDP in a complete little-endian ELF64 auxiliary vector. */
export function supportsArmDotProduct(auxv: Uint8Array): boolean {
  if (auxv.byteLength % 16) return false
  const view = new DataView(auxv.buffer, auxv.byteOffset, auxv.byteLength)
  const required = (1n << 20n) | 3n
  let found = false
  for (let offset = 0; offset < view.byteLength; offset += 16) {
    const tag = view.getBigUint64(offset, true)
    if (tag === 0n) return found
    if (tag !== 16n) continue
    if (found || (view.getBigUint64(offset + 8, true) & required) !== required) return false
    found = true
  }
  return false
}

function hostSupportsArmDotProduct(): boolean {
  try {
    return supportsArmDotProduct(readFileSync('/proc/self/auxv'))
  }
  catch {
    return false
  }
}

let cachedLinuxV3: boolean | null = null
function hostSupportsV3(): boolean {
  if (cachedLinuxV3 !== null) return cachedLinuxV3
  if (platform() !== 'linux' || arch() !== 'x64') {
    cachedLinuxV3 = false
    return false
  }
  try {
    const info = readFileSync('/proc/cpuinfo', 'utf8')
    cachedLinuxV3 = supportsX86V3(info)
  }
  catch {
    cachedLinuxV3 = false
  }
  return cachedLinuxV3
}

export function candidatePaths(root = join(import.meta.dir, '..')): string[] {
  const slug = platformSlug()
  const paths: string[] = []
  const envLib = typeof process !== 'undefined' ? process.env.ZIG_OCR_LIB : undefined
  if (envLib) paths.push(envLib)
  paths.push(join(root, 'zig-out', 'lib', LIB_FILE), join(root, 'zig-out', 'bin', LIB_FILE))
  if (slug) {
    if (slug === 'linux-arm64' && hostSupportsArmDotProduct()) {
      paths.push(join(root, 'prebuilt', slug, `lib${NAME}-dotprod.${suffix}`))
    }
    if (slug === 'linux-x64' && hostSupportsV3()) {
      paths.push(join(root, 'prebuilt', slug, `lib${NAME}-avx2.${suffix}`))
    }
    paths.push(join(root, 'prebuilt', slug, LIB_FILE))
  }
  return paths
}

/** Locate the standalone native `ocr` CLI binary shipped with this package. */
export function ocrBinaryPath(root = join(import.meta.dir, '..')): string | null {
  const slug = platformSlug()
  const paths = [join(root, 'zig-out', 'bin', BIN_FILE)]
  if (slug) paths.push(join(root, 'prebuilt', slug, BIN_FILE))
  return paths.find(p => existsSync(p)) ?? null
}

const symbols = {
  ocr_version_v1: { args: [], returns: FFIType.u32 },
  ocr_last_error_v1: { args: [], returns: FFIType.ptr },
  ocr_model_load_file_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  ocr_model_load_bytes_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  ocr_model_classes_v1: { args: [FFIType.ptr], returns: FFIType.u32 },
  ocr_model_cache_v1: { args: [FFIType.ptr, FFIType.u64], returns: FFIType.i32 },
  ocr_model_cache_hits_v1: { args: [FFIType.ptr], returns: FFIType.u64 },
  ocr_model_quantize_int8_v1: { args: [FFIType.ptr], returns: FFIType.i32 },
  ocr_model_info_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  ocr_model_free_v1: { args: [FFIType.ptr], returns: FFIType.void },
  ocr_lexicon_load_file_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  ocr_lexicon_load_bytes_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  ocr_lexicon_free_v1: { args: [FFIType.ptr], returns: FFIType.void },
  ocr_recognize_file_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  ocr_recognize_bytes_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  ocr_recognize_batch_files_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  ocr_recognize_batch_bytes_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  ocr_result_free_v1: { args: [FFIType.ptr], returns: FFIType.void },
  ocr_segment_file_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.u8, FFIType.u8, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  ocr_segment_bytes_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.u8, FFIType.u8, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  ocr_ink_decode_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  ocr_ink_free_v1: { args: [FFIType.ptr], returns: FFIType.void },
  ocr_ink_columns_v1: { args: [FFIType.ptr, FFIType.u32, FFIType.u32, FFIType.u32, FFIType.u8, FFIType.ptr, FFIType.u64], returns: FFIType.i32 },
  ocr_ink_rows_v1: { args: [FFIType.ptr, FFIType.u32, FFIType.u32, FFIType.u32, FFIType.u8, FFIType.u32, FFIType.ptr, FFIType.u64], returns: FFIType.i32 },
  ocr_project_ink_rows_bytes_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.u32, FFIType.u32, FFIType.u8, FFIType.u32, FFIType.ptr, FFIType.u64], returns: FFIType.i32 },
  ocr_project_ink_bytes_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.u32, FFIType.u32, FFIType.u8, FFIType.ptr, FFIType.u64], returns: FFIType.i32 },
  ocr_segment_stamps_bytes_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  ocr_preprocess_file_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.ptr], returns: FFIType.i32 },
  ocr_preprocess_bytes_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.ptr, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  ocr_trim_film_edge_file_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  ocr_trim_film_edge_bytes_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  ocr_clean_form_name_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  ocr_string_free_v1: { args: [FFIType.ptr, FFIType.u64], returns: FFIType.void },
  ocr_bytes_free_v1: { args: [FFIType.ptr, FFIType.u64], returns: FFIType.void },
} as const

export function loadFirstAvailable<T>(paths: string[], open: (path: string) => T): T {
  const errors: string[] = []
  for (const path of paths) {
    try { return open(path) }
    catch (err) { errors.push(path + ' ' + String(err)) }
  }
  throw new Error('zig-ocr could not load a native library. Run zig build lib or install a matching prebuilt library.\n' + errors.join('\n'))
}

function load() {
  return loadFirstAvailable(candidatePaths(), path => dlopen(path, symbols))
}

const lib = load()
const encoder = new TextEncoder()

export const Status = {
  ok: 0,
  invalidArgument: 1,
  ioError: 2,
  invalidImage: 3,
  invalidModel: 4,
  sliverRejected: 5,
  outOfMemory: 6,
  unsupported: 7,
} as const

export const PageSegMode = {
  line: 0,
  column: 1,
  block: 2,
  sparse: 3,
  auto: 4,
  multi: 5,
} as const

export type PageSegModeName = keyof typeof PageSegMode

export const PreprocessMode = {
  none: 0,
  cardStrip: 1,
  nlbin: 2,
  sauvola: 3,
} as const

export type PreprocessModeName = keyof typeof PreprocessMode

export class OcrError extends Error {
  constructor(public readonly status: number, detail?: string) {
    super(`zig-ocr failed (status ${status})${detail ? `: ${detail}` : ''}`)
  }
}

function lastError(): string {
  const p = lib.symbols.ocr_last_error_v1()
  if (!p) return ''
  return new CString(p).toString()
}

function takeOwnedString(outPtr: BigUint64Array, outLen: BigUint64Array): string {
  const handle = outPtr[0]!
  const p = Number(handle)
  const len = Number(outLen[0]!)
  try {
    return p && len > 0 ? new CString(p as any, 0, len).toString() : ''
  }
  finally {
    if (handle !== 0n) lib.symbols.ocr_string_free_v1(handle, len)
  }
}

function takeOwnedBytes(outPtr: BigUint64Array, outLen: BigUint64Array): Uint8Array | null {
  const handle = outPtr[0]!
  const p = Number(handle)
  const len = Number(outLen[0]!)
  if (handle === 0n || !p || len <= 0) return null
  try {
    // Copy into a JS-owned Uint8Array before freeing the native buffer.
    return new Uint8Array(toArrayBuffer(p as any, 0, len)).slice()
  }
  finally {
    lib.symbols.ocr_bytes_free_v1(handle, len)
  }
}

/** Library version encoded as major * 10000 + minor * 100 + patch. */
export function version(): number {
  return lib.symbols.ocr_version_v1()
}

export interface ModelInfo {
  vgsl: string
  layers: number
  params: number
  ram_bytes: number
  classes: number
  quantized: boolean
  seg_type: string
  norm_mode: string
}

export interface SegmentationResult {
  width: number
  height: number
  lines: Array<{ id: number, bbox: [number, number, number, number] }>
}

export interface ReadOptions {
  mode?: PageSegModeName
  preprocess?: PreprocessModeName
  cleanFormName?: boolean
  unicodeNorm?: 'nfc' | 'nfd' | 'none'
  targetHeight?: number
  beamWidth?: number
  /** Worker threads for multi-line pages (`0` = auto up to 4, `1` = single-threaded). */
  threads?: number
  /** Optional prefix lexicon handle for CTC prefix beam search shallow fusion. */
  lexicon?: OcrLexicon
  /** Lexicon shallow-fusion weight (default `0.35`). */
  lexiconWeight?: number
  /** Automatically deskew full-page images before segmentation. */
  autoDeskew?: boolean
  /** Multi-view morphological TTA (stroke-thinned + darkened consensus) on uncertain lines. */
  tta?: boolean
}

export interface OcrWord {
  text: string
  conf: number
  left: number
  top: number
  width: number
  height: number
}

export interface OcrLineReading {
  id: number
  bbox: [number, number, number, number]
  confidence: number
  entropy: number
  text: string
  words: OcrWord[]
}

export interface OcrReading {
  text: string
  rawText: string
  confidence: number
  entropy: number
  width: number
  height: number
  rejectedSliver: boolean
  lines: OcrLineReading[]
  words: OcrWord[]
}

export interface BatchReadingItem {
  ok: boolean
  rejectedSliver: boolean
  confidence: number
  entropy: number
  width: number
  height: number
  ms: number
  text: string
  rawText: string
  error?: string
}

export interface BatchPageReadingItem extends BatchReadingItem {
  lines: OcrLineReading[]
  words: OcrWord[]
}

export interface PreprocessBytesResult {
  ok: boolean
  reason?: string
  png?: Uint8Array
  orig?: [number, number]
  out?: [number, number]
  bandY?: [number, number]
  quality?: number
}

export interface PreprocessResult {
  ok: boolean
  reason?: string
  src: string
  dst?: string
  orig?: [number, number]
  out?: [number, number]
  bandY?: [number, number]
  quality?: number
}

function encodeOptions(opts: ReadOptions = {}): ArrayBuffer {
  // Matches C struct `zig_ocr_read_options` (40 bytes):
  // 0:  u32 size (40)
  // 4:  u8 page_seg_mode, u8 preprocess_mode, u8 clean_form_name, u8 unicode_norm
  // 8:  u32 target_height
  // 12: u32 beam_width
  // 16: u32 threads
  // 20: f32 lexicon_weight
  // 24: u64 lexicon ptr
  // 32: u8 auto_deskew, 33: u8 tta (+ 6 bytes padding)
  const buf = new ArrayBuffer(40)
  const view = new DataView(buf)
  view.setUint32(0, 40, true)
  view.setUint8(4, PageSegMode[opts.mode ?? 'line'])
  view.setUint8(5, PreprocessMode[opts.preprocess ?? 'none'])
  view.setUint8(6, opts.cleanFormName ? 1 : 0)
  view.setUint8(7, opts.unicodeNorm === 'nfd' ? 1 : opts.unicodeNorm === 'none' ? 2 : 0)
  view.setUint32(8, opts.targetHeight ?? 120, true)
  view.setUint32(12, opts.beamWidth ?? (opts.lexicon ? 5 : 1), true)
  view.setUint32(16, opts.threads ?? 0, true)
  view.setFloat32(20, opts.lexiconWeight ?? 0.35, true)
  view.setBigUint64(24, opts.lexicon ? opts.lexicon.handle : 0n, true)
  view.setUint8(32, opts.autoDeskew ? 1 : 0)
  view.setUint8(33, opts.tta ? 1 : 0)
  return buf
}

function decodeResultPtr(resPtr: number): OcrReading {
  const jsonPtr = Number(read.ptr(resPtr as any, 32))
  const jsonStr = jsonPtr ? new CString(jsonPtr as any).toString() : '{}'
  const parsed = JSON.parse(jsonStr) as {
    width?: number
    height?: number
    confidence?: number
    entropy?: number
    text?: string
    raw_text?: string
    lines?: OcrLineReading[]
  }
  const lines = Array.isArray(parsed.lines) ? parsed.lines : []
  const words = lines.flatMap(l => l.words ?? [])
  return {
    text: parsed.text ?? '',
    rawText: parsed.raw_text ?? '',
    confidence: parsed.confidence ?? 0,
    entropy: parsed.entropy ?? 1,
    width: parsed.width ?? 0,
    height: parsed.height ?? 0,
    rejectedSliver: false,
    lines,
    words,
  }
}

/** Resident native frequency-weighted prefix lexicon for CTC beam-search shallow fusion. */
export class OcrLexicon {
  #handle: bigint

  private constructor(handle: bigint) {
    this.#handle = handle
  }

  /** Load newline-delimited words (or `word\tcount` TSV) from a file. */
  static load(filePath: string): OcrLexicon {
    const pathBytes = encoder.encode(filePath)
    const outPtr = new BigUint64Array(1)
    const status = lib.symbols.ocr_lexicon_load_file_v1(ptr(pathBytes), pathBytes.length, ptr(outPtr))
    if (status !== Status.ok || outPtr[0] === 0n) {
      throw new OcrError(status, lastError())
    }
    return new OcrLexicon(outPtr[0]!)
  }

  /** Build a resident lexicon directly from a UTF-8 string or word array. */
  static fromText(textOrWords: string | readonly string[]): OcrLexicon {
    const text = typeof textOrWords === 'string' ? textOrWords : textOrWords.join('\n')
    const bytes = encoder.encode(text)
    const outPtr = new BigUint64Array(1)
    const status = lib.symbols.ocr_lexicon_load_bytes_v1(bytes.length > 0 ? ptr(bytes) : null, bytes.length, ptr(outPtr))
    if (status !== Status.ok || outPtr[0] === 0n) {
      throw new OcrError(status, lastError())
    }
    return new OcrLexicon(outPtr[0]!)
  }

  get handle(): bigint {
    if (this.#handle === 0n) throw new OcrError(Status.invalidArgument, 'lexicon is closed')
    return this.#handle
  }

  close(): void {
    if (this.#handle !== 0n) {
      lib.symbols.ocr_lexicon_free_v1(this.#handle)
      this.#handle = 0n
    }
  }

  [Symbol.dispose](): void {
    this.close()
  }
}

/** Resident native OCR/HTR model handle (supports `.safetensors`, `.mlmodel`, `.traineddata`). */
export class OcrModel {
  #handle: bigint

  private constructor(handle: bigint) {
    this.#handle = handle
  }

  static load(modelPath: string): OcrModel {
    const pathBytes = encoder.encode(modelPath)
    const outPtr = new BigUint64Array(1)
    const status = lib.symbols.ocr_model_load_file_v1(ptr(pathBytes), pathBytes.length, ptr(outPtr))
    if (status !== Status.ok || outPtr[0] === 0n) {
      throw new OcrError(status, lastError())
    }
    return new OcrModel(outPtr[0]!)
  }

  static loadBytes(bytes: Uint8Array, hint = ''): OcrModel {
    const hintBytes = encoder.encode(hint)
    const outPtr = new BigUint64Array(1)
    const status = lib.symbols.ocr_model_load_bytes_v1(
      ptr(bytes),
      bytes.length,
      hintBytes.length > 0 ? ptr(hintBytes) : null,
      hintBytes.length,
      ptr(outPtr),
    )
    if (status !== Status.ok || outPtr[0] === 0n) {
      throw new OcrError(status, lastError())
    }
    return new OcrModel(outPtr[0]!)
  }

  get handle(): bigint {
    if (this.#handle === 0n) throw new OcrError(Status.invalidArgument, 'model is closed')
    return this.#handle
  }

  get numClasses(): number {
    return lib.symbols.ocr_model_classes_v1(this.handle)
  }

  /** Reset the per-model tensor cache. Zero disables it, as does quantization. */
  setInferenceCache(bytes: number): void {
    if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > 64 * 1024 * 1024)
      throw new RangeError('Expected an inference cache size between 0 and 64 MiB')
    const status = lib.symbols.ocr_model_cache_v1(this.handle, bytes)
    if (status !== Status.ok) throw new OcrError(status, lastError())
  }

  /** Forward passes reused since the last reset. */
  get inferenceCacheHits(): bigint {
    return lib.symbols.ocr_model_cache_hits_v1(this.handle)
  }

  /** Apply in-place per-row symmetric INT8 quantization for faster SIMD inference. */
  quantizeInt8(): void {
    const status = lib.symbols.ocr_model_quantize_int8_v1(this.handle)
    if (status !== Status.ok) throw new OcrError(status, lastError())
  }

  /** Inspect model VGSL architecture, parameter count, classes, and quantization state. */
  info(): ModelInfo {
    const outPtr = new BigUint64Array(1)
    const outLen = new BigUint64Array(1)
    const status = lib.symbols.ocr_model_info_v1(this.handle, ptr(outPtr), ptr(outLen))
    if (status !== Status.ok) throw new OcrError(status, lastError())
    return JSON.parse(takeOwnedString(outPtr, outLen)) as ModelInfo
  }

  recognizeFile(imagePath: string, options: ReadOptions = {}): OcrReading {
    return recognizeFileWithModels([this], imagePath, options)
  }

  recognizeBytes(imageBytes: Uint8Array, options: ReadOptions = {}): OcrReading {
    return recognizeBytesWithModels([this], imageBytes, options)
  }

  recognizeBatchFiles(imagePaths: readonly string[], options: ReadOptions = {}): BatchReadingItem[] {
    return recognizeBatchFilesWithModels([this], imagePaths, options)
  }

  recognizeBatchBytes(images: readonly Uint8Array[], options: ReadOptions = {}): BatchPageReadingItem[] {
    return recognizeBatchBytesWithModels([this], images, options)
  }

  close(): void {
    if (this.#handle !== 0n) {
      lib.symbols.ocr_model_free_v1(this.#handle)
      this.#handle = 0n
    }
  }

  [Symbol.dispose](): void {
    this.close()
  }
}

/** Recognize an image file using one or more resident models (e.g. German + Fraktur). */
export function recognizeFileWithModels(models: readonly OcrModel[], imagePath: string, options: ReadOptions = {}): OcrReading {
  if (models.length === 0) throw new OcrError(Status.invalidArgument, 'at least one model required')
  const handles = new BigUint64Array(models.map(m => m.handle))
  const pathBytes = encoder.encode(imagePath)
  const optsBuf = encodeOptions(options)
  const outPtr = new BigUint64Array(1)

  const status = lib.symbols.ocr_recognize_file_v1(
    ptr(handles),
    handles.length,
    ptr(pathBytes),
    pathBytes.length,
    ptr(optsBuf),
    ptr(outPtr),
  )

  const resHandle = outPtr[0]!
  const resPtr = Number(resHandle)
  try {
    if (status === Status.sliverRejected) {
      const parsed = resPtr ? decodeResultPtr(resPtr) : { text: '', rawText: '', confidence: 0, entropy: 1, width: 0, height: 0, rejectedSliver: true, lines: [], words: [] }
      return { ...parsed, rejectedSliver: true }
    }
    if (status !== Status.ok || !resPtr) {
      throw new OcrError(status, lastError())
    }
    return decodeResultPtr(resPtr)
  }
  finally {
    if (resHandle !== 0n) lib.symbols.ocr_result_free_v1(resHandle)
  }
}

/** Recognize encoded image bytes (PNG/JPEG/TIFF/BMP/PNM) using one or more resident models. */
export function recognizeBytesWithModels(models: readonly OcrModel[], imageBytes: Uint8Array, options: ReadOptions = {}): OcrReading {
  if (models.length === 0) throw new OcrError(Status.invalidArgument, 'at least one model required')
  const handles = new BigUint64Array(models.map(m => m.handle))
  const optsBuf = encodeOptions(options)
  const outPtr = new BigUint64Array(1)

  const status = lib.symbols.ocr_recognize_bytes_v1(
    ptr(handles),
    handles.length,
    ptr(imageBytes),
    imageBytes.length,
    ptr(optsBuf),
    ptr(outPtr),
  )

  const resHandle = outPtr[0]!
  const resPtr = Number(resHandle)
  try {
    if (status === Status.sliverRejected) {
      const parsed = resPtr ? decodeResultPtr(resPtr) : { text: '', rawText: '', confidence: 0, entropy: 1, width: 0, height: 0, rejectedSliver: true, lines: [], words: [] }
      return { ...parsed, rejectedSliver: true }
    }
    if (status !== Status.ok || !resPtr) {
      throw new OcrError(status, lastError())
    }
    return decodeResultPtr(resPtr)
  }
  finally {
    if (resHandle !== 0n) lib.symbols.ocr_result_free_v1(resHandle)
  }
}

/**
 * Recognize a batch of image files in parallel across native Zig worker threads
 * in a single FFI call (3-4x faster than sequential per-image loops on multi-core CPUs).
 */
export function recognizeBatchFilesWithModels(
  models: readonly OcrModel[],
  imagePaths: readonly string[],
  options: ReadOptions = {},
): BatchReadingItem[] {
  if (models.length === 0) throw new OcrError(Status.invalidArgument, 'at least one model required')
  if (imagePaths.length === 0) return []
  const handles = new BigUint64Array(models.map(m => m.handle))
  for (const [i, path] of imagePaths.entries()) {
    if (!path || /[\r\n\0]/.test(path))
      throw new OcrError(Status.invalidArgument, 'invalid batch path at index ' + i)
  }
  const joinedBytes = encoder.encode(imagePaths.join('\n'))
  const optsBuf = encodeOptions(options)
  const outPtr = new BigUint64Array(1)
  const outLen = new BigUint64Array(1)

  const status = lib.symbols.ocr_recognize_batch_files_v1(
    ptr(handles),
    handles.length,
    ptr(joinedBytes),
    joinedBytes.length,
    ptr(optsBuf),
    ptr(outPtr),
    ptr(outLen),
  )
  if (status !== Status.ok) throw new OcrError(status, lastError())

  const raw = JSON.parse(takeOwnedString(outPtr, outLen)) as Array<{
    ok?: boolean
    rejected_sliver?: boolean
    confidence?: number
    entropy?: number
    width?: number
    height?: number
    ms?: number
    text?: string
    raw_text?: string
    error?: string
  }>
  return raw.map(item => ({
    ok: Boolean(item.ok),
    rejectedSliver: Boolean(item.rejected_sliver),
    confidence: item.confidence ?? 0,
    entropy: item.entropy ?? 1,
    width: item.width ?? 0,
    height: item.height ?? 0,
    ms: item.ms ?? 0,
    text: item.text ?? '',
    rawText: item.raw_text ?? '',
    error: item.error,
  }))
}

/**
 * Recognize a batch of in-memory encoded images (PNG/JPEG/TIFF/BMP/PNM) in parallel
 * across native Zig worker threads in a single zero-disk FFI call, returning full
 * line & word bounding boxes for every page!
 */
export function recognizeBatchBytesWithModels(
  models: readonly OcrModel[],
  images: readonly Uint8Array[],
  options: ReadOptions = {},
): BatchPageReadingItem[] {
  if (models.length === 0) throw new OcrError(Status.invalidArgument, 'at least one model required')
  if (images.length === 0) return []

  const optsBuf = encodeOptions(options)
  const handles = new BigUint64Array(models.map(m => m.handle))
  let totalBytes = 0
  for (const img of images) totalBytes += img.byteLength

  // The synchronous native call joins all workers before returning. Borrow a
  // single fixed, private view (including its byte offset) for that lifetime.
  // Snapshot shared or resizable inputs and keep a valid pointer for empty data.
  const first = images[0]!
  const borrow = images.length === 1 && totalBytes > 0
    && first.buffer instanceof ArrayBuffer && !first.buffer.resizable
  const blobs = borrow ? first : new Uint8Array(Math.max(1, totalBytes))
  const offsets = new BigUint64Array(images.length)
  const lengths = new BigUint64Array(images.length)
  let cursor = 0
  for (let i = 0; i < images.length; i++) {
    const img = images[i]!
    offsets[i] = BigInt(cursor)
    lengths[i] = BigInt(img.byteLength)
    if (!borrow) blobs.set(img, cursor)
    cursor += img.byteLength
  }

  const outPtr = new BigUint64Array(1)
  const outLen = new BigUint64Array(1)

  const status = lib.symbols.ocr_recognize_batch_bytes_v1(
    ptr(handles),
    handles.length,
    ptr(blobs),
    totalBytes,
    ptr(offsets),
    ptr(lengths),
    images.length,
    ptr(optsBuf),
    ptr(outPtr),
    ptr(outLen),
  )
  if (status !== Status.ok) throw new OcrError(status, lastError())

  const raw = JSON.parse(takeOwnedString(outPtr, outLen)) as Array<{
    ok?: boolean
    rejected_sliver?: boolean
    confidence?: number
    entropy?: number
    width?: number
    height?: number
    ms?: number
    text?: string
    raw_text?: string
    lines?: OcrLineReading[]
    error?: string
  }>
  return raw.map((item) => {
    const lines = Array.isArray(item.lines) ? item.lines : []
    return {
      ok: Boolean(item.ok),
      rejectedSliver: Boolean(item.rejected_sliver),
      confidence: item.confidence ?? 0,
      entropy: item.entropy ?? 1,
      width: item.width ?? 0,
      height: item.height ?? 0,
      ms: item.ms ?? 0,
      text: item.text ?? '',
      rawText: item.raw_text ?? '',
      lines,
      words: lines.flatMap(l => l.words ?? []),
      error: item.error,
    }
  })
}

/** Segment a page image file into ordered line bounding boxes without running recognition. */
export function segmentFile(imagePath: string, options: { mode?: PageSegModeName, autoDeskew?: boolean } = {}): SegmentationResult {
  const pathBytes = encoder.encode(imagePath)
  const outPtr = new BigUint64Array(1)
  const outLen = new BigUint64Array(1)
  const status = lib.symbols.ocr_segment_file_v1(
    ptr(pathBytes),
    pathBytes.length,
    PageSegMode[options.mode ?? 'auto'],
    options.autoDeskew ? 1 : 0,
    ptr(outPtr),
    ptr(outLen),
  )
  if (status !== Status.ok) throw new OcrError(status, lastError())
  return JSON.parse(takeOwnedString(outPtr, outLen)) as SegmentationResult
}

/** Segment encoded image bytes into ordered line bounding boxes without running recognition. */
export function segmentBytes(imageBytes: Uint8Array, options: { mode?: PageSegModeName, autoDeskew?: boolean } = {}): SegmentationResult {
  const outPtr = new BigUint64Array(1)
  const outLen = new BigUint64Array(1)
  const status = lib.symbols.ocr_segment_bytes_v1(
    ptr(imageBytes),
    imageBytes.length,
    PageSegMode[options.mode ?? 'auto'],
    options.autoDeskew ? 1 : 0,
    ptr(outPtr),
    ptr(outLen),
  )
  if (status !== Status.ok) throw new OcrError(status, lastError())
  return JSON.parse(takeOwnedString(outPtr, outLen)) as SegmentationResult
}

/** Preprocess an archival card-strip image in native Zig (20-100x faster than Python/Pillow/NumPy). */
export function preprocessStrip(srcPath: string, dstPath: string, options: { targetHeight?: number } = {}): PreprocessResult {
  const srcBytes = encoder.encode(srcPath)
  const dstBytes = encoder.encode(dstPath)
  const infoBuf = new ArrayBuffer(28)
  const view = new DataView(infoBuf)

  const status = lib.symbols.ocr_preprocess_file_v1(
    ptr(srcBytes),
    srcBytes.length,
    ptr(dstBytes),
    dstBytes.length,
    options.targetHeight ?? 120,
    ptr(infoBuf),
  )

  const origW = view.getUint32(0, true)
  const origH = view.getUint32(4, true)
  const outW = view.getUint32(8, true)
  const outH = view.getUint32(12, true)
  const bandY0 = view.getUint32(16, true)
  const bandY1 = view.getUint32(20, true)
  const quality = view.getUint8(24)

  if (status === Status.sliverRejected) {
    return { ok: false, reason: 'sliver', src: srcPath, orig: [origW, origH] }
  }
  if (status !== Status.ok) {
    return { ok: false, reason: lastError() || `status_${status}`, src: srcPath }
  }
  return {
    ok: true,
    src: srcPath,
    dst: dstPath,
    orig: [origW, origH],
    out: [outW, outH],
    bandY: [bandY0, bandY1],
    quality,
  }
}

/** Preprocess an archival card-strip image completely in memory (zero temp files). */
export function preprocessStripBytes(
  imageBytes: Uint8Array,
  options: { targetHeight?: number } = {},
): PreprocessBytesResult {
  const infoBuf = new ArrayBuffer(28)
  const view = new DataView(infoBuf)
  const outPtr = new BigUint64Array(1)
  const outLen = new BigUint64Array(1)

  const status = lib.symbols.ocr_preprocess_bytes_v1(
    ptr(imageBytes),
    imageBytes.length,
    options.targetHeight ?? 120,
    ptr(infoBuf),
    ptr(outPtr),
    ptr(outLen),
  )

  const origW = view.getUint32(0, true)
  const origH = view.getUint32(4, true)
  const outW = view.getUint32(8, true)
  const outH = view.getUint32(12, true)
  const bandY0 = view.getUint32(16, true)
  const bandY1 = view.getUint32(20, true)
  const quality = view.getUint8(24)
  const png = takeOwnedBytes(outPtr, outLen) ?? undefined

  if (status === Status.sliverRejected) {
    return { ok: false, reason: 'sliver', orig: [origW, origH] }
  }
  if (status !== Status.ok || !png) {
    return { ok: false, reason: lastError() || `status_${status}` }
  }
  return {
    ok: true,
    png,
    orig: [origW, origH],
    out: [outW, outH],
    bandY: [bandY0, bandY1],
    quality,
  }
}

/** Trim dark unexposed microfilm border band on a PNG strip in-place. */
export function trimFilmEdge(pngPath: string): { trimmed: boolean, width: number } {
  const pathBytes = encoder.encode(pngPath)
  const outTrimmed = new Uint8Array(1)
  const outWidth = new Uint32Array(1)
  const status = lib.symbols.ocr_trim_film_edge_file_v1(ptr(pathBytes), pathBytes.length, ptr(outTrimmed), ptr(outWidth))
  if (status !== Status.ok) throw new OcrError(status, lastError())
  return { trimmed: outTrimmed[0] === 1, width: outWidth[0]! }
}

/** Trim dark unexposed microfilm border band in memory; returns `png` only when trimmed. */
export function trimFilmEdgeBytes(imageBytes: Uint8Array): { trimmed: boolean, width: number, png?: Uint8Array } {
  const outTrimmed = new Uint8Array(1)
  const outWidth = new Uint32Array(1)
  const outPtr = new BigUint64Array(1)
  const outLen = new BigUint64Array(1)
  const status = lib.symbols.ocr_trim_film_edge_bytes_v1(
    ptr(imageBytes),
    imageBytes.length,
    ptr(outTrimmed),
    ptr(outWidth),
    ptr(outPtr),
    ptr(outLen),
  )
  if (status !== Status.ok) throw new OcrError(status, lastError())
  const png = takeOwnedBytes(outPtr, outLen) ?? undefined
  return { trimmed: outTrimmed[0] === 1, width: outWidth[0]!, png }
}

/** Strip archival form furniture (`me:`, `Vorname:`, `Wohnu`) while preserving German umlauts & `ß`. */
export function cleanFormName(raw: string): string {
  const bytes = encoder.encode(raw)
  const outPtr = new BigUint64Array(1)
  const outLen = new BigUint64Array(1)
  const status = lib.symbols.ocr_clean_form_name_v1(bytes.length > 0 ? ptr(bytes) : null, bytes.length, ptr(outPtr), ptr(outLen))
  if (status !== Status.ok) throw new OcrError(status, lastError())
  return takeOwnedString(outPtr, outLen)
}

export interface ImageRegion {
  x: number
  y: number
  width: number
  height: number
}

function validateInkRegion(region: ImageRegion, white: number, bytes?: Uint8Array) {
  const { x, y, width, height } = region
  if (bytes?.byteLength === 0 || ![x, y, width, height, white].every(Number.isInteger)
    || x < 0 || y < 0 || x > 0xFFFFFFFF || y > 0xFFFFFFFF || white < 0 || white > 255
    || width < 1 || height < 1 || width > 32768 || height > 32768 || width * height > 64_000_000)
    throw new RangeError('Expected image bytes, a nonempty pixel region and an 8-bit white level')
}

/** An immutable decoded page for repeated ink measurements. Use one per
 * frame and dispose after the final region. The input bytes are not retained. */
export class InkImage {
  #handle: bigint

  private constructor(handle: bigint) {
    this.#handle = handle
  }

  static decode(bytes: Uint8Array): InkImage {
    if (!bytes.byteLength) throw new RangeError('Expected encoded image bytes')
    const handle = new BigUint64Array(1)
    const status = lib.symbols.ocr_ink_decode_v1(ptr(bytes), bytes.byteLength, ptr(handle))
    if (status !== Status.ok || !handle[0]) throw new OcrError(status, lastError())
    return new InkImage(handle[0])
  }

  columns(region: ImageRegion, white = 255): Uint32Array {
    if (!this.#handle) throw new OcrError(Status.invalidArgument, 'image is closed')
    validateInkRegion(region, white)
    const { x, y, width, height } = region
    const columns = new Uint32Array(width)
    const status = lib.symbols.ocr_ink_columns_v1(this.#handle, x, y, height, white, ptr(columns), width)
    if (status !== Status.ok) throw new OcrError(status, lastError())
    return columns
  }

  rows(region: ImageRegion, white = 255, bands = 1): Uint32Array {
    if (!this.#handle) throw new OcrError(Status.invalidArgument, 'image is closed')
    validateInkRegion(region, white)
    const { x, y, width, height } = region
    const sums = rowBuffer(width, height, bands)
    const status = lib.symbols.ocr_ink_rows_v1(this.#handle, x, y, width, white, bands, ptr(sums), sums.length)
    if (status !== Status.ok) throw new OcrError(status, lastError())
    return sums
  }

  close(): void {
    if (this.#handle) {
      lib.symbols.ocr_ink_free_v1(this.#handle)
      this.#handle = 0n
    }
  }

  [Symbol.dispose](): void {
    this.close()
  }
}

function rowBuffer(width: number, height: number, bands: number) {
  if (!Number.isInteger(bands) || bands < 1 || bands > width)
    throw new RangeError('Expected between one band and one per pixel column')
  return new Uint32Array(height * bands)
}

/** Column sums of max(white - gray, 0) within a rectangle of an encoded image. */
export function projectInkBytes(bytes: Uint8Array, region: ImageRegion, white = 255): Uint32Array {
  validateInkRegion(region, white, bytes)
  const { x, y, width, height } = region
  const columns = new Uint32Array(width)
  const status = lib.symbols.ocr_project_ink_bytes_v1(ptr(bytes), bytes.byteLength, x, y, height, white, ptr(columns), width)
  if (status !== Status.ok) throw new OcrError(status, lastError())
  return columns
}

/** Row sums in adjacent vertical bands. Output index is row * bands + band. */
export function projectInkRowsBytes(bytes: Uint8Array, region: ImageRegion, white = 255, bands = 1): Uint32Array {
  validateInkRegion(region, white, bytes)
  const { x, y, width, height } = region
  const sums = rowBuffer(width, height, bands)
  const status = lib.symbols.ocr_project_ink_rows_bytes_v1(ptr(bytes), bytes.byteLength, x, y, width, white, bands, ptr(sums), sums.length)
  if (status !== Status.ok) throw new OcrError(status, lastError())
  return sums
}

export interface StampRegion extends ImageRegion {
  /** Approximate distance between consecutive glyph centres, in pixels. */
  pitch: number
  minCells?: number
  maxCells?: number
}

export interface StampRun {
  /** Left edge of the first cell and vertical centre in the input image. */
  x: number
  y: number
  pitch: number
  /** Relative line strength, not a probability. */
  score: number
  /** Row-major 10x14 ink samples. Zero is white. */
  cells: number[][]
  before: number[]
  after: number[]
}

/** Locate up to 16 fixed-pitch stamp lines in an encoded image, strongest first. */
export function segmentStampBytes(bytes: Uint8Array, region: StampRegion): StampRun[] {
  const opts = [region.x, region.y, region.width, region.height, region.pitch, region.minCells ?? 5, region.maxCells ?? 8]
  if (!bytes.byteLength || opts.some(n => !Number.isInteger(n) || n < 0 || n > 0xFFFFFFFF))
    throw new RangeError('Expected image bytes and unsigned integer stamp options')
  const params = new Uint32Array(opts)
  const out = new BigUint64Array(1)
  const len = new BigUint64Array(1)
  const status = lib.symbols.ocr_segment_stamps_bytes_v1(ptr(bytes), bytes.byteLength, ptr(params), ptr(out), ptr(len))
  if (status !== Status.ok) throw new OcrError(status, lastError())
  return JSON.parse(takeOwnedString(out, len)) as StampRun[]
}
