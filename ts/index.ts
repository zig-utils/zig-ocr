/**
 * Bun FFI binding for `zig-ocr` (`libzig-ocr`).
 *
 * Looks up the local Zig build (`zig-out/lib`) first, then `prebuilt/<platform>/`,
 * keeping models resident in native memory with zero subprocess or Python overhead.
 */
import { existsSync } from 'node:fs'
import { arch, platform } from 'node:os'
import { join } from 'node:path'
import { CString, dlopen, FFIType, ptr, read, suffix } from 'bun:ffi'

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

export function candidatePaths(root = join(import.meta.dir, '..')): string[] {
  const slug = platformSlug()
  const paths = [join(root, 'zig-out', 'lib', LIB_FILE), join(root, 'zig-out', 'bin', LIB_FILE)]
  if (slug) paths.push(join(root, 'prebuilt', slug, LIB_FILE))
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
  ocr_model_free_v1: { args: [FFIType.ptr], returns: FFIType.void },
  ocr_recognize_file_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  ocr_recognize_bytes_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  ocr_result_free_v1: { args: [FFIType.ptr], returns: FFIType.void },
  ocr_preprocess_file_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.ptr], returns: FFIType.i32 },
  ocr_trim_film_edge_file_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  ocr_clean_form_name_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  ocr_string_free_v1: { args: [FFIType.ptr, FFIType.u64], returns: FFIType.void },
} as const

function load() {
  const paths = candidatePaths()
  const found = paths.find(p => existsSync(p))
  if (!found) {
    throw new Error(`zig-ocr: no native library for ${platform()}-${arch()}. Looked in:\n${paths.map(p => `  ${p}`).join('\n')}\nRun \`zig build lib\` or install a release with prebuilt/${platformSlug() ?? '<unsupported>'}.`)
  }
  return dlopen(found, symbols)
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

/** Library version encoded as major * 10000 + minor * 100 + patch. */
export function version(): number {
  return lib.symbols.ocr_version_v1()
}

export interface ReadOptions {
  mode?: PageSegModeName
  preprocess?: PreprocessModeName
  cleanFormName?: boolean
  unicodeNorm?: 'nfc' | 'nfd' | 'none'
  targetHeight?: number
  beamWidth?: number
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
  // Matches C struct `zig_ocr_read_options` (16 bytes):
  // u32 size, u8 page_seg_mode, u8 preprocess_mode, u8 clean_form_name, u8 unicode_norm, u32 target_height, u32 beam_width
  const buf = new ArrayBuffer(16)
  const view = new DataView(buf)
  view.setUint32(0, 16, true)
  view.setUint8(4, PageSegMode[opts.mode ?? 'line'])
  view.setUint8(5, PreprocessMode[opts.preprocess ?? 'none'])
  view.setUint8(6, opts.cleanFormName ? 1 : 0)
  view.setUint8(7, opts.unicodeNorm === 'nfd' ? 1 : opts.unicodeNorm === 'none' ? 2 : 0)
  view.setUint32(8, opts.targetHeight ?? 120, true)
  view.setUint32(12, opts.beamWidth ?? 1, true)
  return buf
}

function decodeResultPtr(resPtr: number): OcrReading {
  // Struct `zig_ocr_result` on 64-bit little-endian:
  // 0:  text* (8), 8: text_len (8)
  // 16: raw_text* (8), 24: raw_text_len (8)
  // 32: json* (8), 40: json_len (8)
  // Using the pre-serialized UTF-8 JSON payload avoids manual nested pointer chasing and guarantees ABI safety!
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
    return lib.symbols.ocr_model_classes_v1(Number(this.handle))
  }

  recognizeFile(imagePath: string, options: ReadOptions = {}): OcrReading {
    return recognizeFileWithModels([this], imagePath, options)
  }

  recognizeBytes(imageBytes: Uint8Array, options: ReadOptions = {}): OcrReading {
    return recognizeBytesWithModels([this], imageBytes, options)
  }

  close(): void {
    if (this.#handle !== 0n) {
      lib.symbols.ocr_model_free_v1(Number(this.#handle))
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

  const resPtr = Number(outPtr[0]!)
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
    if (resPtr) lib.symbols.ocr_result_free_v1(resPtr)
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

  const resPtr = Number(outPtr[0]!)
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
    if (resPtr) lib.symbols.ocr_result_free_v1(resPtr)
  }
}

/** Preprocess an archival card-strip image in native Zig (20-50x faster than Python/Pillow/NumPy). */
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

/** Trim dark unexposed microfilm border band on a PNG strip in-place. */
export function trimFilmEdge(pngPath: string): { trimmed: boolean, width: number } {
  const pathBytes = encoder.encode(pngPath)
  const outTrimmed = new Uint8Array(1)
  const outWidth = new Uint32Array(1)
  const status = lib.symbols.ocr_trim_film_edge_file_v1(ptr(pathBytes), pathBytes.length, ptr(outTrimmed), ptr(outWidth))
  if (status !== Status.ok) throw new OcrError(status, lastError())
  return { trimmed: outTrimmed[0] === 1, width: outWidth[0]! }
}

/** Strip archival form furniture (`me:`, `Vorname:`, `Wohnu`) while preserving German umlauts & `ß`. */
export function cleanFormName(raw: string): string {
  const bytes = encoder.encode(raw)
  const outPtr = new BigUint64Array(1)
  const outLen = new BigUint64Array(1)
  const status = lib.symbols.ocr_clean_form_name_v1(bytes.length > 0 ? ptr(bytes) : null, bytes.length, ptr(outPtr), ptr(outLen))
  if (status !== Status.ok) throw new OcrError(status, lastError())
  const p = Number(outPtr[0]!)
  const len = Number(outLen[0]!)
  try {
    return p ? new CString(p as any, 0, len).toString() : ''
  }
  finally {
    if (p) lib.symbols.ocr_string_free_v1(p, len)
  }
}
