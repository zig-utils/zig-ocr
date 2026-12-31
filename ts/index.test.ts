import { readFileSync } from 'node:fs'
import { deflateSync } from 'node:zlib'
import { describe, expect, it } from 'bun:test'
import {
  cleanFormName,
  supportsX86V3,
  supportsArmDotProduct,
  loadFirstAvailable,
  InkImage,
  OcrError,
  OcrLexicon,
  OcrModel,
  preprocessStripBytes,
  projectInkBytes,
  projectInkRowsBytes,
  segmentBytes,
  segmentStampBytes,
  Status,
  trimFilmEdgeBytes,
  version,
} from './index'

const pkgVersion = (JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')) as { version: string }).version
const [major = 0, minor = 0, patch = 0] = pkgVersion.split('.').map(Number)

function makeSyntheticGrayPng(width: number, height: number, draw: (x: number, y: number) => number): Uint8Array {
  const raw = new Uint8Array(height * (1 + width))
  for (let y = 0; y < height; y++) {
    raw[y * (1 + width)] = 0
    for (let x = 0; x < width; x++) raw[y * (1 + width) + 1 + x] = draw(x, y) & 0xFF
  }
  const idat = new Uint8Array(deflateSync(raw))
  const crc32 = (buf: Uint8Array): number => {
    let c = 0xFFFFFFFF
    for (const b of buf) {
      c ^= b
      for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (0xEDB88320 & -(c & 1))
    }
    return (c ^ 0xFFFFFFFF) >>> 0
  }
  const chunk = (type: string, data: Uint8Array): Uint8Array => {
    const out = new Uint8Array(12 + data.length)
    const dv = new DataView(out.buffer)
    dv.setUint32(0, data.length, false)
    for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i)
    out.set(data, 8)
    dv.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length)), false)
    return out
  }
  const ihdr = new Uint8Array(13)
  const idv = new DataView(ihdr.buffer)
  idv.setUint32(0, width, false)
  idv.setUint32(4, height, false)
  ihdr[8] = 8
  ihdr[9] = 0
  const sig = new Uint8Array([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
  const c1 = chunk('IHDR', ihdr)
  const c2 = chunk('IDAT', idat)
  const c3 = chunk('IEND', new Uint8Array(0))
  const png = new Uint8Array(sig.length + c1.length + c2.length + c3.length)
  let off = 0
  for (const part of [sig, c1, c2, c3]) {
    png.set(part, off)
    off += part.length
  }
  return png
}

describe('zig-ocr Bun FFI binding', () => {
  it('reports the exact package version', () => {
    expect(version()).toBe(major * 10_000 + minor * 100 + patch)
  })

  it('cleans archival German form furniture while preserving umlauts and particles', () => {
    expect(cleanFormName('me: Abbing Vorname: Elisabeth')).toBe('Abbing Elisabeth')
    expect(cleanFormName('Ae: Arend Hermann')).toBe('Arend Hermann')
    expect(cleanFormName('Alscher Ernst Wohnu')).toBe('Alscher Ernst')
    expect(cleanFormName('Abhöh Paul Wo')).toBe('Abhöh Paul')
    expect(cleanFormName('Akerman Barbara von')).toBe('Akerman Barbara von')
    expect(cleanFormName('Name:')).toBe('')
    expect(cleanFormName('')).toBe('')
  })

  it('loads and closes resident frequency-weighted lexicons cleanly', () => {
    const lex = OcrLexicon.fromText(['Zimmer\t200', 'Heinrich\t150', 'Müller'])
    expect(lex.handle).not.toBe(0n)
    lex.close()
    expect(() => lex.handle).toThrow(OcrError)
  })

  it('segments and preprocesses PNG images completely in memory (zero disk)', () => {
    const png = makeSyntheticGrayPng(160, 48, (x, y) =>
      (y >= 16 && y <= 32 && x >= 20 && x <= 140 && (x % 8) < 4) ? 20 : 240,
    )
    const seg = segmentBytes(png, { mode: 'auto' })
    expect(seg.width).toBe(160)
    expect(seg.height).toBe(48)
    expect(seg.lines.length).toBeGreaterThanOrEqual(1)

    const prep = preprocessStripBytes(png, { targetHeight: 120 })
    expect(prep.ok).toBe(true)
    expect(prep.png).toBeInstanceOf(Uint8Array)
    expect(prep.png!.length).toBeGreaterThan(32)
    expect(prep.out?.[1]).toBeGreaterThanOrEqual(48)
    expect(prep.out?.[1]).toBeLessThanOrEqual(160)

    const trim = trimFilmEdgeBytes(png)
    expect(trim.trimmed).toBe(false)
    expect(trim.width).toBe(160)
    expect(trim.png).toBeUndefined()
  })

  it('rejects invalid model bytes cleanly without crashing', () => {
    expect(() => OcrModel.loadBytes(new Uint8Array([1, 2, 3, 4]), 'bad.safetensors')).toThrow(OcrError)
    try {
      OcrModel.load('/nonexistent/model.safetensors')
    }
    catch (err) {
      expect(err).toBeInstanceOf(OcrError)
      expect((err as OcrError).status).toBe(Status.ioError)
    }
  })
})

describe('deterministic recognition', () => {
  const file = 'src/model/fixtures/letter.safetensors'
  const image = 'src/image/fixtures/bars.pgm'

  it('keeps caller-owned readings alive across file, byte and parallel recognition', () => {
    const modelBytes = readFileSync(file)
    const pixels = readFileSync(image)
    const model = OcrModel.loadBytes(modelBytes, file)
    modelBytes.fill(0)
    const first = model.recognizeFile(image)
    try {
      expect(model.recognizeBytes(pixels).text).toBe('a')
      expect(model.recognizeBatchFiles([image, 'missing.pgm', image], { threads: 2 }).map(x => x.ok)).toEqual([true, false, true])
      expect(model.recognizeBatchBytes([pixels, pixels], { threads: 2 }).map(x => x.text)).toEqual(['a', 'a'])
      for (const path of ['', 'a\nb', 'a\rb', 'a\0b'])
        expect(() => model.recognizeBatchFiles([image, path, image])).toThrow(OcrError)
    }
    finally { model.close() }
    expect(first.text).toBe('a')
    expect(first.words[0]?.text).toBe('a')
  })

  it('reads the exact input view in a single-image batch, including empty and shared buffers', () => {
    using model = OcrModel.load(file)
    const original = readFileSync(image)
    const expected = model.recognizeBatchBytes([original, original], { threads: 1 })[0]!
    expect(expected.ok).toBe(true)
    for (const buffer of [new ArrayBuffer(original.length + 16), new SharedArrayBuffer(original.length + 16)]) {
      const padded = new Uint8Array(buffer).fill(0xa5)
      const view = padded.subarray(9, 9 + original.length)
      view.set(original)
      const snapshot = padded.slice()
      const [item] = model.recognizeBatchBytes([view], { threads: 1 })
      expect({ ...item, ms: 0 }).toEqual({ ...expected, ms: 0 })
      expect(padded).toEqual(snapshot)
    }
    expect(model.recognizeBatchBytes([new Uint8Array()])[0]?.ok).toBe(false)
  })

  it('reuses tensors across beam settings and clears the cache before quantization', () => {
    using model = OcrModel.load(file)
    const bytes = readFileSync(image)
    const read = (beamWidth: number) => model.recognizeBytes(bytes, { mode: 'line', threads: 1, beamWidth })
    const expected = read(5)
    expect(model.inferenceCacheHits).toBe(0n)
    for (const size of [-1, 0.5, NaN, 64 * 1024 * 1024 + 1])
      expect(() => model.setInferenceCache(size)).toThrow(RangeError)
    model.setInferenceCache(1024 * 1024)
    read(1)
    const initial = model.inferenceCacheHits
    expect(read(5)).toEqual(expected)
    expect(model.inferenceCacheHits > initial).toBe(true)
    const items = model.recognizeBatchBytes([bytes, bytes, bytes], { threads: 2 })
    expect(items.map(item => item.text)).toEqual(['a', 'a', 'a'])
    model.quantizeInt8()
    expect(model.inferenceCacheHits).toBe(0n)
    const quantized = read(5)
    expect(read(5)).toEqual(quantized)
    expect(model.inferenceCacheHits).toBe(0n)
    model.setInferenceCache(1)
    expect(read(5)).toEqual(quantized)
    expect(model.inferenceCacheHits).toBe(0n)
    model.setInferenceCache(0)
  })

  it('reports rejected strips consistently', () => {
    const model = OcrModel.load(file)
    const pixels = new TextEncoder().encode('P5\n1 1\n255\nx')
    const options = { preprocess: 'cardStrip' as const }
    try {
      expect(model.recognizeBytes(pixels, options).rejectedSliver).toBe(true)
      expect(model.recognizeBatchBytes([pixels], options)[0]).toMatchObject({ ok: false, rejectedSliver: true })
    }
    finally { model.close() }
  })
})

it('requires kernel support for Linux arm64 dot products and handles missing libraries', () => {
  const caps = (1 << 20) | 3
  const aux = (...words: number[]) => {
    const bytes = new Uint8Array(1 + 8 * words.length)
    const view = new DataView(bytes.buffer)
    words.forEach((word, i) => view.setBigUint64(1 + 8 * i, BigInt(word), true))
    return bytes.subarray(1)
  }
  expect(supportsArmDotProduct(aux(33, 0, 16, caps, 0, 0))).toBe(true)
  expect(supportsArmDotProduct(aux(16, 3, 0, 0))).toBe(false)
  expect(supportsArmDotProduct(aux(16, 1 << 20, 0, 0))).toBe(false)
  expect(supportsArmDotProduct(aux(26, caps, 0, 0))).toBe(false)
  expect(supportsArmDotProduct(aux(16, caps, 16, 3, 0, 0))).toBe(false)
  expect(supportsArmDotProduct(aux(16, caps, 0))).toBe(false)
  expect(supportsArmDotProduct(aux(16, caps))).toBe(false)
  expect(supportsArmDotProduct(aux(0, 0, 16, caps))).toBe(false)
  expect(loadFirstAvailable(['dotprod', 'base'], path => {
    if (path === 'dotprod') throw new Error('missing optional library')
    return path
  })).toBe('base')
})

it('requires the complete Linux v3 flag set and retries baseline on load failure', () => {
  const cpu = 'flags : lm cmov cx8 cx16 fxsr mmx sse sse2 pni ssse3 sse4_1 sse4_2 popcnt lahf_lm avx avx2 bmi1 bmi2 f16c fma movbe xsave abm'
  expect(supportsX86V3(cpu)).toBe(true)
  expect(supportsX86V3('flags : avx2 fma')).toBe(false)
  expect(supportsX86V3(cpu + '\n' + cpu.replace('bmi2', ''))).toBe(false)
  expect(loadFirstAvailable(['v3', 'base'], path => {
    if (path === 'v3') throw new Error('dlopen failed')
    return path
  })).toBe('base')
})

it('locates fixed-pitch cells, preserves context and validates bounds', () => {
  const png = makeSyntheticGrayPng(200, 96, (x, y) =>
    y >= 38 && y < 58 && x >= 32 && x < 144 && x % 16 >= 3 && x % 16 < 13 ? 15 : 255)
  const opts = { x: 0, y: 0, width: 200, height: 96, pitch: 16 }
  const runs = segmentStampBytes(png, opts)
  expect(runs).toHaveLength(1)
  expect(runs[0]!.cells).toHaveLength(7)
  expect(runs[0]!.cells[0]).toHaveLength(140)
  expect(runs[0]!.cells[0]![75]).toBeGreaterThan(120)
  expect(runs[0]!.before[75]).toBe(0)
  expect(runs[0]!.after[75]).toBe(0)
  expect(segmentStampBytes(png, { ...opts, height: 32 })).toEqual([])
  expect(() => segmentStampBytes(png, { ...opts, x: -1 })).toThrow(RangeError)
  expect(() => segmentStampBytes(png, { ...opts, width: 201 })).toThrow(OcrError)
  expect(() => segmentStampBytes(png, { ...opts, minCells: 10 })).toThrow(OcrError)
})

it('keeps the full stamp span when either end meets the field boundary', () => {
  for (const count of [5, 6, 7, 8]) {
    const png = makeSyntheticGrayPng(192, 48, (x, y) =>
      y >= 14 && y < 34 && x >= 32 && x < 32 + 16 * count && x % 16 >= 2 && x % 16 < 15 ? 20 : 255)
    for (const [left, right] of [[0, 0], [16, 0], [0, 16]] as const) {
      const opts = { x: 32 - left, y: 0, width: left + 16 * count + right, height: 48, pitch: 16 }
      const [run] = segmentStampBytes(png, opts)
      expect(run!.cells.length).toBe(count)
      expect(run!.x).toBe(32)
      expect(run!.pitch).toBe(16)
      expect(run!.cells[0]![75]).toBeGreaterThan(120)
      expect(run!.cells[count - 1]![75]).toBeGreaterThan(120)
    }
  }
})

it('measures vertical ink only in the requested rectangle', () => {
  const png = makeSyntheticGrayPng(7, 6, (x, y) =>
    y < 2 || y > 4 ? 0 : x === 3 ? 100 : x === 4 ? 210 : 255)
  const region = { x: 2, y: 2, width: 4, height: 3 }
  expect([...projectInkBytes(png, region)]).toEqual([0, 465, 135, 0])
  expect([...projectInkBytes(png, region, 200)]).toEqual([0, 300, 0, 0])
  expect(() => projectInkBytes(png, region, 256)).toThrow(RangeError)
  expect(() => projectInkBytes(png, { ...region, width: 0 })).toThrow(RangeError)
  expect(() => projectInkBytes(png, { ...region, x: 0xffffffff })).toThrow(OcrError)
  expect(() => projectInkBytes(png, { ...region, height: 5 })).toThrow(OcrError)
  expect(() => projectInkBytes(new Uint8Array([1]), region)).toThrow(OcrError)
})

it('projects row sums across unequal bands while excluding ink outside the region', () => {
  const png = makeSyntheticGrayPng(8, 6, (x, y) => y === 3 ? x * 30 : y === 4 ? 255 : 0)
  const region = { x: 2, y: 3, width: 5, height: 2 }
  expect([...projectInkRowsBytes(png, region)]).toEqual([675, 0])
  expect([...projectInkRowsBytes(png, region, 150, 2)]).toEqual([150, 30, 0, 0])
  expect([...projectInkRowsBytes(png, region, 150, 5)]).toEqual([90, 60, 30, 0, 0, 0, 0, 0, 0, 0])
  for (const bands of [0, -1, 1.5, 6, NaN])
    expect(() => projectInkRowsBytes(png, region, 150, bands)).toThrow(RangeError)
  expect(() => projectInkRowsBytes(png, { ...region, width: 8192, height: 8192 })).toThrow(RangeError)
  expect(() => projectInkRowsBytes(png, { ...region, y: 5 })).toThrow(OcrError)
  expect(() => projectInkRowsBytes(new Uint8Array([1]), region)).toThrow(OcrError)
})

it('reuses an owned image for independent ink regions without borrowing encoded input', () => {
  const bytes = makeSyntheticGrayPng(13, 8, (x, y) => (x * 19 + y * 41) % 256)
  const source = new Uint8Array(bytes)
  const image = InkImage.decode(bytes)
  bytes.fill(0)
  try {
    for (const cutoff of [0, 155, 200, 255]) {
      const region = { x: 2, y: 3, width: 11, height: 5 }
      expect(image.columns(region, cutoff)).toEqual(projectInkBytes(source, region, cutoff))
      for (const bands of [1, 4, 11])
        expect(image.rows(region, cutoff, bands)).toEqual(projectInkRowsBytes(source, region, cutoff, bands))
    }
    expect(() => image.columns({ x: 12, y: 0, width: 2, height: 1 })).toThrow(OcrError)
    expect(() => image.rows({ x: 0, y: 7, width: 1, height: 2 })).toThrow(OcrError)
    expect(() => image.rows({ x: 0, y: 0, width: 1, height: 1 }, 255, 2)).toThrow(RangeError)
  }
  finally {
    image.close()
  }
  image.close()
  expect(() => image.columns({ x: 0, y: 0, width: 1, height: 1 })).toThrow(OcrError)
  expect(() => InkImage.decode(new Uint8Array())).toThrow(RangeError)
  expect(() => InkImage.decode(bytes)).toThrow(OcrError)
})
