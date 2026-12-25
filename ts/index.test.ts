import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'bun:test'
import { cleanFormName, OcrError, OcrLexicon, OcrModel, Status, version } from './index'

const pkgVersion = (JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')) as { version: string }).version
const [major = 0, minor = 0, patch = 0] = pkgVersion.split('.').map(Number)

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
