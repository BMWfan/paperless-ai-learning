import { afterEach, describe, expect, it, vi } from 'vitest';
import { analysisJson, createHarness, type Harness, type HarnessOptions } from '../helpers/appHarness.js';
import type { ChatRequestInfo } from '../helpers/mockLlm.js';
import { PaperlessError } from '../../src/server/paperless/client.js';
import { HttpError } from '../../src/server/util/http.js';

let h: Harness | null = null;
afterEach(async () => {
  await h?.close();
  h = null;
});

async function harness(opts: HarnessOptions = {}): Promise<Harness> {
  h = await createHarness(opts);
  h.llm.reply((req: ChatRequestInfo) =>
    req.user.includes('Stadtwerke')
      ? analysisJson({ title: 'Stromrechnung November 2026', correspondent: 'Stadtwerke Musterstadt', tags: ['Rechnung'], document_type: 'Rechnung' })
      : analysisJson({ title: 'Something else', tags: ['Misc'] }),
  );
  return h;
}

/** The prompts the AI received. */
const prompts = (hh: Harness) => hh.llm.chatRequests().map((r) => JSON.stringify(r.body));

async function scan(hh: Harness): Promise<number> {
  const res = await hh.inject({ method: 'POST', url: '/api/processing/scan', headers: hh.apiKeyHeaders() });
  expect(res.statusCode).toBe(200);
  await hh.engine.drain(10_000);
  return res.json().queued as number;
}

const GOOD = 'Sehr geehrte Damen und Herren, anbei erhalten Sie die Abrechnung für den Monat Oktober. Mit freundlichen Grüßen';
const GARBAGE = "Rchng Nr . l2O4 ; ' ~ | ] Mlrmstr Kpp l . ii| ,, Btrg : 4l2 ,8O EUR ~ _ ' | ; ° ¬ l1 I | ' . -- ' ; :";
const OCR_TEXT = 'Rechnung Nr. 4711 der Stadtwerke Musterstadt über 106,72 EUR vom 03.11.2026';

describe('OCR worker memory configuration', () => {
  it('disables the CPU arena for the accurate preset only', async () => {
    const hh = await harness({ config: { ocr: { enabled: true, quality: 'balanced' } } });
    const { OcrService } = await import('../../src/server/ocr/service.js');
    const choices: (boolean | undefined)[] = [];
    const service = new OcrService(hh.ctx, (options) => {
      choices.push(options.memoryArena);
      return hh.ocrEngine;
    });
    try {
      const engine = () => (service as unknown as { getEngine(): unknown }).getEngine();
      engine();
      hh.ctx.config.update({ ocr: { quality: 'accurate' } });
      engine();
      hh.ctx.config.update({ ocr: { quality: 'balanced' } });
      engine();
      hh.ctx.config.update({ ocr: { modelVersion: 'v6', modelSize: 'medium' } });
      engine();
      hh.ctx.config.update({ ocr: { modelSize: 'small' } });
      engine();
      expect(choices).toEqual([true, false, true, false, true]);
    } finally {
      await service.stop();
    }
  });
});

describe('automatic OCR before the AI analysis', () => {
  it('reads documents without or with garbled text in "poor" mode and analyses the OCR text', async () => {
    const hh = await harness({ config: { ocr: { enabled: true, mode: 'poor' } } });
    hh.paperless.addDocument({ id: 1, title: 'good.pdf', content: GOOD });
    hh.paperless.addDocument({ id: 2, title: 'garbled.pdf', content: GARBAGE });
    hh.paperless.addDocument({ id: 3, title: 'empty.pdf', content: '' });

    expect(await scan(hh)).toBe(3);
    // Only the two bad documents were downloaded and read.
    expect(hh.ocrEngine.calls).toHaveLength(2);
    expect(hh.paperless.calls('GET', /^\/api\/documents\/\d+\/download\/$/).map((c) => c.path)).toEqual(
      expect.arrayContaining(['/api/documents/2/download/', '/api/documents/3/download/']),
    );
    expect(hh.paperless.calls('GET', '/api/documents/1/download/')).toHaveLength(0);
    // The AI saw the OCR text, not the garbage.
    expect(prompts(hh).filter((u) => u.includes(OCR_TEXT))).toHaveLength(2);
    expect(prompts(hh).some((u) => u.includes('Mlrmstr'))).toBe(false);
    // Written back (default) and then renamed by the AI pipeline.
    expect(hh.paperless.docs.get(2)!.content).toBe(OCR_TEXT);
    expect(hh.paperless.docs.get(2)!.title).toBe('Stromrechnung November 2026');
    expect(hh.ctx.repos.documents.get(2)?.status).toBe('processed');
  });

  it('reads only documents without text in "missing" mode', async () => {
    const hh = await harness({ config: { ocr: { enabled: true, mode: 'missing' } } });
    hh.paperless.addDocument({ id: 2, title: 'garbled.pdf', content: GARBAGE });
    hh.paperless.addDocument({ id: 3, title: 'empty.pdf', content: '' });
    await scan(hh);
    expect(hh.ocrEngine.calls).toHaveLength(1);
    expect(hh.paperless.docs.get(3)!.content).toBe(OCR_TEXT);
    expect(hh.paperless.docs.get(2)!.content).toBe(GARBAGE);
  });

  it('reads every document in "always" mode but never twice for the same version', async () => {
    const hh = await harness({ config: { ocr: { enabled: true, mode: 'always', writeBack: false } } });
    hh.paperless.addDocument({ id: 1, title: 'scan.pdf', content: GARBAGE });
    hh.paperless.addDocument({ id: 4, title: 'good.pdf', content: GOOD });
    await scan(hh);
    expect(hh.ocrEngine.calls).toHaveLength(2);
    // Re-analysing the same version uses the stored OCR text.
    hh.engine.enqueue(1, { source: 'manual', force: true });
    await hh.engine.drain(10_000);
    expect(hh.ocrEngine.calls).toHaveLength(2);
    expect(prompts(hh).at(-1)).toContain(OCR_TEXT);
  });

  it('keeps the Paperless text when the OCR text does not score better', async () => {
    // GOOD scores 82, the (shorter) OCR text 72 – e.g. a clean text layer vs. a mediocre OCR run.
    const hh = await harness({ config: { ocr: { enabled: true, mode: 'always' } } });
    hh.paperless.addDocument({ id: 4, title: 'good.pdf', content: GOOD });
    await scan(hh);
    expect(hh.ocrEngine.calls).toHaveLength(1);
    expect(hh.paperless.docs.get(4)!.content).toBe(GOOD);
    expect(hh.paperless.patches(4).some((p) => 'content' in (p.body as object))).toBe(false);
    // The AI analysed the better (existing) text.
    expect(prompts(hh)[0]).toContain('Sehr geehrte Damen und Herren');
    expect(prompts(hh)[0]).not.toContain(OCR_TEXT);
    expect(hh.ctx.repos.ocr.result(4)).toMatchObject({ status: 'done', kept_original: 1, written_back: 0, score_before: 82, score_after: 72 });
    // Not read again on the next analysis of the same version.
    hh.engine.enqueue(4, { source: 'manual', force: true });
    await hh.engine.drain(10_000);
    expect(hh.ocrEngine.calls).toHaveLength(1);
    expect(prompts(hh).at(-1)).not.toContain(OCR_TEXT);
  });

  it('does nothing automatically in manual mode or when disabled', async () => {
    for (const ocr of [{ enabled: true, mode: 'manual' as const }, { enabled: false, mode: 'always' as const }]) {
      const hh = await harness({ config: { ocr } });
      hh.paperless.addDocument({ id: 3, title: 'empty.pdf', content: '' });
      await scan(hh);
      expect(hh.ocrEngine.calls).toHaveLength(0);
      expect(hh.ctx.repos.documents.get(3)?.reason).toMatch(/No text content/);
      await hh.close();
      h = null;
    }
  });

  it('keeps the text local when write-back is off and uses it for the analysis', async () => {
    const hh = await harness({ config: { ocr: { enabled: true, mode: 'poor', writeBack: false } } });
    hh.paperless.addDocument({ id: 3, title: 'empty.pdf', content: '' });
    await scan(hh);
    expect(hh.paperless.docs.get(3)!.content).toBe('');
    expect(hh.paperless.patches(3).some((p) => 'content' in (p.body as object))).toBe(false);
    expect(prompts(hh)[0]).toContain(OCR_TEXT);
    expect(hh.ctx.repos.ocr.localText(3, hh.ctx.repos.ocr.result(3)!.source_modified)).toBe(OCR_TEXT);
  });

  it('continues with the Paperless text when OCR fails and never writes back an empty result', async () => {
    const hh = await harness({ config: { ocr: { enabled: true, mode: 'poor' } } });
    hh.ocrEngine.error = new Error('model download failed');
    hh.paperless.addDocument({ id: 2, title: 'garbled.pdf', content: GARBAGE });
    await scan(hh);
    expect(hh.ctx.repos.ocr.result(2)?.status).toBe('failed');
    expect(hh.ctx.repos.ocr.result(2)?.error).toContain('model download failed');
    expect(hh.ctx.repos.documents.get(2)?.status).toBe('processed');

    // Without any text a failed OCR is an error that is retried, not "no text".
    hh.paperless.addDocument({ id: 6, title: 'empty.pdf', content: '' });
    await scan(hh);
    expect(hh.ctx.repos.documents.get(6)).toMatchObject({ status: 'failed', attempts: 1 });
    expect(hh.ctx.repos.documents.get(6)?.reason).toContain('OCR failed: model download failed');

    hh.ocrEngine.error = null;
    hh.ocrEngine.text = '  ';
    hh.paperless.addDocument({ id: 5, title: 'blank.pdf', content: '' });
    await scan(hh);
    expect(hh.paperless.patches(5).some((p) => 'content' in (p.body as object))).toBe(false);
    expect(hh.ctx.repos.documents.get(5)?.reason).toBe('No text found, not even with OCR');
  });

  it('defers a temporary download outage before OCR without consuming an attempt', async () => {
    const hh = await harness({ config: { processing: { maxAttempts: 1 }, ocr: { enabled: true, mode: 'missing' } } });
    hh.paperless.addDocument({ id: 9, title: 'empty.pdf', content: '' });
    vi.spyOn(hh.ctx.paperless(), 'download').mockRejectedValueOnce(new PaperlessError('unavailable', 503, new HttpError('503', 503, null, 'http://fixture', 0)));
    hh.engine.enqueue(9, { source: 'ocr', force: true, ocr: true });
    await vi.waitFor(() => expect(hh.engine.status().pauseReason).toBe('archive_unavailable'));
    expect(hh.ctx.repos.documents.get(9)).toBeUndefined();
    expect(hh.ocrEngine.calls).toHaveLength(0);
    await hh.engine.drain(10_000);
    expect(hh.ctx.repos.documents.get(9)?.status).toBe('processed');
    expect(hh.ocrEngine.calls).toHaveLength(1);
  });

  it('resumes analysis after a forced OCR write and AI outage without losing the undo history', async () => {
    const hh = await harness({ config: { processing: { maxAttempts: 1 }, ocr: { enabled: true, mode: 'manual', writeBack: true } } });
    hh.paperless.addDocument({ id: 9, title: 'garbled.pdf', content: GARBAGE });
    let calls = 0;
    hh.llm.reply(() => ++calls <= 3 ? { status: 503, error: { error: { message: 'Unavailable' } }, headers: { 'Retry-After': '0' } } : analysisJson({ title: 'Recovered' }));
    hh.engine.enqueue(9, { source: 'ocr', force: true, ocr: true });
    await vi.waitFor(() => expect(hh.engine.status().pauseReason).toBe('ai_unavailable'));
    expect(hh.ocrEngine.calls).toHaveLength(1);
    expect(hh.ctx.repos.ocr.result(9)).toMatchObject({ previous_text: GARBAGE, written_back: 1 });
    await hh.engine.drain(10_000);
    expect(hh.ctx.repos.documents.get(9)?.status).toBe('processed');
    expect(hh.paperless.docs.get(9)?.title).toBe('Recovered');
    expect(hh.ocrEngine.calls).toHaveLength(1);
    expect(hh.ctx.repos.ocr.result(9)).toMatchObject({ previous_text: GARBAGE, written_back: 1 });
    await hh.ocr.revert(9);
    expect(hh.paperless.docs.get(9)?.content).toBe(GARBAGE);
  });

  it('picks up documents skipped for missing text once automatic OCR is enabled', async () => {
    const hh = await harness();
    hh.paperless.addDocument({ id: 3, title: 'empty.pdf', content: '' });
    await scan(hh);
    expect(hh.ctx.repos.documents.get(3)?.status).toBe('skipped');
    hh.ctx.config.update({ ocr: { enabled: true, mode: 'missing' } });
    expect(await scan(hh)).toBe(1);
    expect(hh.ctx.repos.documents.get(3)?.status).toBe('processed');
    // Not queued again on the next scan.
    expect(await scan(hh)).toBe(0);
  });
});

describe('OCR page API', () => {
  it('lists the text quality of all documents with counts and filters', async () => {
    const hh = await harness({ config: { ocr: { enabled: true, mode: 'manual' } } });
    hh.paperless.addDocument({ id: 1, title: 'good.pdf', content: GOOD });
    hh.paperless.addDocument({ id: 2, title: 'garbled.pdf', content: GARBAGE });
    hh.paperless.addDocument({ id: 3, title: 'empty.pdf', content: '' });
    await hh.ocr.assessArchive();
    const cookie = await hh.login();

    const all = await hh.inject({ method: 'GET', url: '/api/ocr/documents', headers: { cookie } });
    expect(all.statusCode).toBe(200);
    const body = all.json();
    expect(body.total).toBe(3);
    expect(body.items.map((i: { id: number }) => i.id)).toEqual([3, 2, 1]); // worst first
    expect(body.items[0].quality.level).toBe('missing');
    expect(body.items[1].quality.level).toBe('poor');
    expect(body.items[2].quality.level).toBe('good');
    expect(body.counts).toMatchObject({ all: 3, needs: 2, missing: 1, poor: 1, good: 1, done: 0 });

    const needs = await hh.inject({ method: 'GET', url: '/api/ocr/documents?filter=needs&search=garb', headers: { cookie } });
    expect(needs.json().items.map((i: { id: number }) => i.id)).toEqual([2]);
  });

  it('runs OCR on request, then the AI pipeline, and can revert the text', async () => {
    const hh = await harness({ config: { ocr: { enabled: true, mode: 'manual' } } });
    hh.paperless.addDocument({ id: 2, title: 'garbled.pdf', content: GARBAGE });
    await hh.ocr.assessArchive();
    const cookie = await hh.login();

    const run = await hh.inject({ method: 'POST', url: '/api/ocr/run', headers: { cookie }, payload: { filter: 'needs' } });
    expect(run.statusCode).toBe(200);
    expect(run.json().queued).toBe(1);
    await hh.engine.drain(10_000);

    expect(hh.paperless.docs.get(2)!.content).toBe(OCR_TEXT);
    expect(hh.paperless.docs.get(2)!.title).toBe('Stromrechnung November 2026');
    const list = (await hh.inject({ method: 'GET', url: '/api/ocr/documents?filter=done', headers: { cookie } })).json();
    expect(list.items[0]).toMatchObject({ id: 2, ocr: { status: 'done', writtenBack: true, provider: 'cpu' } });
    expect(list.counts.needs).toBe(0);

    // Side by side: the text before the OCR, not the (identical) current Paperless text.
    const detail = (await hh.inject({ method: 'GET', url: '/api/ocr/documents/2', headers: { cookie } })).json();
    expect(detail).toMatchObject({ id: 2, originalText: GARBAGE, ocrText: OCR_TEXT, inPaperless: true, originalQuality: { level: 'poor' } });
    expect(detail.ocrQuality.score).toBeGreaterThan(detail.originalQuality.score);

    const revert = await hh.inject({ method: 'POST', url: '/api/ocr/documents/2/revert', headers: { cookie } });
    expect(revert.statusCode).toBe(200);
    expect(hh.paperless.docs.get(2)!.content).toBe(GARBAGE);
    const again = await hh.inject({ method: 'POST', url: '/api/ocr/documents/2/revert', headers: { cookie } });
    expect(again.statusCode).toBe(422);
  });

  it('reports a requested run as busy until its AI analysis has finished', async () => {
    const hh = await harness({ config: { ocr: { enabled: true, mode: 'manual' } } });
    hh.paperless.addDocument({ id: 2, title: 'garbled.pdf', content: GARBAGE });
    hh.paperless.addDocument({ id: 3, title: 'empty.pdf', content: '' });
    await hh.ocr.assessArchive();
    // The model answers only when released: the first document waits in its AI analysis.
    let release!: () => void;
    const gate = new Promise<void>((resolve) => (release = resolve));
    hh.llm.reply(async () => {
      await gate;
      return analysisJson({ title: 'Done', tags: ['Misc'] });
    });
    const headers = hh.apiKeyHeaders();
    const get = async (url: string) => (await hh.inject({ method: 'GET', url, headers })).json();
    expect((await hh.inject({ method: 'POST', url: '/api/ocr/run', headers, payload: { ids: [2, 3] } })).json().queued).toBe(2);

    await vi.waitFor(() => expect(hh.ctx.repos.ocr.result(2)?.status).toBe('done'));
    // Nothing is being read at this moment – but both runs are still pending (the page keeps refreshing).
    const busy = await get('/api/ocr/status');
    expect(busy).toMatchObject({ active: null, queue: 2 });
    const list = await get('/api/ocr/documents?filter=all&sort=id&order=asc');
    expect(list.items.map((i: { job: unknown }) => i.job)).toEqual([{ state: 'running' }, { state: 'queued' }]);

    release();
    await hh.engine.drain(10_000);
    expect(await get('/api/ocr/status')).toMatchObject({ active: null, queue: 0 });
    expect((await get('/api/ocr/documents?filter=all')).items.every((i: { job: unknown }) => i.job === null)).toBe(true);
  });

  it('saves a kept-back OCR text on request and analyses the document again', async () => {
    const hh = await harness({ config: { ocr: { enabled: true, mode: 'always' } } });
    hh.paperless.addDocument({ id: 4, title: 'good.pdf', content: GOOD });
    await scan(hh);
    const cookie = await hh.login();
    const get = async (url: string) => (await hh.inject({ method: 'GET', url, headers: { cookie } })).json();

    const before = await get('/api/ocr/documents/4');
    expect(before).toMatchObject({ originalText: GOOD, ocrText: OCR_TEXT, inPaperless: false, ocr: { keptOriginal: true, scoreBefore: 82, scoreAfter: 72 } });
    const list = await get('/api/ocr/documents?filter=done');
    expect(list.items[0].ocr).toMatchObject({ keptOriginal: true, writtenBack: false });

    const calls = prompts(hh).length;
    expect((await hh.inject({ method: 'POST', url: '/api/ocr/documents/4/apply', headers: { cookie } })).statusCode).toBe(200);
    await hh.engine.drain(10_000);
    expect(hh.paperless.docs.get(4)!.content).toBe(OCR_TEXT);
    expect(prompts(hh).length).toBe(calls + 1);
    expect(prompts(hh).at(-1)).toContain(OCR_TEXT);
    expect(hh.ocrEngine.calls).toHaveLength(1); // analysed again, not read again
    expect(await get('/api/ocr/documents/4')).toMatchObject({ originalText: GOOD, inPaperless: true, ocr: { keptOriginal: false } });
    // Applying twice is refused; undo restores the original text.
    expect((await hh.inject({ method: 'POST', url: '/api/ocr/documents/4/apply', headers: { cookie } })).statusCode).toBe(422);
    expect((await hh.inject({ method: 'POST', url: '/api/ocr/documents/4/revert', headers: { cookie } })).statusCode).toBe(200);
    expect(hh.paperless.docs.get(4)!.content).toBe(GOOD);
  });

  it('refuses to run while OCR is disabled', async () => {
    const hh = await harness();
    hh.paperless.addDocument({ id: 3, title: 'empty.pdf', content: '' });
    const res = await hh.inject({ method: 'POST', url: '/api/ocr/run', headers: hh.apiKeyHeaders(), payload: { ids: [3] } });
    expect(res.statusCode).toBe(409);
    expect(res.json().error).toMatch(/OCR is disabled/);
  });

  it('uses the archived PDF when the original is not a PDF or an image', async () => {
    const hh = await harness({ config: { ocr: { enabled: true, mode: 'missing' } } });
    hh.paperless.addDocument({
      id: 7,
      title: 'letter.docx',
      content: '',
      file: { data: Buffer.from('PK\u0003\u0004 docx'), contentType: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' },
      archive: Buffer.from('%PDF-1.7 archived'),
    });
    await scan(hh);
    expect(Buffer.from(hh.ocrEngine.calls[0].bytes).toString('latin1')).toContain('%PDF-1.7 archived');
  });

  it('reports the status with queue and analysis progress', async () => {
    const hh = await harness({ config: { ocr: { enabled: true } } });
    const res = await hh.inject({ method: 'GET', url: '/api/ocr/status', headers: hh.apiKeyHeaders() });
    expect(res.statusCode).toBe(200);
    expect(res.json()).toMatchObject({ enabled: true, available: true, mode: 'poor', writeBack: true, queue: 0, active: null });
    expect(res.json().model).toEqual({ version: 'v5', size: null, label: 'PP-OCRv5', note: null });
  });

  it('uses PP-OCRv6 in the chosen size, restarts the OCR for another model and falls back to v5 for other scripts', async () => {
    const hh = await harness({ config: { ocr: { enabled: true } } });
    const { OcrService } = await import('../../src/server/ocr/service.js');
    const options: Record<string, unknown>[] = [];
    let disposed = 0;
    const service = new OcrService(hh.ctx, (o) => {
      options.push(o as unknown as Record<string, unknown>);
      return { ...hh.ocrEngine, run: hh.ocrEngine.run.bind(hh.ocrEngine), dispose: async () => void disposed++, provider: null } as never;
    });
    const engine = () => (service as unknown as { getEngine(): unknown }).getEngine();
    engine();
    expect(options[0]).toMatchObject({ language: 'latin', detector: 'mobile' });
    expect(options[0].v6).toBeUndefined();

    hh.ctx.config.update({ ocr: { modelVersion: 'v6', modelSize: 'tiny' } });
    await vi.waitFor(() => expect(disposed).toBe(1));
    engine();
    expect(options[1]).toMatchObject({ v6: 'tiny', language: 'latin' });
    expect(service.status(0).model).toEqual({ version: 'v6', size: 'tiny', label: 'PP-OCRv6 tiny', note: null });

    // Cyrillic is not read by PP-OCRv6: v5 with a note, in the API too.
    hh.ctx.config.update({ ocr: { language: 'cyrillic' } });
    engine();
    expect(options[2].v6).toBeUndefined();
    expect(service.status(0).model).toMatchObject({ version: 'v5', note: expect.stringContaining('PP-OCRv6 does not read Cyrillic') });
    const res = await hh.inject({ method: 'GET', url: '/api/ocr/status', headers: hh.apiKeyHeaders() });
    expect(res.json().model.label).toBe('PP-OCRv5');
    await service.stop();
  });
});

describe('manual OCR-only operation', () => {
  it('reads with no configured AI provider and changes only native text, not classification state', async () => {
    const hh = await harness({ config: { ai: { provider: 'openai', openai: { apiKey: '' } }, ocr: { enabled: true, mode: 'manual' } } });
    expect(hh.ctx.isConfigured()).toBe(false);
    hh.paperless.addDocument({ id: 21, title: 'Original title', content: '', tags: [], page_count: 1 });
    const before = hh.ctx.repos.documents.get(21);
    const headers = hh.apiKeyHeaders();
    expect((await hh.inject({ method: 'POST', url: '/api/ocr/assess', headers })).statusCode).toBe(202);
    await hh.ocr.assessArchive();
    const res = await hh.inject({ method: 'POST', url: '/api/ocr/run', headers, payload: { ids: [21, 21], ocrOnly: true } });
    expect(res.statusCode).toBe(200);
    expect(res.json()).toMatchObject({ queued: 1, notQueued: 0 });
    await hh.engine.drain(10_000);
    expect(hh.ocrEngine.calls).toHaveLength(1);
    expect(hh.paperless.docs.get(21)).toMatchObject({ title: 'Original title', content: OCR_TEXT, tags: [] });
    expect(hh.paperless.patches(21).map((p) => p.body)).toEqual([{ content: OCR_TEXT }]);
    expect(hh.ctx.repos.documents.get(21)).toEqual(before);
    expect(hh.ctx.repos.ocr.result(21)).toMatchObject({ status: 'done', written_back: 1 });
    expect(hh.llm.requests).toHaveLength(0);
    const normal = await hh.inject({ method: 'POST', url: '/api/ocr/run', headers, payload: { ids: [21] } });
    expect(normal.statusCode).toBe(409);
  });

  it('never promotes or replaces waiting jobs with a conflicting OCR/classification mode', async () => {
    const hh = await harness({ config: { ocr: { enabled: true, mode: 'manual', writeBack: false } } });
    hh.paperless.addDocument({ id: 22, title: 'Already waiting', content: '' });
    hh.paperless.addDocument({ id: 23, title: 'Only OCR', content: '' });
    hh.engine.pause();
    const headers = hh.apiKeyHeaders();
    hh.engine.enqueue(22, { source: 'manual', force: true });
    const refused = await hh.inject({ method: 'POST', url: '/api/ocr/run', headers, payload: { ids: [22], ocrOnly: true } });
    expect(refused.json()).toMatchObject({ queued: 0, notQueued: 1 });
    const only = await hh.inject({ method: 'POST', url: '/api/ocr/run', headers, payload: { ids: [23], ocrOnly: true } });
    expect(only.json()).toMatchObject({ queued: 1, notQueued: 0 });
    const normal = await hh.inject({ method: 'POST', url: '/api/ocr/run', headers, payload: { ids: [23] } });
    expect(normal.json()).toMatchObject({ queued: 0, notQueued: 1 });
    expect(hh.engine.ocrJobs().only).toEqual(new Set([23]));
    hh.engine.resume();
    await hh.engine.drain(10_000);
    expect(hh.ocrEngine.calls).toHaveLength(1);
    expect(hh.ctx.repos.documents.get(23)).toBeFalsy();
    expect(hh.paperless.docs.get(23)?.title).toBe('Only OCR');
  });

  it('respects native change permission and failed OCR cannot fall through to AI', async () => {
    const hh = await harness({ config: { ocr: { enabled: true, mode: 'manual' } } });
    hh.paperless.addDocument({ id: 24, title: 'Read only', user_can_change: false, content: GOOD });
    hh.paperless.addDocument({ id: 25, title: 'OCR failed', content: GOOD });
    hh.ocrEngine.error = new Error('synthetic OCR failure');
    const before = [hh.ctx.repos.documents.get(24), hh.ctx.repos.documents.get(25)];
    await hh.inject({ method: 'POST', url: '/api/ocr/run', headers: hh.apiKeyHeaders(), payload: { ids: [24, 25], ocrOnly: true } });
    await hh.engine.drain(10_000);
    expect(hh.ocrEngine.calls).toHaveLength(1);
    expect(hh.llm.requests).toHaveLength(0);
    expect(hh.paperless.patches(24)).toHaveLength(0);
    expect(hh.paperless.patches(25)).toHaveLength(0);
    expect(hh.ctx.repos.ocr.result(25)).toMatchObject({ status: 'failed' });
    expect([hh.ctx.repos.documents.get(24), hh.ctx.repos.documents.get(25)]).toEqual(before);
  });

  it('keeps bounded partial OCR results for inspection, never overwriting or applying them', async () => {
    const hh = await harness({ config: { ocr: { enabled: true, mode: 'manual', maxPages: 1 } } });
    const doc = hh.paperless.addDocument({ id: 26, title: 'Long document', content: GARBAGE, page_count: 3 });
    const actualRun = hh.ocrEngine.run.bind(hh.ocrEngine);
    vi.spyOn(hh.ocrEngine, 'run').mockImplementationOnce(async (...args) => {
      const result = await actualRun(...args);
      return { ...result, totalPages: 3 };
    });
    const headers = hh.apiKeyHeaders();
    await hh.inject({ method: 'POST', url: '/api/ocr/run', headers, payload: { ids: [26], ocrOnly: true } });
    await hh.engine.drain(10_000);
    expect(hh.ocrEngine.calls[0].render.maxPages).toBe(1);
    expect(hh.ctx.repos.ocr.result(26)).toMatchObject({ status: 'done', kept_original: 1, written_back: 0, pages: 1, total_pages: 3 });
    expect(hh.paperless.docs.get(26)?.content).toBe(GARBAGE);
    expect(doc.content).toBe(GARBAGE);
    expect(hh.paperless.patches(26)).toHaveLength(0);
    const result = await hh.inject({ method: 'POST', url: '/api/ocr/documents/26/apply', headers });
    expect(result.statusCode).toBeGreaterThanOrEqual(400);
    expect(hh.paperless.patches(26)).toHaveLength(0);
    expect(hh.llm.requests).toHaveLength(0);
  });
});

describe('OCR-only freshness and undo safeguards', () => {
  it('does not store or write OCR from a changed native document or lost permission', async () => {
    const hh = await harness({ config: { ocr: { enabled: true, mode: 'manual' } } });
    const first = hh.paperless.addDocument({ id: 31, title: 'Concurrent native edit', content: GARBAGE });
    const second = hh.paperless.addDocument({ id: 32, title: 'Lost permission', content: GARBAGE });
    const run = hh.ocrEngine.run.bind(hh.ocrEngine);
    vi.spyOn(hh.ocrEngine, 'run').mockImplementationOnce(async (...args) => {
      const result = await run(...args);
      first.content = GOOD;
      first.modified = '2026-12-30T12:00:00Z';
      return result;
    }).mockImplementationOnce(async (...args) => {
      const result = await run(...args);
      second.user_can_change = false;
      return result;
    });
    const headers = hh.apiKeyHeaders();
    await hh.inject({ method: 'POST', url: '/api/ocr/run', headers, payload: { ids: [31, 32], ocrOnly: true } });
    await hh.engine.drain(10_000);
    expect(hh.ocrEngine.calls).toHaveLength(2);
    expect(hh.ctx.repos.ocr.result(31)).toBeFalsy();
    expect(hh.ctx.repos.ocr.result(32)).toBeFalsy();
    expect(hh.paperless.patches(31)).toHaveLength(0);
    expect(hh.paperless.patches(32)).toHaveLength(0);
    expect(first.content).toBe(GOOD);
    expect(hh.llm.requests).toHaveLength(0);
  });

  it('preserves applied undo state, refuses stale revert and stale manual apply', async () => {
    const hh = await harness({ config: { ocr: { enabled: true, mode: 'manual' } } });
    const first = hh.paperless.addDocument({ id: 33, title: 'Applied', content: GARBAGE });
    const second = hh.paperless.addDocument({ id: 34, title: 'Local OCR', content: GARBAGE });
    const headers = hh.apiKeyHeaders();
    await hh.inject({ method: 'POST', url: '/api/ocr/run', headers, payload: { ids: [33], ocrOnly: true } });
    await hh.engine.drain(10_000);
    const previous = hh.ctx.repos.ocr.result(33);
    expect(previous).toMatchObject({ written_back: 1, previous_text: GARBAGE });
    const refused = await hh.inject({ method: 'POST', url: '/api/ocr/run', headers, payload: { ids: [33], ocrOnly: true } });
    expect(refused.json()).toMatchObject({ queued: 0, notQueued: 1 });
    await hh.engine.drain(10_000);
    expect(hh.ocrEngine.calls).toHaveLength(1);
    expect(hh.ctx.repos.ocr.result(33)).toEqual(previous);
    first.content = GOOD;
    first.modified = '2026-12-30T12:00:00Z';
    expect((await hh.inject({ method: 'POST', url: '/api/ocr/documents/33/revert', headers })).statusCode).toBeGreaterThanOrEqual(400);
    expect(first.content).toBe(GOOD);
    expect(hh.paperless.patches(33)).toHaveLength(1);
    hh.ctx.config.update({ ocr: { writeBack: false } });
    await hh.inject({ method: 'POST', url: '/api/ocr/run', headers, payload: { ids: [34], ocrOnly: true } });
    await hh.engine.drain(10_000);
    second.content = GOOD;
    second.modified = '2026-12-30T12:00:00Z';
    expect((await hh.inject({ method: 'POST', url: '/api/ocr/documents/34/apply', headers })).statusCode).toBeGreaterThanOrEqual(400);
    expect(hh.paperless.patches(34)).toHaveLength(0);
    expect(hh.llm.requests).toHaveLength(0);
  });

  it('bypasses chat-only cooldowns but never reopens an active archive outage', async () => {
    const hh = await harness({ config: { ocr: { enabled: true, mode: 'manual', writeBack: false } } });
    hh.paperless.addDocument({ id: 36, title: 'OCR only during AI cooldown', content: GARBAGE });
    hh.paperless.addDocument({ id: 37, title: 'Blocked archive outage', content: GARBAGE });
    const cooldown = (hh.engine as unknown as { startCooldown(reason: 'archive_unavailable' | 'rate_limit', retryAfter?: number): number });
    cooldown.startCooldown('rate_limit', 50_000);
    const done = new Promise<void>((resolve) => hh.engine.once('job', () => resolve()));
    hh.engine.enqueue(36, { source: 'ocr', ocr: true, ocrOnly: true });
    await done;
    expect(hh.ocrEngine.calls).toHaveLength(1);
    cooldown.startCooldown('archive_unavailable', 50_000);
    cooldown.startCooldown('rate_limit', 50_000);
    expect(hh.engine.status().pauseReason).toBe('archive_unavailable');
    hh.engine.enqueue(37, { source: 'ocr', ocr: true, ocrOnly: true });
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(hh.ocrEngine.calls).toHaveLength(1);
    expect(hh.engine.ocrJobs().queued.has(37)).toBe(true);
    expect(hh.llm.requests).toHaveLength(0);
  });

  it('excludes incomplete legacy local OCR from all document retrieval', async () => {
    const hh = await harness();
    const doc = hh.paperless.addDocument({ id: 38, title: 'Legacy partial', content: GOOD });
    hh.ctx.repos.ocr.saveResult(38, {
      text: OCR_TEXT, chars: OCR_TEXT.length, pages: 1, totalPages: 3, meanScore: 0.9,
      provider: 'cpu', durationMs: 1, sourceModified: doc.modified, scoreBefore: 20, scoreAfter: 80, keptOriginal: false,
    });
    expect(hh.ctx.repos.ocr.localText(38, doc.modified)).toBeNull();
    // The local OCR result remains available for inspection.
    expect(hh.ctx.repos.ocr.result(38)?.text).toBe(OCR_TEXT);
  });
});

describe('OCR-only write-back consent', () => {
  it('cannot upgrade a local-only queued or active OCR request to a native write', async () => {
    const hh = await harness({ config: { ocr: { enabled: true, mode: 'manual', writeBack: false } } });
    hh.paperless.addDocument({ id: 41, title: 'Queued with write-back off', content: GARBAGE });
    hh.paperless.addDocument({ id: 42, title: 'Explicit local-only', content: GARBAGE });
    hh.paperless.addDocument({ id: 43, title: 'Enabled mid-OCR', content: GARBAGE });
    hh.paperless.addDocument({ id: 44, title: 'Read-start off', content: GARBAGE });
    hh.paperless.addDocument({ id: 45, title: 'Disabled mid-OCR', content: GARBAGE });
    hh.paperless.addDocument({ id: 46, title: 'Existing distinct consent', content: GARBAGE });
    const headers = hh.apiKeyHeaders();
    const invalid = await hh.inject({ method: 'POST', url: '/api/ocr/run', headers, payload: { ids: [41], allowWriteBack: false } });
    expect(invalid.statusCode).toBe(400);
    expect(hh.ocrEngine.calls).toHaveLength(0);
    hh.engine.pause();
    await hh.inject({ method: 'POST', url: '/api/ocr/run', headers, payload: { ids: [41], ocrOnly: true } });
    hh.ctx.config.update({ ocr: { writeBack: true } });
    hh.engine.resume();
    await hh.engine.drain(10_000);
    await hh.inject({ method: 'POST', url: '/api/ocr/run', headers, payload: { ids: [42], ocrOnly: true, allowWriteBack: false } });
    await hh.engine.drain(10_000);
    hh.ctx.config.update({ ocr: { writeBack: false } });
    const actual = hh.ocrEngine.run.bind(hh.ocrEngine);
    vi.spyOn(hh.ocrEngine, 'run').mockImplementationOnce(async (...args) => {
      const result = await actual(...args);
      hh.ctx.config.update({ ocr: { writeBack: true } });
      return result;
    });
    await hh.inject({ method: 'POST', url: '/api/ocr/run', headers, payload: { ids: [43], ocrOnly: true } });
    await hh.engine.drain(10_000);
    // Accepted while enabled, but disabled before the OCR worker starts, then re-enabled mid-OCR.
    hh.engine.pause();
    await hh.inject({ method: 'POST', url: '/api/ocr/run', headers, payload: { ids: [44], ocrOnly: true } });
    hh.ctx.config.update({ ocr: { writeBack: false } });
    vi.spyOn(hh.ocrEngine, 'run').mockImplementationOnce(async (...args) => {
      const result = await actual(...args);
      hh.ctx.config.update({ ocr: { writeBack: true } });
      return result;
    });
    hh.engine.resume();
    await hh.engine.drain(10_000);
    // Consent revoked before the eventual native write.
    vi.spyOn(hh.ocrEngine, 'run').mockImplementationOnce(async (...args) => {
      const result = await actual(...args);
      hh.ctx.config.update({ ocr: { writeBack: false } });
      return result;
    });
    await hh.inject({ method: 'POST', url: '/api/ocr/run', headers, payload: { ids: [45], ocrOnly: true } });
    await hh.engine.drain(10_000);
    // A prior write-enabled job cannot be silently acknowledged as a second local-only request.
    hh.ctx.config.update({ ocr: { writeBack: true } });
    hh.engine.pause();
    expect(hh.engine.enqueue(46, { source: 'ocr', ocr: true, ocrOnly: true })).toBe(true);
    const conflict = await hh.inject({ method: 'POST', url: '/api/ocr/run', headers, payload: { ids: [46], ocrOnly: true, allowWriteBack: false } });
    expect(conflict.json()).toMatchObject({ queued: 0, notQueued: 1 });
    hh.engine.resume();
    await hh.engine.drain(10_000);
    expect(hh.paperless.patches(46).map((p) => p.body)).toEqual([{ content: OCR_TEXT }]);
    for (const id of [41, 42, 43, 44, 45]) {
      expect(hh.paperless.patches(id)).toHaveLength(0);
      expect(hh.ctx.repos.ocr.result(id)).toMatchObject({ status: 'done', written_back: 0, text: OCR_TEXT });
    }
    expect(hh.llm.requests).toHaveLength(0);
  });
});
