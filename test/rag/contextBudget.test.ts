import { afterEach, describe, expect, it, vi } from 'vitest';
import { createHarness, type Harness } from '../helpers/appHarness.js';
import { estimateTokens } from '../../src/server/ai/tokens.js';
import type { ChatStreamEvent } from '../../src/shared/api.js';
import type { ChunkWithMeta } from '../../src/server/rag/store.js';
import type { RetrievedDocument } from '../../src/server/rag/service.js';

let h: Harness | undefined;
afterEach(async () => { await h?.close(); h = undefined; });

function doc(hh: Harness, id: number, chunks: string[], ranked: number[], title = `Synthetic doc ${id}`): RetrievedDocument {
  const ids = hh.rag.store.upsertDocument({ id, title, modified: '2026-01-01', contentHash: `hash-${id}`, correspondent: null, documentType: null, created: '2026-01-01', tags: [] }, chunks);
  const meta = hh.rag.store.chunksWithMeta(ids);
  return { documentId: id, score: 1 / id, chunks: ranked.map((i) => meta.get(ids[i]) as ChunkWithMeta) };
}

async function chat(hh: Harness, question: string, filters?: { correspondent?: string }): Promise<ChatStreamEvent[]> {
  const events: ChatStreamEvent[] = [];
  for await (const event of hh.rag.chat(question, [], { filters })) events.push(event);
  return events;
}

function request(hh: Harness) {
  const req = hh.llm.chatRequests().at(-1)!;
  return req.body as { messages: { role: string; content: string }[]; max_tokens?: number; max_completion_tokens?: number };
}

describe('bounded archive chat context', () => {
  it('uses the best late passage before lower-ranked early passages and bounds actual prompt and source IDs', async () => {
    h = await createHarness({ embedding: 'none', config: { ai: { tokenLimit: 1024, responseTokens: 100 }, rag: { queryExpansion: false, contextTokens: 1000 } } });
    h.llm.reply('Synthetic answer [1]');
    const long = doc(h, 1, ['IRRELEVANT EARLY '.repeat(400), 'near beginning', 'far one', 'far two', 'near before', 'needle LATE-EVIDENCE the synthetic exact amount is 106.72 EUR.', 'near after'], [5, 0], 'Extremely long metadata '.repeat(120));
    const other = doc(h, 2, ['SECOND-EVIDENCE synthetic example.'], [0]);
    vi.spyOn(h.rag, 'search').mockResolvedValue({ query: 'needle', terms: ['needle'], documents: [long, other], mode: 'keyword', tookMs: 1 });
    const whole = vi.spyOn(h.rag.store, 'documentChunks');
    const events = await chat(h, 'needle');
    const req = request(h);
    const user = req.messages.find((m) => m.role === 'user')!.content;
    expect(user).toContain('LATE-EVIDENCE');
    expect(user).not.toContain('IRRELEVANT EARLY '.repeat(20));
    expect(whole.mock.calls.some(([id]) => id === 1)).toBe(false);
    const prompt = req.messages.reduce((sum, msg) => sum + estimateTokens(msg.content), 0);
    expect(prompt + (req.max_tokens ?? req.max_completion_tokens ?? 256)).toBeLessThanOrEqual(1024);
    const sources = events.find((e) => e.type === 'sources');
    if (!sources || sources.type !== 'sources') throw new Error('Missing sources');
    const markers = [...user.matchAll(/^\[(\d+)\]/gm)].map((m) => Number(m[1]));
    expect(sources.sources.map((src) => src.n)).toEqual(markers);
    expect(sources.sources[0].snippet).toContain('LATE-EVIDENCE');
  });

  it('uses bounded neighboring chunks for backfill and does not claim exact unfiltered facts for filtered questions', async () => {
    h = await createHarness({ embedding: 'none', config: { ai: { tokenLimit: 4096 }, rag: { queryExpansion: false, contextTokens: 1000 } } });
    h.llm.reply('Synthetic response [1]');
    const chunks = Array.from({ length: 20 }, (_, i) => `neighbor ${i} synthetic text`);
    chunks[10] = 'needle precise evidence';
    const long = doc(h, 1, chunks, [10]);
    vi.spyOn(h.rag, 'search').mockResolvedValue({ query: 'How many needle?', terms: ['needle'], documents: [long], mode: 'keyword', tookMs: 1 });
    const whole = vi.spyOn(h.rag.store, 'documentChunks');
    const events = await chat(h, 'How many needle?', { correspondent: 'Example filter' });
    const user = request(h).messages.find((m) => m.role === 'user')!.content;
    expect(user).toContain('needle precise evidence');
    expect(user).toContain('neighbor 9');
    expect(user).toContain('neighbor 11');
    expect(user).not.toContain('neighbor 19');
    expect(user).not.toContain('Archive facts');
    expect(whole).not.toHaveBeenCalled();
    expect(events.some((e) => e.type === 'sources')).toBe(true);
  });

  it('rejects an oversized question before any model calls', async () => {
    h = await createHarness({ embedding: 'none', config: { ai: { tokenLimit: 1024 }, rag: { queryExpansion: true, contextTokens: 1000 } } });
    await expect(chat(h, '9'.repeat(3000))).rejects.toThrow('Question is too long');
    expect(h.llm.requests).toHaveLength(0);
  });

  it('keeps huge conversation history within the query-analysis and answer budgets', async () => {
    h = await createHarness({ embedding: 'none', config: { ai: { tokenLimit: 1024 }, rag: { queryExpansion: true, contextTokens: 1000 } } });
    h.llm.reply('{"query":"synthetic needle","keywords":["needle"]}');
    const retrieved = doc(h, 1, ['Synthetic needle fact.'], [0]);
    vi.spyOn(h.rag, 'search').mockResolvedValue({ query: 'needle', terms: ['needle'], documents: [retrieved], mode: 'keyword', tookMs: 1 });
    for await (const _event of h.rag.chat('needle?', [{ role: 'user', content: '9'.repeat(5000) }])) { /* collect stream */ }
    const calls = h.llm.chatRequests();
    expect(calls.length).toBeGreaterThan(0);
    for (const call of calls) {
      const body = call.body as ReturnType<typeof request>;
      const estimate = body.messages.reduce((sum, m) => sum + estimateTokens(m.content), 0);
      expect(estimate + (body.max_tokens ?? body.max_completion_tokens ?? 256)).toBeLessThanOrEqual(1024);
    }
  });
});

describe('context integrity across retrieval and streaming', () => {
  it('uses a bounded first passage for metadata-only results even for very long documents', async () => {
    h = await createHarness({ embedding: 'none' });
    h.rag.store.upsertDocument({ id: 501, title: 'Large synthetic document', modified: '2026-01-01', contentHash: 'long', correspondent: 'Arctic Example', documentType: null, created: '2026-01-01', tags: [] }, Array.from({ length: 250 }, (_, i) => `passage ${i}`));
    vi.spyOn(h.rag.store, 'ftsSearch').mockReturnValue([]);
    const whole = vi.spyOn(h.rag.store, 'documentChunks');
    const first = vi.spyOn(h.rag.store, 'firstDocumentChunk');
    const result = await h.rag.search('documents from Arctic Example');
    expect(result.documents[0]?.documentId).toBe(501);
    expect(result.documents[0]?.chunks[0]?.text).toBe('passage 0');
    expect(first).toHaveBeenCalledWith(501);
    expect(whole).not.toHaveBeenCalled();
  });

  it('assigns dense citation numbers after skipping unavailable/blank source passages', async () => {
    h = await createHarness({ embedding: 'none', config: { rag: { queryExpansion: false } } });
    h.llm.reply('Synthetic [1][2]');
    const docs = [doc(h, 1, ['First evidence'], [0]), doc(h, 2, ['   '], [0]), doc(h, 3, ['Third evidence'], [0])];
    vi.spyOn(h.rag, 'search').mockResolvedValue({ query: 'example', terms: ['example'], documents: docs, mode: 'keyword', tookMs: 1 });
    const events = await chat(h, 'example');
    const sources = events.find((e) => e.type === 'sources');
    if (!sources || sources.type !== 'sources') throw new Error('Missing sources');
    expect(sources.sources.map((src) => [src.n, src.documentId])).toEqual([[1, 1], [2, 3]]);
    const user = request(h).messages.find((m) => m.role === 'user')!.content;
    expect(user).toContain('[1]');
    expect(user).toContain('[2]');
    expect(user).not.toContain('[3]');
  });

  it('discards retrieved stale passages when a new native index revision replaces them', async () => {
    h = await createHarness({ embedding: 'none', config: { rag: { queryExpansion: false } } });
    h.llm.reply('No matching context');
    const old = doc(h, 1, ['OLD REJECTED OCR', 'Old nearby passage'], [0]);
    vi.spyOn(h.rag, 'search').mockImplementation(async () => {
      doc(h!, 1, ['NEW corrected text', 'new neighbor', 'third', 'fourth'], [0]);
      return { query: 'example', terms: ['example'], documents: [old], mode: 'keyword', tookMs: 1 };
    });
    const events = await chat(h, 'example');
    const sources = events.find((e) => e.type === 'sources');
    if (!sources || sources.type !== 'sources') throw new Error('Missing sources');
    expect(sources.sources).toEqual([]);
    const user = request(h).messages.find((m) => m.role === 'user')!.content;
    expect(user).not.toMatch(/OLD REJECTED OCR|NEW corrected text|new neighbor/);
  });

  it('checks archive identity after streaming yields and refuses old evidence after a config switch', async () => {
    h = await createHarness({ embedding: 'none', config: { rag: { queryExpansion: true } } });
    const generator = h.rag.chat('example', []);
    const first = await generator.next();
    // An empty index may yield an initial indexing status first.
    if (!first.done && first.value.type === 'status' && first.value.message.includes('empty')) await generator.next();
    h.ctx.config.update({ paperless: { token: 'synthetic-new-token' } });
    await expect(generator.next()).rejects.toThrow('connection changed');
    expect(h.llm.requests).toHaveLength(0);
  });

  it('checks content revision after sources have been yielded and before inference', async () => {
    h = await createHarness({ embedding: 'none', config: { rag: { queryExpansion: false } } });
    const retrieved = doc(h, 1, ['OCR result to be undone'], [0]);
    vi.spyOn(h.rag, 'search').mockResolvedValue({ query: 'example', terms: ['example'], documents: [retrieved], mode: 'keyword', tookMs: 1 });
    const generator = h.rag.chat('example', []);
    for (;;) {
      const current = await generator.next();
      if (current.done) throw new Error('Missing sources');
      if (current.value.type === 'sources') break;
    }
    h.rag.store.deleteDocument(1);
    await generator.next(); // writing status
    await expect(generator.next()).rejects.toThrow('Document index changed');
    expect(h.llm.requests).toHaveLength(0);
  });
});
