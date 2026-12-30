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
