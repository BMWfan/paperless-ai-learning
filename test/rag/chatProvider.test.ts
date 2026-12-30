import { afterEach, describe, expect, it } from 'vitest';
import { createHarness, type Harness } from '../helpers/appHarness.js';
import { MockLlm } from '../helpers/mockLlm.js';
import { documentChat, selectRelevantContent } from '../../src/server/rag/documentChat.js';
import { effectiveChatAi, azureDeploymentUrl } from '../../src/server/ai/factory.js';
import { defaultConfig } from '../../src/server/config/schema.js';

let h: Harness | undefined;
let other: MockLlm | undefined;
afterEach(async () => { await h?.close(); await other?.close(); h = undefined; other = undefined; });

async function archiveChat(hh: Harness, question: string) {
  const events = [];
  for await (const event of hh.rag.chat(question, [])) events.push(event);
  return events;
}

describe('explicit chat provider and instructions', () => {
  it('retains the original processing configuration by default', () => {
    const cfg = defaultConfig();
    expect(effectiveChatAi(cfg)).toEqual(cfg.ai);
    expect(cfg.rag.chatInstructions).toBe('');
  });

  it('routes query expansion, archive answer and document chat to the chosen existing provider, without changing processing or embedding identity', async () => {
    h = await createHarness({ embedding: 'none' });
    other = await new MockLlm().start();
    other.reply((req) => req.stream ? 'Synthetic answer [1]' : JSON.stringify({ query: 'invoice', keywords: ['invoice'] }));
    h.paperless.addDocument({ id: 1, title: 'Synthetic invoice', content: 'Invoice for synthetic service: 20 EUR.' });
    h.rag.store.upsertDocument({ id: 1, title: 'Synthetic invoice', modified: '2026-01-01', contentHash: 'synthetic', correspondent: null, documentType: null, created: '2026-01-01', tags: [] }, ['Invoice for synthetic service: 20 EUR.']);
    const embeddingKey = h.rag.embeddingSetup().key;
    const processingClient = h.ctx.llm();
    h.ctx.config.update({ ai: { ollama: { url: other.url } }, rag: { chatProvider: 'ollama', chatModel: 'chat-model', chatTokenLimit: 8192, chatInstructions: 'Use brief tables.' } });
    expect(h.ctx.cfg.ai.provider).toBe('custom');
    expect(h.ctx.llm().provider).toBe(processingClient.provider);
    expect(h.ctx.llm().model).toBe(processingClient.model);
    expect(h.rag.embeddingSetup().key).toBe(embeddingKey);
    h.llm.clearRequests();

    const events = await archiveChat(h, 'invoice');
    expect(events).toContainEqual(expect.objectContaining({ type: 'done', model: 'chat-model' }));
    expect(other.chatRequests()).toHaveLength(2);
    expect(other.chatRequests().every((req) => req.path === '/api/chat' && req.body?.model === 'chat-model')).toBe(true);
    const archiveMessages = other.chatRequests()[1].body?.messages as { role: string; content: string }[];
    expect(archiveMessages[0].content).toContain('Answer ONLY');
    expect(archiveMessages[0].content).toContain('Use brief tables.');
    expect(archiveMessages[0].content.indexOf('Answer ONLY')).toBeLessThan(archiveMessages[0].content.indexOf('Use brief tables.'));
    expect(h.llm.chatRequests()).toHaveLength(0);

    const documentEvents = [];
    for await (const event of documentChat(h.ctx, 1, 'Which amount?', [])) documentEvents.push(event);
    expect(documentEvents).toContainEqual(expect.objectContaining({ type: 'done', model: 'chat-model' }));
    const docMessages = other.chatRequests()[2].body?.messages as { role: string; content: string }[];
    expect(docMessages[0].content).toContain('Use brief tables.');
    expect(docMessages[0].content).toContain('Answer based on the document content');
    expect(h.llm.chatRequests()).toHaveLength(0);
    expect(h.llm.embeddingRequests()).toHaveLength(0);
    expect(other.embeddingRequests()).toHaveLength(0);
    expect(h.ctx.db.prepare('select provider, model from usage').all()).toEqual(Array(3).fill({ provider: 'ollama', model: 'chat-model' }));
    h.llm.reply('Synthetic processing');
    await h.ctx.llm().complete([{ role: 'user', content: 'Synthetic processing' }]);
    expect(h.llm.chatRequests()[0].body?.model).toBe('test-model');
    expect(other.chatRequests()).toHaveLength(3);
  });

  it('fails closed when the explicitly chosen provider is not configured', async () => {
    h = await createHarness({ config: { rag: { chatProvider: 'openai' }, ai: { openai: { apiKey: '' } } } });
    await expect(archiveChat(h, 'test')).rejects.toThrow('OpenAI API key is missing');
    expect(h.llm.chatRequests()).toHaveLength(0);
    expect(h.ctx.llm().provider).toBe('custom');
  });

  it('preflights the selected provider at the actual HTTP chat route', async () => {
    h = await createHarness({ config: { ai: { provider: 'openai', openai: { apiKey: '' } }, rag: { chatProvider: 'custom', queryExpansion: false } } });
    h.llm.reply('Synthetic HTTP answer');
    const valid = await h.inject({ method: 'POST', url: '/api/rag/chat', headers: h.apiKeyHeaders(), payload: { question: 'test' } });
    expect(valid.statusCode).toBe(200);
    expect(valid.body).toContain('"type":"done"');
    expect(h.llm.chatRequests()).toHaveLength(1);
    h.ctx.config.update({ rag: { chatProvider: 'openai' } });
    h.llm.clearRequests();
    const invalid = await h.inject({ method: 'POST', url: '/api/rag/chat', headers: h.apiKeyHeaders(), payload: { question: 'test' } });
    expect(invalid.statusCode).toBeGreaterThanOrEqual(400);
    expect(invalid.body).toContain('OpenAI API key is missing');
    expect(h.llm.chatRequests()).toHaveLength(0);
  });

  it('rejects conflicting deployment-qualified Azure URLs and builds a selected deployment on a resource endpoint', () => {
    const cfg = defaultConfig();
    cfg.rag.chatProvider = 'azure';
    cfg.rag.chatModel = 'chat-model';
    cfg.ai.azure.endpoint = 'https://azure.example/openai/deployments/processing-model';
    expect(() => effectiveChatAi(cfg)).toThrow('Azure resource endpoint');
    cfg.ai.azure.endpoint = 'https://azure.example';
    const ai = effectiveChatAi(cfg);
    expect(azureDeploymentUrl(ai.azure.endpoint, ai.azure.deployment)).toBe('https://azure.example/openai/deployments/chat-model');
    expect(cfg.ai.azure.deployment).not.toBe('chat-model');
  });

  it('uses a bounded excerpt for dense long nonempty documents rather than claiming no text', () => {
    const selected = selectRelevantContent('needle evidence. '.repeat(400), 'needle', 30);
    expect(selected.partial).toBe(true);
    expect(selected.text).toContain('needle');
    expect(selectRelevantContent('needle evidence. '.repeat(400), 'needle', 0).text).toBe('');
  });

  it('rejects a chat preference/context change before sending the pending query to a provider', async () => {
    h = await createHarness();
    const gen = h.rag.chat('test', []);
    let event = await gen.next();
    while (!event.done && !(event.value.type === 'status' && event.value.message.includes('Understanding'))) event = await gen.next();
    expect(event.done).toBe(false);
    h.ctx.config.update({ rag: { chatInstructions: 'New preference' } });
    await expect(gen.next()).rejects.toThrow('connection changed');
    expect(h.llm.chatRequests()).toHaveLength(0);
  });
});
