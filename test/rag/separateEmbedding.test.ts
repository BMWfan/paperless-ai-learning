import http from 'node:http';
import fs from 'node:fs';
import { type AddressInfo } from 'node:net';
import { afterEach, describe, expect, it } from 'vitest';
import { createRemoteEmbeddingClient, embeddingIndexBase } from '../../src/server/ai/factory.js';
import { configSchema, SECRET_MASK } from '../../src/server/config/schema.js';
import { ConfigStore, lenientParse } from '../../src/server/config/store.js';
import { createHarness, makeTempDir, type Harness } from '../helpers/appHarness.js';
import { MockLlm, mockEmbedding } from '../helpers/mockLlm.js';

const servers: MockLlm[] = [];
let harness: Harness | undefined;
afterEach(async () => {
  await harness?.close();
  harness = undefined;
  for (const server of servers.splice(0)) await server.close();
});

async function embeddingServer(): Promise<MockLlm> {
  const mock = await new MockLlm().start();
  servers.push(mock);
  return mock;
}

describe('separate embedding connection', () => {
  it('preserves legacy index identities and does not change chat settings', () => {
    const raw = { ai: { custom: { baseUrl: 'http://chat.test/v1', apiKey: 'chat-secret' } }, rag: { embeddingProvider: 'custom' } };
    const legacy = configSchema.parse(raw);
    expect(legacy.rag.embeddingSeparate).toBe(false);
    expect(embeddingIndexBase(legacy)).toBe('custom:text-embedding-3-small@http://chat.test/v1');
    const changed = configSchema.parse({ ...raw, rag: { ...raw.rag, embeddingSeparate: true, embeddingUrl: 'http://embed.test/v1/', embeddingApiKey: 'dedicated' } });
    expect(embeddingIndexBase(changed)).toMatch(/^separate:[a-f0-9]{64}$/);
    expect(embeddingIndexBase(changed)).not.toContain('embed.test');
    expect(changed.ai).toEqual(legacy.ai);
    expect(embeddingIndexBase(configSchema.parse({ rag: { embeddingProvider: 'openai' } }))).toBe('openai:text-embedding-3-small@');
    expect(embeddingIndexBase(configSchema.parse({ rag: { embeddingProvider: 'local', embeddingSeparate: true, embeddingUrl: 'http://embed.test/' } }))).toBe(embeddingIndexBase(configSchema.parse({ rag: { embeddingProvider: 'local' } })));
    const model = 'name@https://other.test/path';
    const a = configSchema.parse({ rag: { embeddingProvider: 'custom', embeddingSeparate: true, embeddingModel: model, embeddingUrl: 'https://embed.test' } });
    const b = configSchema.parse({ rag: { embeddingProvider: 'custom', embeddingSeparate: true, embeddingModel: 'name', embeddingUrl: 'https://other.test/path@https://embed.test' } });
    expect(embeddingIndexBase(a)).not.toBe(embeddingIndexBase(b));
  });

  it('rejects unsafe URLs and fails closed when an invalid stored URL is dropped', () => {
    for (const url of ['file:///tmp/x', 'https://user:pass@embed.test', 'http://embed.test/v1?key=x', 'http://embed.test/#secret', 'http://', 'https://embed.test\\x']) {
      expect(configSchema.safeParse({ rag: { embeddingSeparate: true, embeddingUrl: url } }).success, url).toBe(false);
    }
    const { config, dropped } = lenientParse({
      ai: { custom: { baseUrl: 'http://chat.test/v1', apiKey: 'chat-secret' } },
      rag: { embeddingProvider: 'custom', embeddingSeparate: true, embeddingUrl: 'file:///tmp/x' },
    });
    expect(dropped).toContain('rag.embeddingUrl');
    expect(() => createRemoteEmbeddingClient(config)).toThrow('Separate embedding server URL is missing');
  });

  it('masks dedicated secrets, preserves masked updates and supports environment overrides', () => {
    const dir = makeTempDir('embedding-config-');
    try {
      const store = ConfigStore.load(dir, {});
      store.update({ rag: { embeddingSeparate: true, embeddingUrl: 'https://embed.test/v1', embeddingApiKey: 'dedicated-secret' } });
      expect(store.redacted().rag.embeddingApiKey).toBe(SECRET_MASK);
      store.update({ rag: { embeddingApiKey: SECRET_MASK } });
      expect(store.current.rag.embeddingApiKey).toBe('dedicated-secret');
      const env = ConfigStore.load(dir, { RAG_EMBEDDING_SEPARATE: 'true', RAG_EMBEDDING_URL: 'https://other.test/v1/', RAG_EMBEDDING_API_KEY: 'env-key' });
      expect(env.current.rag.embeddingUrl).toBe('https://other.test/v1');
      expect(env.current.rag.embeddingApiKey).toBe('env-key');
      expect(env.redacted().rag.embeddingApiKey).toBe(SECRET_MASK);
      expect(env.lockedPaths['rag.embeddingApiKey']).toBe('RAG_EMBEDDING_API_KEY');
      const invalid = ConfigStore.load(dir, { RAG_EMBEDDING_SEPARATE: 'truu', RAG_EMBEDDING_URL: 'https://other.test/v1', RAG_EMBEDDING_API_KEY: 'env-key' });
      expect(invalid.current.rag.embeddingSeparate).toBe(true);
      expect(invalid.current.rag.embeddingUrl).toBe('');
      expect(invalid.current.rag.embeddingApiKey).toBe('');
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('uses the dedicated URL and credentials for each remote provider', async () => {
    const mock = await embeddingServer();
    const ai = { openai: { apiKey: 'chat-openai' }, custom: { baseUrl: 'http://chat.test/v1', apiKey: 'chat-custom' }, azure: { endpoint: 'https://chat.test', apiKey: 'chat-azure', apiVersion: '2024-10-21' }, ollama: { url: 'http://chat.test' } };
    for (const provider of ['openai', 'custom', 'azure', 'ollama'] as const) {
      const config = configSchema.parse({ ai, rag: { embeddingProvider: provider, embeddingModel: 'test-embeddings', embeddingSeparate: true, embeddingUrl: provider === 'azure' || provider === 'ollama' ? mock.url : mock.openaiUrl, embeddingApiKey: 'embedding-secret' } });
      mock.clearRequests();
      const vectors = await createRemoteEmbeddingClient(config)!.embed(['synthetic'], 'query');
      expect(vectors).toHaveLength(1);
      const [req] = mock.embeddingRequests();
      expect(req.path).toBe(provider === 'azure' ? '/openai/deployments/test-embeddings/embeddings' : provider === 'ollama' ? '/api/embed' : '/v1/embeddings');
      if (provider === 'azure') {
        expect(req.headers['api-key']).toBe('embedding-secret');
        expect(req.url).toContain('api-version=2024-10-21');
      } else {
        expect(req.headers.authorization).toBe('Bearer embedding-secret');
      }
    }
    const noKey = configSchema.parse({ ai, rag: { embeddingProvider: 'custom', embeddingSeparate: true, embeddingUrl: mock.openaiUrl } });
    mock.clearRequests();
    await createRemoteEmbeddingClient(noKey)!.embed(['synthetic'], 'query');
    expect(mock.embeddingRequests()[0].headers.authorization).toBeUndefined();
    for (const provider of ['azure', 'openai'] as const) {
      const missing = configSchema.parse({ ai, rag: { embeddingProvider: provider, embeddingSeparate: true, embeddingUrl: mock.url, embeddingModel: 'embed' } });
      expect(() => createRemoteEmbeddingClient(missing)).toThrow(/API key/);
    }
  });

  it('never follows a separate endpoint redirect or sends text or credentials to the target', async () => {
    const target = await embeddingServer();
    const origin = http.createServer((_req, res) => {
      res.writeHead(307, { Location: target.openaiUrl + '/embeddings' });
      res.end();
    });
    await new Promise<void>((resolve) => origin.listen(0, '127.0.0.1', resolve));
    try {
      const url = `http://127.0.0.1:${(origin.address() as AddressInfo).port}/v1`;
      const cfg = configSchema.parse({ rag: { embeddingProvider: 'custom', embeddingSeparate: true, embeddingUrl: url, embeddingApiKey: 'embedding-secret' } });
      await expect(createRemoteEmbeddingClient(cfg)!.embed(['synthetic'], 'query')).rejects.toThrow();
      expect(target.requests).toHaveLength(0);
    } finally {
      origin.closeAllConnections();
      await new Promise<void>((resolve) => origin.close(() => resolve()));
    }
  });

  it('discards reflected provider error bodies while retaining safe status information', async () => {
    const origin = http.createServer((_req, res) => {
      res.writeHead(401, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: { message: 'synthetic secret-key and private document text' } }));
    });
    await new Promise<void>((resolve) => origin.listen(0, '127.0.0.1', resolve));
    try {
      const url = `http://127.0.0.1:${(origin.address() as AddressInfo).port}/v1/private-path`;
      for (const provider of ['custom', 'ollama'] as const) {
        const cfg = configSchema.parse({ rag: { embeddingProvider: provider, embeddingSeparate: true, embeddingUrl: url, embeddingApiKey: 'secret-key' } });
        const err = await createRemoteEmbeddingClient(cfg)!.embed(['private document text'], 'query').catch((e: unknown) => e);
        expect(err).toMatchObject({ message: 'Separate embedding request failed with HTTP 401 (check the dedicated API key)', info: { status: 401 } });
        expect(String(err)).not.toMatch(/secret-key|private document text|private-path/);
      }
    } finally {
      origin.closeAllConnections();
      await new Promise<void>((resolve) => origin.close(() => resolve()));
    }
  });

  it('does not rank delayed endpoint-A vectors against the rebuilt endpoint-B index', async () => {
    let release!: () => void;
    let queryArrived!: () => void;
    const arrived = new Promise<void>((resolve) => { queryArrived = resolve; });
    const blocked = new Promise<void>((resolve) => { release = resolve; });
    const origin = http.createServer(async (req, res) => {
      const chunks: Buffer[] = [];
      for await (const chunk of req) chunks.push(Buffer.from(chunk));
      const body = JSON.parse(Buffer.concat(chunks).toString()) as { input: string[] };
      if (body.input.includes('delayed-query')) {
        queryArrived();
        await blocked;
      }
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ data: body.input.map((text, index) => ({ index, embedding: mockEmbedding(text) })) }));
    });
    await new Promise<void>((resolve) => origin.listen(0, '127.0.0.1', resolve));
    try {
      const firstUrl = `http://127.0.0.1:${(origin.address() as AddressInfo).port}/v1`;
      const second = await embeddingServer();
      harness = await createHarness({ embedding: 'custom', config: { rag: { embeddingSeparate: true, embeddingUrl: firstUrl } } });
      harness.paperless.addDocument({ title: 'Synthetic delayed-query invoice', content: 'Synthetic electricity invoice with delayed-query text.' });
      await harness.rag.sync();
      expect(harness.rag.status().embedded).toBeGreaterThan(0);
      const query = harness.rag.search('delayed-query');
      await arrived;
      harness.ctx.config.update({ rag: { embeddingUrl: second.openaiUrl } });
      await harness.rag.sync();
      expect(second.embeddingRequests().length).toBeGreaterThan(0);
      release();
      expect((await query).mode).toBe('keyword');
    } finally {
      release();
      origin.closeAllConnections();
      await new Promise<void>((resolve) => origin.close(() => resolve()));
    }
  });

  it('rotates a cached client without re-embedding, while a changed endpoint rebuilds vectors', async () => {
    const first = await embeddingServer();
    const second = await embeddingServer();
    harness = await createHarness({
      embedding: 'custom',
      config: { rag: { embeddingSeparate: true, embeddingUrl: first.openaiUrl, embeddingApiKey: 'first-key' } },
    });
    harness.paperless.addDocument({ title: 'Synthetic invoice', content: 'Invoice for synthetic electricity charges and the due date.' });
    await harness.rag.sync();
    const initial = harness.rag.status();
    expect(initial.embedded).toBeGreaterThan(0);
    expect(first.embeddingRequests().length).toBeGreaterThan(0);
    const key = harness.rag.embeddingSetup().key;
    expect(key).not.toContain('first-key');
    first.clearRequests();
    harness.ctx.config.update({ rag: { embeddingApiKey: 'rotated-key' } });
    expect(harness.rag.embeddingSetup().key).toBe(key);
    await harness.rag.sync();
    expect(harness.rag.status().embedded).toBe(initial.embedded);
    expect(first.embeddingRequests()).toHaveLength(0);
    await harness.rag.search('electricity');
    expect(first.embeddingRequests().length).toBeGreaterThan(0);
    expect(first.embeddingRequests()[0].headers.authorization).toBe('Bearer rotated-key');
    harness.ctx.config.update({ rag: { embeddingUrl: second.openaiUrl } });
    expect(harness.rag.embeddingSetup().key).not.toBe(key);
    await harness.rag.sync();
    expect(harness.rag.status().embedded).toBe(initial.embedded);
    expect(second.embeddingRequests().length).toBeGreaterThan(0);
    expect(second.embeddingRequests()[0].headers.authorization).toBe('Bearer rotated-key');
    expect(harness.llm.embeddingRequests()).toHaveLength(0);
  });
});
