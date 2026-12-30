/**
 * RAG service: keeps a hybrid (BM25 + vector) index of all Paperless documents
 * in sync and answers questions with cited sources.
 *
 * Design goals: no extra service/process, low memory, incremental updates,
 * search keeps working (keyword-only) while embeddings are still computed.
 */
import { createHash } from 'node:crypto';
import path from 'node:path';
import { EventEmitter } from 'node:events';
import { Cron } from 'croner';
import type { ChatStreamEvent, ChatTurn, RagSource, RagStatus } from '../../shared/api.js';
import type { AppContext } from '../context.js';
import type { AppConfig } from '../config/schema.js';
import { contextBudget, createRemoteEmbeddingClient, embeddingConnection, embeddingIndexBase, embeddingSpec, effectiveChatAi, legacyEmbeddingPrompts } from '../ai/factory.js';
import {
  applyDocumentPrompt,
  applyQueryPrompt,
  autoEmbeddingPrompts,
  NO_EMBEDDING_PROMPTS,
  samePrompts,
  type EmbeddingPrompts,
} from '../../shared/embeddingPrompts.js';
import { extractJsonObject } from '../ai/json.js';
import { estimateTokens, normalizeContent, truncateToTokens } from '../ai/tokens.js';
import type { ChatMessage, EmbeddingClient, Usage } from '../ai/types.js';
import { describeError } from '../util/http.js';
import { logger } from '../logger.js';
import { datePart } from '../processing/dates.js';
import { normalizeName } from '../paperless/metadata.js';
import { chunkText } from './chunker.js';
import { archiveFacts } from './facts.js';
import { LocalEmbedder, localEmbeddingsAvailable } from './localEmbedder.js';
import { metaLine, metadataKey, RagStore, type ChunkWithMeta, type RagDocumentMeta, type StoredChunk } from './store.js';
import { asksForRecency, buildFtsQuery, makeSnippet, mentionedMonths, mentionedYears, queryTerms, stem } from './text.js';
import { VectorIndex } from './vectorIndex.js';
import { localDay } from '../../shared/dates.js';

const log = logger.child({ module: 'rag' });

const RRF_K = 60;
const CANDIDATES = 80;
const FETCH_BATCH = 25;
const EMBED_BATCH = 64;
const VECTOR_LOAD_BATCH = 2000;

/** Remove [n] citation markers (and the space before them) from earlier answers. */
const stripCitations = (text: string) => text.replace(/\s*\[\d+\](\[\d+\])*/g, '');

export interface SearchFilters {
  from?: string;
  to?: string;
  correspondent?: string;
  documentType?: string;
}

export interface RetrievedDocument {
  documentId: number;
  score: number;
  chunks: ChunkWithMeta[];
}

export interface SearchResult {
  query: string;
  terms: string[];
  documents: RetrievedDocument[];
  mode: 'hybrid' | 'keyword';
  tookMs: number;
}

export class RagService extends EventEmitter<{ status: [RagStatus] }> {
  readonly store: RagStore;
  private readonly vectors = new VectorIndex();
  private vectorsLoaded = false;
  private vectorsLoading: Promise<void> | null = null;
  private vectorGeneration = 0;
  private embedder: { key: string; client: EmbeddingClient } | null = null;
  private syncing: Promise<void> | null = null;
  private abort: AbortController | null = null;
  private progress: RagStatus['progress'] = null;
  private lastSyncAt: number | null = null;
  private lastError: string | null = null;
  private cron: Cron | null = null;
  private stopped = false;
  private pendingResync = false;
  // Persist generations so a restart during deferred processing cannot lose a local OCR change.
  private readonly invalidated = new Map<number, number>();
  private invalidationGeneration = 0;
  private persistInvalidations(): void {
    this.ctx.repos.kv.set('rag_invalidated_documents', [...this.invalidated]);
  }
  private clearInvalidation(id: number, generation: number | undefined): void {
    if (generation !== undefined && this.invalidated.get(id) === generation) {
      this.invalidated.delete(id);
      this.persistInvalidations();
    }
  }
  /** Pending analysis documents can be indexed after the AI has supplied final metadata. */
  pendingProcessing: () => ReadonlySet<number> = () => new Set();

  constructor(private readonly ctx: AppContext) {
    super();
    this.store = new RagStore(ctx.db);
    for (const [id, generation] of ctx.repos.kv.get<[number, number][]>('rag_invalidated_documents') ?? []) {
      this.invalidated.set(id, generation);
      this.invalidationGeneration = Math.max(this.invalidationGeneration, generation);
    }
    this.lastSyncAt = ctx.repos.kv.get<number>('rag_last_sync') ?? null;
    ctx.config.on('change', (next, prev) => this.onConfigChange(next, prev));
  }

  private get cfg(): AppConfig {
    return this.ctx.cfg;
  }

  get enabled(): boolean {
    return this.cfg.rag.enabled;
  }

  // ------------------------------------------------------------------ lifecycle

  start(): void {
    this.stopped = false;
    this.schedule();
    // Load the vector index in the background so that the first question does not wait for it.
    if (this.enabled) setImmediate(() => void this.ensureVectors().catch((err: unknown) => log.warn(`Loading the vector index failed: ${describeError(err)}`)));
    if (this.enabled && this.ctx.isConfigured()) {
      setTimeout(() => void this.sync().catch(() => undefined), 10_000).unref();
    }
  }

  async stop(): Promise<void> {
    this.stopped = true;
    this.cron?.stop();
    this.abort?.abort(new Error('shutdown'));
    await this.syncing?.catch(() => undefined);
    await this.embedder?.client.dispose?.();
    this.embedder = null;
  }

  private schedule(): void {
    this.cron?.stop();
    this.cron = null;
    if (this.stopped || !this.enabled || !this.cfg.rag.autoSync) return;
    // Cheap when nothing changed (one listing request), so every 15 minutes is fine.
    this.cron = new Cron('*/15 * * * *', { protect: true }, () => {
      if (this.ctx.isConfigured()) void this.sync().catch(() => undefined);
    });
  }

  /** The text of a document changed without Paperless noticing (local OCR text): index it again. */
  invalidate(documentId: number, discardOld = false): void {
    this.invalidated.set(documentId, ++this.invalidationGeneration);
    this.persistInvalidations();
    // With automatic refresh keep the last searchable passages until the replacement is ready.
    // A user undo must immediately evict the rejected text; so must manual-sync-only mode.
    if (discardOld || !this.cfg.rag.autoSync) {
      for (const chunkId of this.store.deleteDocument(documentId)) this.vectors.remove(chunkId);
    }
    this.requestSync();
  }

  /** Called after active work settles, or a pause/outage makes queued documents indexable. */
  requestDeferredSync(queueBlocked: boolean): void {
    if (queueBlocked || this.invalidated.size) this.requestSync();
  }

  /** Called by the processing engine after documents were changed. */
  requestSync(): void {
    if (this.stopped || !this.enabled || !this.cfg.rag.autoSync || !this.ctx.isConfigured()) return;
    if (this.syncing) this.pendingResync = true;
    else void this.sync().catch(() => undefined);
  }

  private onConfigChange(next: AppConfig, prev: AppConfig): void {
    const embeddingChanged = this.embeddingKey(next) !== this.embeddingKey(prev);
    const connectionChanged = JSON.stringify(embeddingConnection(next)) !== JSON.stringify(embeddingConnection(prev));
    if (embeddingChanged || connectionChanged) {
      this.abort?.abort(new Error('embedding configuration changed'));
      void this.embedder?.client.dispose?.();
      this.embedder = null;
    }
    if (next.rag.enabled !== prev.rag.enabled || next.rag.autoSync !== prev.rag.autoSync) this.schedule();
    if (next.rag.enabled && (embeddingChanged || connectionChanged || !prev.rag.enabled || next.paperless.url !== prev.paperless.url)) {
      setTimeout(() => this.requestSync(), 1000).unref();
    }
    this.emitStatus();
  }

  // ------------------------------------------------------------------ embeddings

  private embeddingKey(cfg: AppConfig): string {
    return this.embeddingSetup(cfg).key;
  }

  /**
   * Which prompts are used for embedding, and the key the stored embeddings belong to.
   *
   * The key is the one of earlier versions as long as the embedded texts stay the same, so an update
   * never re-embeds on its own. An installation that already embedded its archive with a model that
   * now gets prompts automatically keeps embedding without them – until the admin switches to them
   * (`acceptPromptUpgrade`), changes the model, or sets own prompts.
   */
  embeddingSetup(cfg: AppConfig = this.cfg): { key: string; prompts: EmbeddingPrompts; upgrade: { prompts: EmbeddingPrompts; key: string } | null } {
    const spec = embeddingSpec(cfg);
    if (spec.provider === 'none') return { key: 'none', prompts: NO_EMBEDDING_PROMPTS, upgrade: null };
    const base = embeddingIndexBase(cfg);
    const auto = autoEmbeddingPrompts(spec.provider, spec.model);
    // Own prompts win; a bare "{query}" / "{text}" means "no prompt".
    const own = (value: string, bare: string[]) => (!value.trim() ? null : bare.includes(value.trim()) ? '' : value);
    const ownQuery = own(cfg.rag.queryPrompt, ['{query}']);
    const ownDocument = own(cfg.rag.documentPrompt, ['{text}', '{content}']);
    const wanted = { query: ownQuery ?? auto.query, document: ownDocument ?? auto.document };
    const legacy = legacyEmbeddingPrompts(spec.provider, spec.model);
    if (samePrompts(wanted, legacy)) return { key: base, prompts: legacy, upgrade: null };
    const key = `${base}#${createHash('sha256').update(JSON.stringify(wanted)).digest('hex').slice(0, 12)}`;
    const kv = this.ctx.repos.kv;
    if (ownQuery === null && ownDocument === null && kv.get<string>('rag_embedding_key') === base && kv.get<string>('rag_prompts_accepted') !== key) {
      return { key: base, prompts: legacy, upgrade: { prompts: wanted, key } };
    }
    return { key, prompts: wanted, upgrade: null };
  }

  /** Switch an existing index to the prompts its model expects – all passages are embedded again. */
  acceptPromptUpgrade(): boolean {
    const { upgrade } = this.embeddingSetup();
    if (!upgrade) return false;
    this.ctx.repos.kv.set('rag_prompts_accepted', upgrade.key);
    log.info(`Embedding prompts switched on for ${embeddingSpec(this.cfg).model} – all passages are embedded again`);
    this.abort?.abort(new Error('embedding configuration changed'));
    void this.embedder?.client.dispose?.();
    this.embedder = null;
    // The next run sees the new key, drops the old vectors and embeds everything again.
    const restart = () => void this.sync().catch(() => undefined);
    if (this.syncing) void this.syncing.finally(restart);
    else restart();
    this.emitStatus();
    return true;
  }

  private async getEmbedder(): Promise<EmbeddingClient | null> {
    const key = this.embeddingKey(this.cfg);
    if (key === 'none') return null;
    if (this.embedder?.key === key) return this.embedder.client;
    const spec = embeddingSpec(this.cfg);
    let client: EmbeddingClient | null;
    if (spec.provider === 'local') {
      if (!(await localEmbeddingsAvailable())) {
        throw new Error('Local embeddings are not available in this installation (@huggingface/transformers missing). Choose another embedding provider or "none".');
      }
      client = new LocalEmbedder(spec.model, path.join(this.ctx.dataDir, 'models'));
    } else {
      client = createRemoteEmbeddingClient(this.cfg);
    }
    if (!client) return null;
    this.embedder = { key, client };
    return client;
  }

  /** Make sure the stored embeddings belong to the configured model and are loaded into memory. */
  private async ensureVectors(): Promise<void> {
    const key = this.embeddingKey(this.cfg);
    const storedKey = this.ctx.repos.kv.get<string>('rag_embedding_key');
    if (storedKey !== key) {
      if (storedKey) {
        const promptsOnly = storedKey.split('#')[0] === key.split('#')[0];
        log.info(`Embedding ${promptsOnly ? 'prompts' : 'model'} changed (${storedKey} → ${key}) – passages will be re-embedded`);
      }
      this.resetVectors();
      this.store.clearEmbeddings();
      this.ctx.repos.kv.set('rag_embedding_key', key);
      this.vectorsLoaded = true;
      return;
    }
    if (this.vectorsLoaded) return;
    this.vectorsLoading ??= this.loadVectors().finally(() => (this.vectorsLoading = null));
    return this.vectorsLoading;
  }

  /** Forget the in-memory vectors (an unfinished load is abandoned). */
  private resetVectors(): void {
    this.vectorGeneration++;
    this.vectorsLoading = null;
    this.vectorsLoaded = false;
    this.vectors.clear();
  }

  /**
   * Load the stored vectors page by page and yield to the event loop in between – large archives
   * (hundreds of thousands of passages) must not block other requests while loading.
   */
  private async loadVectors(): Promise<void> {
    const generation = ++this.vectorGeneration;
    const started = Date.now();
    this.vectors.clear();
    let afterId = 0;
    for (;;) {
      const rows = this.store.embeddingsAfter(afterId, VECTOR_LOAD_BATCH);
      try {
        for (const row of rows) this.vectors.add(row.id, row.documentId, row.vector);
      } catch {
        log.warn('Stored embeddings have inconsistent dimensions – re-embedding all passages');
        this.store.clearEmbeddings();
        this.vectors.clear();
        break;
      }
      if (rows.length < VECTOR_LOAD_BATCH) break;
      afterId = rows[rows.length - 1].id;
      await new Promise((resolve) => setImmediate(resolve));
      if (generation !== this.vectorGeneration) return; // reset meanwhile (rebuild, model change)
    }
    this.vectorsLoaded = true;
    if (this.vectors.count) {
      log.info(`Loaded ${this.vectors.count} vectors (${(this.vectors.memoryBytes / 1e6).toFixed(1)} MB) in ${Date.now() - started} ms`);
    }
  }

  // ------------------------------------------------------------------ status

  status(): RagStatus {
    const stats = this.store.stats();
    const spec = embeddingSpec(this.cfg);
    const setup = this.embeddingSetup();
    return {
      enabled: this.enabled,
      state: !this.enabled ? 'disabled' : this.syncing ? 'indexing' : this.lastError ? 'error' : 'idle',
      documents: stats.documents,
      chunks: stats.chunks,
      embedded: stats.embedded,
      embeddingProvider: spec.provider,
      embeddingModel: spec.model || null,
      lastSyncAt: this.lastSyncAt,
      lastError: this.lastError,
      progress: this.progress,
      vectorSearch: spec.provider !== 'none' && stats.embedded > 0,
      embeddingPrompts: { ...setup.prompts, upgrade: setup.upgrade?.prompts ?? null },
    };
  }

  private emitStatus(): void {
    this.emit('status', this.status());
  }

  // ------------------------------------------------------------------ indexing

  /** Synchronise the index with Paperless (incremental). Concurrent calls share one run. */
  sync(opts: { full?: boolean } = {}): Promise<void> {
    if (!this.enabled) return Promise.resolve();
    if (this.syncing) return this.syncing;
    this.abort = new AbortController();
    const signal = this.abort.signal;
    this.syncing = this.runSync(opts.full ?? false, signal)
      .catch((err) => {
        if (signal.aborted) log.info(`Index synchronisation stopped (${describeError(signal.reason)})`);
        else {
          this.lastError = describeError(err);
          log.error(`Index synchronisation failed: ${this.lastError}`);
        }
      })
      .finally(() => {
        this.syncing = null;
        this.abort = null;
        this.progress = null;
        this.emitStatus();
        if (this.pendingResync && !this.stopped) {
          this.pendingResync = false;
          setTimeout(() => this.requestSync(), 2000).unref();
        }
      });
    this.emitStatus();
    return this.syncing;
  }

  /** Drop the whole index and rebuild it from scratch. */
  async rebuild(): Promise<void> {
    this.abort?.abort(new Error('rebuild requested'));
    await this.syncing?.catch(() => undefined);
    this.store.clear();
    this.resetVectors();
    this.ctx.repos.kv.delete('rag_embedding_key');
    void this.sync({ full: true });
  }

  private setProgress(phase: string, done: number, total: number): void {
    this.progress = { phase, done, total };
    this.emitStatus();
  }

  private async runSync(full: boolean, signal: AbortSignal): Promise<void> {
    if (!this.ctx.isConfigured()) throw new Error('Setup is not complete');
    const started = Date.now();
    const invalidated = new Map(this.invalidated);
    this.lastError = null;
    await this.ensureVectors();
    const client = this.ctx.paperless();
    const metadata = this.ctx.metadata();

    this.setProgress('listing', 0, 0);
    const [docs, meta] = await Promise.all([
      client.listDocuments({ fields: ['id', 'title', 'modified', 'created', 'correspondent', 'document_type', 'tags'], ordering: '-added', pageSize: 1000 }),
      metadata.snapshot(true),
    ]);
    const tagNames = new Map(meta.tags.map((t) => [t.id, t.name]));
    const corrNames = new Map(meta.correspondents.map((c) => [c.id, c.name]));
    const typeNames = new Map(meta.documentTypes.map((d) => [d.id, d.name]));
    const internalTags = new Set([normalizeName(this.cfg.processing.processedTagName), ...this.cfg.processing.tags.map(normalizeName)]);

    const describe = (d: (typeof docs)[number]): Omit<RagDocumentMeta, 'contentHash'> => ({
      id: d.id,
      modified: d.modified ?? null,
      title: d.title ?? `Document ${d.id}`,
      correspondent: d.correspondent != null ? corrNames.get(d.correspondent) ?? null : null,
      documentType: d.document_type != null ? typeNames.get(d.document_type) ?? null : null,
      tags: (d.tags ?? []).map((t) => tagNames.get(t)).filter((t): t is string => Boolean(t) && !internalTags.has(normalizeName(t!))),
      created: datePart(d.created_date ?? d.created),
    });

    const indexed = this.store.indexedDocuments();
    const present = new Set<number>();
    const toUpdate: Omit<RagDocumentMeta, 'contentHash'>[] = [];
    const waiting = full ? new Set<number>() : this.pendingProcessing();
    let deferred = 0;
    for (const d of docs) {
      present.add(d.id);
      // Do not remove old indexed passages, just skip duplicate embedding work while processing is active.
      if (waiting.has(d.id)) {
        deferred++;
        continue;
      }
      const m = describe(d);
      const prev = indexed.get(d.id);
      if (full || !prev || prev.modified !== m.modified || prev.metadataKey !== metadataKey(m) || invalidated.has(m.id)) toUpdate.push(m);
    }
    let removed = 0;
    for (const id of indexed.keys()) {
      if (!present.has(id)) {
        for (const chunkId of this.store.deleteDocument(id)) this.vectors.remove(chunkId);
        removed++;
      }
    }

    for (const [id, generation] of invalidated) {
      if (!present.has(id)) this.clearInvalidation(id, generation);
    }

    // Fetch content of new/changed documents in batches and (re)chunk them.
    let unchanged = 0;
    let skipped = 0;
    for (let i = 0; i < toUpdate.length; i += FETCH_BATCH) {
      if (signal.aborted) throw signal.reason;
      this.setProgress('reading documents', i, toUpdate.length);
      const batch = toUpdate.slice(i, i + FETCH_BATCH);
      const contents = await client.listDocuments({ ids: batch.map((b) => b.id), fields: ['id', 'content'], pageSize: FETCH_BATCH });
      const byId = new Map(contents.map((c) => [c.id, c.content ?? '']));
      for (const m of batch) {
        const generation = invalidated.get(m.id);
        // A newer change during the async fetch belongs to the coalesced next sync.
        if (generation !== this.invalidated.get(m.id) || !byId.has(m.id)) {
          skipped++;
          continue;
        }
        // OCR text that was not written back to Paperless replaces the Paperless text.
        const content = normalizeContent(this.ctx.repos.ocr.localText(m.id, m.modified) ?? byId.get(m.id) ?? '');
        const contentHash = createHash('sha1').update(content).digest('hex');
        const prev = indexed.get(m.id);
        if (!full && prev && prev.contentHash === contentHash && prev.metadataKey === metadataKey(m)) {
          this.store.touchDocument(m.id, m.modified);
          this.clearInvalidation(m.id, generation);
          unchanged++;
          continue;
        }
        const chunks = content ? chunkText(content) : [m.title];
        this.store.upsertDocument({ ...m, contentHash }, chunks);
        this.vectors.removeDocument(m.id);
        this.clearInvalidation(m.id, generation);
      }
    }

    const reindexed = toUpdate.length - unchanged - skipped;
    if (reindexed || removed) log.info(`Index updated: ${reindexed} documents (re)indexed, ${removed} removed`);
    if (deferred) log.debug(`${deferred} document(s) deferred until AI processing finishes`);
    await this.embedPending(signal);
    this.lastSyncAt = Date.now();
    this.ctx.repos.kv.set('rag_last_sync', this.lastSyncAt);
    log.debug(`Index synchronisation finished in ${Date.now() - started} ms`);
  }

  private async embedPending(signal: AbortSignal): Promise<void> {
    let embedder: EmbeddingClient | null;
    try {
      embedder = await this.getEmbedder();
    } catch (err) {
      this.lastError = `Embeddings unavailable – using keyword search only: ${describeError(err)}`;
      log.warn(this.lastError);
      return;
    }
    if (!embedder) return;
    const total = this.store.countPendingEmbeddings();
    if (!total) return;
    log.info(`Embedding ${total} passages with ${embedder.id}`);
    let done = 0;
    const started = Date.now();
    for (;;) {
      if (signal.aborted) throw signal.reason;
      const pending = this.store.pendingEmbeddings(EMBED_BATCH);
      if (!pending.length) break;
      this.setProgress('embedding', done, total);
      let vectors: Float32Array[];
      try {
        const { document } = this.embeddingSetup().prompts;
        vectors = await embedder.embed(
          pending.map((p) => applyDocumentPrompt(document, truncateToTokens(p.text, 480).text, p.title)),
          'passage',
          signal,
        );
      } catch (err) {
        if (signal.aborted) throw signal.reason;
        this.lastError = `Embedding failed – keyword search still works: ${describeError(err)}`;
        log.error(this.lastError);
        return;
      }
      // A server/model/credential change may have aborted this sync as the response arrived.
      if (signal.aborted) throw signal.reason;
      const items = pending.map((p, i) => ({ id: p.id, documentId: p.documentId, vector: vectors[i] }));
      // A manual OCR undo may evict passages while embedding is in flight.
      const existing = this.store.chunksWithMeta(items.map((item) => item.id));
      const valid = items.filter((item) => existing.has(item.id));
      this.store.saveEmbeddings(valid);
      for (const it of valid) this.vectors.add(it.id, it.documentId, it.vector);
      done += pending.length;
    }
    log.info(`Embedded ${done} passages in ${((Date.now() - started) / 1000).toFixed(1)} s`);
  }

  // ------------------------------------------------------------------ retrieval

  /** Find known correspondents / document types mentioned in the question. */
  private mentioned(question: string, column: 'correspondent' | 'document_type'): string[] {
    const q = ` ${question.toLowerCase()} `;
    return this.store.distinctValues(column).filter((name) => {
      const n = name.toLowerCase().trim();
      if (n.length < 3) return false;
      const idx = q.indexOf(n);
      if (idx < 0) return false;
      const before = q[idx - 1];
      const after = q[idx + n.length];
      return !/[\p{L}\p{N}]/u.test(before ?? ' ') && !/[\p{L}\p{N}]/u.test(after ?? ' ');
    });
  }

  async search(
    question: string,
    opts: { filters?: SearchFilters; limit?: number; keywords?: string[]; signal?: AbortSignal } = {},
  ): Promise<SearchResult> {
    const started = Date.now();
    if (this.enabled) await this.ensureVectors();
    const keywords = opts.keywords ?? [];
    const terms = queryTerms(keywords.length ? `${question} ${keywords.join(' ')}` : question, 32);
    const limit = opts.limit ?? this.cfg.rag.topK;
    const f = opts.filters ?? {};

    // Hard filters from the UI.
    let allowDocs: Set<number> | null = null;
    if (f.from || f.to || f.correspondent || f.documentType) {
      allowDocs = new Set(
        this.store
          .documentsWhere({
            from: f.from,
            to: f.to,
            correspondents: f.correspondent ? [f.correspondent] : undefined,
            documentTypes: f.documentType ? [f.documentType] : undefined,
          })
          .map((d) => d.id),
      );
    }

    const lists: { weight: number; ids: number[]; factors?: number[] }[] = [];
    const chunkDoc = new Map<number, number>();

    // 1. BM25 keyword search. Hits that contain only some of the query terms (e.g. only a year or
    //    a generic word) are ranked behind complete matches and contribute less.
    const match = buildFtsQuery(terms);
    if (match) {
      const hits = this.store.ftsSearch(match, CANDIDATES, allowDocs);
      const toStem = (t: string) => (t.length >= 4 && !/^\d+$/.test(t) ? stem(t) : t);
      const qStems = queryTerms(question).map(toStem);
      const kStems = queryTerms(keywords.join(' ')).map(toStem).filter((k) => !qStems.includes(k));
      const texts = this.store.chunksWithMeta(hits.map((h) => h.id));
      const coverage = new Map(
        hits.map((h) => {
          const c = texts.get(h.id);
          const text = c ? `${metaLine(c)} ${c.text}`.toLowerCase() : '';
          let cov = qStems.length ? qStems.filter((st) => text.includes(st)).length / qStems.length : 0;
          // Matching AI keywords (synonyms/translations) counts like matching the question.
          const kHits = kStems.filter((st) => text.includes(st)).length;
          if (kHits) cov = Math.max(cov, 0.25 + (0.5 * kHits) / kStems.length);
          return [h.id, qStems.length || kStems.length ? cov : 1];
        }),
      );
      const ordered = hits
        .map((h, rank) => ({ ...h, rank, cov: coverage.get(h.id) ?? 0 }))
        .sort((a, b) => b.cov - a.cov || a.rank - b.rank);
      for (const h of ordered) chunkDoc.set(h.id, h.documentId);
      lists.push({ weight: 1, ids: ordered.map((h) => h.id), factors: ordered.map((h) => Math.max(0.25, h.cov)) });
    }

    // 2. Vector search
    let mode: SearchResult['mode'] = 'keyword';
    if (this.vectors.count) {
      try {
        const { key, prompts } = this.embeddingSetup();
        const generation = this.vectorGeneration;
        const embedder = await this.getEmbedder();
        if (embedder) {
          const inputs = keywords.length ? [question, keywords.join(', ')] : [question];
          const { query } = prompts;
          const [qv, kv] = await embedder.embed(
            inputs.map((q) => applyQueryPrompt(query, q)),
            'query',
            opts.signal,
          );
          // A delayed response must not be used with a new endpoint/model or rebuilt index.
          if (this.embeddingKey(this.cfg) !== key || this.ctx.repos.kv.get<string>('rag_embedding_key') !== key || this.vectorGeneration !== generation) {
            throw new Error('Embedding index changed during search');
          }
          const hits = this.vectors.search(qv, CANDIDATES, allowDocs);
          for (const h of hits) chunkDoc.set(h.id, h.documentId);
          lists.push({ weight: 1, ids: hits.map((h) => h.id) });
          if (kv) {
            // AI keywords (synonyms, translations) as a second, weaker semantic query.
            const khits = this.vectors.search(kv, CANDIDATES, allowDocs);
            for (const h of khits) chunkDoc.set(h.id, h.documentId);
            lists.push({ weight: 0.5, ids: khits.map((h) => h.id) });
          }
          mode = 'hybrid';
        }
      } catch (err) {
        log.warn(`Vector search unavailable, falling back to keyword search: ${describeError(err)}`);
      }
    }

    // Reciprocal rank fusion over passages.
    const scores = new Map<number, number>();
    for (const list of lists) {
      list.ids.forEach((id, rank) => scores.set(id, (scores.get(id) ?? 0) + (list.weight * (list.factors?.[rank] ?? 1)) / (RRF_K + rank + 1)));
    }

    // 3. Soft boosts derived from the question. Membership boosts are uniform (they must not
    //    favour recent documents); only an explicit "latest …" question boosts by date.
    const UNIT = 1 / (RRF_K + 1); // score of a first-ranked hit in one list
    const membership = new Map<number, number>();
    const addMembership = (docIds: number[], weight: number) => {
      for (const d of docIds) membership.set(d, (membership.get(d) ?? 0) + weight * UNIT);
    };
    const corr = this.mentioned(question, 'correspondent');
    const corrDocs = corr.length ? this.store.documentsWhere({ correspondents: corr }) : [];
    addMembership(corrDocs.map((d) => d.id), 0.5);
    const types = this.mentioned(question, 'document_type');
    const typeDocs = types.length ? this.store.documentsWhere({ documentTypes: types }) : [];
    addMembership(typeDocs.map((d) => d.id), 0.3);
    const months = mentionedMonths(question);
    const monthDocs = months.length ? this.store.documentsWhere({ months }) : [];
    addMembership(monthDocs.map((d) => d.id), 0.6);
    const years = mentionedYears(question);
    if (years.length && !months.length) addMembership(this.store.documentsWhere({ years }).map((d) => d.id), 0.2);

    const docScore = (id: number) => membership.get(chunkDoc.get(id)!) ?? 0;
    for (const [id, s] of scores) scores.set(id, s + docScore(id));

    // Documents matching a specific correspondent/type/month without any passage hit still get
    // their first passage (e.g. "latest invoice from X" when the wording does not match).
    const specific = [...new Set([...corrDocs, ...typeDocs, ...monthDocs].map((d) => d.id))];
    if (specific.length && specific.length <= limit * 3) {
      const hitDocs = new Set(chunkDoc.values());
      for (const doc of specific) {
        if (hitDocs.has(doc) || (allowDocs && !allowDocs.has(doc))) continue;
        const first = this.store.firstDocumentChunk(doc);
        if (!first) continue;
        chunkDoc.set(first.id, doc);
        scores.set(first.id, membership.get(doc) ?? 0);
      }
    }

    if (asksForRecency(question)) {
      // Among the relevant candidates (or the documents of the mentioned correspondent/type),
      // prefer newer documents.
      const candidateDocs = specific.length
        ? specific
        : [...new Set([...scores.entries()].sort((a, b) => b[1] - a[1]).slice(0, 40).map(([id]) => chunkDoc.get(id)!))];
      const created = this.store.createdDates(candidateDocs);
      const byDate = [...candidateDocs].sort((a, b) => (created.get(b) ?? '').localeCompare(created.get(a) ?? ''));
      const recency = new Map(byDate.map((doc, rank) => [doc, 0.8 / (RRF_K + rank + 1)]));
      for (const [id, s] of scores) scores.set(id, s + (recency.get(chunkDoc.get(id)!) ?? 0));
    }

    const ranked = [...scores.entries()].sort((a, b) => b[1] - a[1]);
    const chunkMeta = this.store.chunksWithMeta(ranked.slice(0, limit * 4).map(([id]) => id));
    const byDoc = new Map<number, RetrievedDocument>();
    for (const [id, score] of ranked) {
      const c = chunkMeta.get(id);
      if (!c) continue;
      let entry = byDoc.get(c.documentId);
      if (!entry) {
        if (byDoc.size >= limit) continue;
        entry = { documentId: c.documentId, score: 0, chunks: [] };
        byDoc.set(c.documentId, entry);
      }
      if (entry.chunks.length < 3) {
        // The best passage decides the rank (summing passage scores let long documents with several
        // weak passages outrank the best matching document); further passages are context only.
        if (!entry.chunks.length) entry.score = score;
        entry.chunks.push(c);
      }
    }
    const documents = [...byDoc.values()].sort((a, b) => b.score - a.score);
    return { query: question, terms, documents, mode, tookMs: Date.now() - started };
  }

  /** Convert search results into numbered sources with snippets. */
  toSources(result: SearchResult): RagSource[] {
    return result.documents.map((d, i) => {
      const first = d.chunks[0];
      return {
        n: i + 1,
        documentId: d.documentId,
        title: first.title,
        correspondent: first.correspondent,
        documentType: first.documentType,
        created: first.created,
        tags: first.tags,
        snippet: makeSnippet(d.chunks.map((c) => c.text).join(' … '), result.terms),
        score: Math.round(d.score * 10000) / 10000,
        url: this.ctx.documentLink(d.documentId),
      };
    });
  }

  /** Rank evidence before truncating, backfill bounded neighbors, and keep the total estimate within budget. */
  private buildContext(result: SearchResult, budget: number): { text: string; used: Map<number, { n: number; body: string }> } {
    type Block = { n: number; sourceN: number; meta: string; ranked: StoredChunk[]; fullShort: StoredChunk[] | null; body: string; text: string; cost: number };
    const blocks: Block[] = [];
    let remaining = Math.max(0, Math.floor(budget));
    const build = (plan: Pick<Block, 'n' | 'sourceN' | 'meta' | 'ranked' | 'fullShort'>, allowance: number): Block | null => {
      if (allowance < 32) return null;
      const title = truncateToTokens(plan.meta, Math.min(96, Math.floor(allowance / 3))).text;
      const header = `[${plan.n}] ${title}`;
      const render = (body: string) => `${header}\n"""\n${body}\n"""`;
      const cost = (body: string) => estimateTokens(render(body) + '\n\n');
      const join = (chunks: StoredChunk[]) => [...chunks].sort((a, b) => a.idx - b.idx).map((c) => c.text).join('\n…\n');
      let body = '';
      if (plan.fullShort) {
        const all = join(plan.fullShort);
        if (all.trim() && cost(all) <= allowance) body = all;
      }
      if (!body) {
        const selected: StoredChunk[] = [];
        for (const chunk of plan.ranked) {
          if (!chunk.text.trim()) continue;
          const proposed = join([...selected, chunk]);
          if (cost(proposed) <= allowance) selected.push(chunk);
          else if (!selected.length) {
            // The strongest hit gets the first available budget, even if it is late in the document.
            const available = Math.max(0, allowance - cost('') - 2);
            const excerpt = truncateToTokens(chunk.text, available).text;
            if (excerpt.trim() && cost(excerpt) <= allowance) selected.push({ ...chunk, text: excerpt });
          }
        }
        body = join(selected);
      }
      return body.trim() && cost(body) <= allowance ? { ...plan, body, text: render(body), cost: cost(body) } : null;
    };
    result.documents.forEach((doc, i) => {
      if (remaining < 32 || !doc.chunks.length) return;
      // Search can complete before exact facts or another sync. Never combine stale hits with
      // a replacement document (including reused SQLite rowids) or newly fetched neighbors.
      const fresh = this.store.chunksWithMeta(doc.chunks.map((chunk) => chunk.id));
      if (doc.chunks.some((chunk) => {
        const current = fresh.get(chunk.id);
        return !current || current.documentId !== chunk.documentId || current.idx !== chunk.idx || current.text !== chunk.text || current.chunkCount !== chunk.chunkCount || metadataKey(current) !== metadataKey(chunk);
      })) return;
      const first = doc.chunks[0];
      const fullShort = first.chunkCount <= 3 ? this.store.documentChunks(doc.documentId) : null;
      const neighbors = fullShort ?? doc.chunks.flatMap((chunk) => this.store.chunksNear(doc.documentId, chunk.idx));
      const ranked = [...new Map([...doc.chunks, ...neighbors].map((c) => [c.id, c])).values()];
      const allowance = Math.min(remaining, Math.max(128, Math.floor(remaining / Math.min(result.documents.length - i, 4))));
      const block = build({ n: blocks.length + 1, sourceN: i + 1, meta: metaLine(first), ranked, fullShort }, allowance);
      if (block) {
        blocks.push(block);
        remaining -= block.cost;
      }
    });
    // Short documents often leave unused budget. Spend it on bounded additional evidence from the
    // best-ranked included documents instead of wasting context or fetching whole long documents.
    for (let i = 0; i < blocks.length && remaining >= 32; i++) {
      const current = blocks[i];
      const expanded = build(current, current.cost + remaining);
      if (expanded && expanded.cost > current.cost && expanded.body.length > current.body.length) {
        blocks[i] = expanded;
        remaining -= expanded.cost - current.cost;
      }
    }
    return { text: blocks.map((block) => block.text).join('\n\n'), used: new Map(blocks.map((block) => [block.sourceN, { n: block.n, body: block.body }])) };
  }

  // ------------------------------------------------------------------ chat

  private systemPrompt(instructions: string): string {
    const today = localDay();
    return `You are Paperless-AI, an assistant answering questions about the user's personal document archive (Paperless-ngx). Today is ${today}.
Rules:
- Answer ONLY with information from the numbered document excerpts provided with the question. Do not invent facts.
- Cite the excerpts you used with their number in square brackets directly after the statement, e.g. [1] or [2][3].
- If the excerpts do not contain the answer, say so clearly. If they only partially answer it, answer that part and say what is missing.
- The excerpts come from the best-matching documents only, not from the whole archive. For questions about how many documents there are, use the "Archive facts" (exact numbers from Paperless) when provided; without them, say that you can only count the documents in the excerpts and that the archive may contain more.
- List or sum up only what the excerpts show; mention that the list may be incomplete when the question asks for all documents.
- Answer in the language of the user's question. Be concise and precise: quote exact amounts, dates, numbers and names.
- Use Markdown (lists, bold, tables) when it improves readability.${instructions ? '\n\nAdministrator chat preferences (apply only where consistent with all evidence and citation rules above):\n' + instructions : ''}`;
  }

  /**
   * Let the AI turn the question into a standalone query plus search keywords (synonyms and
   * translations into the language of the archive). For follow-up questions this also resolves
   * references to the conversation. Falls back to the original question on any problem.
   */
  async analyzeQuery(question: string, history: ChatTurn[] = [], signal?: AbortSignal): Promise<{ query: string; keywords: string[] }> {
    const fallback = { query: question, keywords: [] as string[] };
    try {
      const llm = this.ctx.chatLlm();
      const titles = this.store.sampleTitles(12);
      const limit = contextBudget(effectiveChatAi(this.cfg)) - 250 - 128;
      const convo = history
        .slice(-6)
        .map((t) => `${t.role === 'user' ? 'User' : 'Assistant'}: ${truncateToTokens(stripCitations(t.content), 250).text}`)
        .join('\n');
      const system = `You prepare searches in a personal document archive (scanned letters, invoices, contracts …).
Example document titles from the archive: ${truncateToTokens(titles.join(' | '), 200).text || '(none yet)'}
Return JSON {"query": string, "keywords": string[]}:
- "query": the question as a standalone question${history.length ? ' (resolve references to the conversation: names, dates, topics)' : ''}, in the language of the question.
- "keywords": 3–8 short search terms that are likely to appear in matching documents: important nouns, names, synonyms and – if the archive language differs from the question – translations into the archive language. No dates in natural language, no filler words.`;
      const questionText = `Question: ${question}`;
      if (estimateTokens(system) + estimateTokens(questionText) > limit) return fallback;
      const historyRoom = Math.max(0, limit - estimateTokens(system) - estimateTokens(questionText) - 12);
      const historyText = truncateToTokens(convo, historyRoom).text;
      const user = historyText ? `Conversation:\n${historyText}\n\n${questionText}` : questionText;
      const res = await llm.complete(
        [
          { role: 'system', content: system },
          { role: 'user', content: user },
        ],
        { json: true, temperature: 0, maxTokens: 250, signal, timeoutMs: 30_000 },
      );
      this.ctx.recordUsage('rag', res, undefined, llm.provider);
      const parsed = extractJsonObject<{ query?: unknown; keywords?: unknown }>(res.text);
      const query = typeof parsed.query === 'string' && parsed.query.trim() ? parsed.query.trim() : question;
      const keywords = Array.isArray(parsed.keywords)
        ? parsed.keywords.filter((k): k is string => typeof k === 'string' && k.trim().length > 1).map((k) => k.trim().slice(0, 60)).slice(0, 10)
        : [];
      return { query, keywords };
    } catch (err) {
      if (signal?.aborted) throw err;
      log.debug(`Query analysis failed, using the original question: ${describeError(err)}`);
      return fallback;
    }
  }

  /**
   * Answer a question about the archive. Yields sources first, then the
   * streamed answer.
   */
  async *chat(question: string, history: ChatTurn[], opts: { filters?: SearchFilters; signal?: AbortSignal } = {}): AsyncGenerator<ChatStreamEvent> {
    if (!this.enabled) throw new Error('The document chat (RAG) is disabled in the settings');
    const llm = this.ctx.chatLlm();
    const cfg = this.cfg;
    const ai = effectiveChatAi(cfg);
    const archive = this.ctx.paperless();
    const verifyConnection = () => {
      if (!this.ctx.paperlessConfigured() || this.ctx.paperless() !== archive || JSON.stringify(effectiveChatAi(this.cfg)) !== JSON.stringify(ai) || this.cfg.rag.chatInstructions !== cfg.rag.chatInstructions) {
        throw new Error('Paperless or AI connection changed during chat; retry the question');
      }
    };
    const contextWindow = contextBudget(ai);
    const maxAnswer = Math.max(1, Math.min(Math.max(cfg.ai.responseTokens, 2000), Math.floor(contextWindow / 4)));
    // Leave room for chat templates and model-specific tokenisation variance; estimates are not exact.
    const inputBudget = contextWindow - maxAnswer - Math.min(256, Math.max(64, Math.floor(contextWindow * 0.05)));
    const system = this.systemPrompt(cfg.rag.chatInstructions);
    const questionText = `Question: ${question}`;
    const emptyText = '\n\n(No matching document excerpts available in this context.)';
    const excerptLabel = '\n\nDocument excerpts:\n';
    const labelCost = Math.max(estimateTokens(emptyText), estimateTokens(excerptLabel));
    const baseCost = estimateTokens(system) + estimateTokens(questionText) + labelCost;
    if (baseCost > inputBudget) throw new Error('Question is too long for the configured chat context limit; shorten the question');
    const signal = opts.signal;
    const cleanHistory = history.filter((t) => t.content?.trim()).slice(-10);

    if (!this.store.stats().documents) {
      yield { type: 'status', message: 'The search index is still empty – indexing has started, please try again in a moment.' };
      this.requestSync();
    }
    let query = question;
    let keywords: string[] = [];
    if (cleanHistory.length || this.cfg.rag.queryExpansion) {
      yield { type: 'status', message: 'Understanding the question…' };
      verifyConnection();
      const analysis = await this.analyzeQuery(question, cleanHistory, signal);
      // Follow-up questions need the rewritten (standalone) query; for first questions the user's
      // own wording stays authoritative and the AI keywords only complement it.
      if (cleanHistory.length) query = analysis.query;
      keywords = analysis.keywords;
    }
    yield { type: 'status', message: 'Searching documents…' };
    verifyConnection();
    const hasFilters = Object.values(opts.filters ?? {}).some(Boolean);
    // Exact archive counts currently describe the unfiltered query. Do not mix them with filtered excerpts.
    const [result, facts] = await Promise.all([this.search(query, { filters: opts.filters, keywords, signal }), hasFilters ? Promise.resolve(null) : archiveFacts(this.ctx, query)]);
    verifyConnection();
    let remaining = inputBudget - baseCost;
    const fullFacts = facts ? `\n\nArchive facts (exact numbers from Paperless):\n${facts}` : '';
    // Never truncate an exact count or amount: either include the whole fact block or omit it.
    const factsText = estimateTokens(fullFacts) <= remaining ? fullFacts : '';
    remaining -= estimateTokens(factsText);
    let historyBudget = Math.min(3000, Math.floor(contextWindow * 0.15), Math.floor(remaining / 4));
    const historyMsgs: ChatMessage[] = [];
    for (const turn of [...cleanHistory].reverse()) {
      const content = stripCitations(turn.content);
      const t = estimateTokens(content) + 4;
      if (t > historyBudget) break;
      historyBudget -= t;
      remaining -= t;
      historyMsgs.unshift({ role: turn.role, content });
    }
    const context = this.buildContext(result, Math.max(0, Math.min(cfg.rag.contextTokens, remaining)));
    const revision = this.store.revision;
    const sources = this.toSources(result).flatMap((source) => {
      const selected = context.used.get(source.n);
      return selected ? [{ ...source, n: selected.n, snippet: makeSnippet(selected.body, result.terms) }] : [];
    });
    yield { type: 'sources', sources };
    const user = `${questionText}${factsText}${context.text ? excerptLabel + context.text : emptyText}`;
    const messages: ChatMessage[] = [{ role: 'system', content: system }, ...historyMsgs, { role: 'user', content: user }];
    const estimatedPrompt = messages.reduce((sum, message) => sum + estimateTokens(message.content), 0);
    if (estimatedPrompt > inputBudget) throw new Error('Configured chat context budget exceeded');
    yield { type: 'status', message: 'Writing answer…' };
    verifyConnection();
    if (this.store.revision !== revision) throw new Error('Document index changed during chat; retry the question');
    let usage: Usage | undefined;
    let truncated = false;
    let text = '';
    const started = Date.now();
    for await (const chunk of llm.stream(messages, {
      temperature: Math.min(ai.temperature, 0.4),
      maxTokens: maxAnswer,
      signal,
    })) {
      if (chunk.type === 'delta') {
        text += chunk.text;
        yield { type: 'delta', text: chunk.text };
      } else if (chunk.type === 'usage') usage = chunk.usage;
      else truncated = true;
    }
    const finalUsage = usage ?? {
      promptTokens: estimatedPrompt,
      completionTokens: estimateTokens(text),
      totalTokens: estimatedPrompt + estimateTokens(text),
    };
    this.ctx.recordUsage('rag', { usage: finalUsage, model: llm.model, durationMs: Date.now() - started }, undefined, llm.provider);
    yield { type: 'done', usage: finalUsage, model: llm.model, ...(truncated ? { truncated } : {}) };
  }
}
