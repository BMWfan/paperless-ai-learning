import { createHash } from 'node:crypto';
import type { AppConfig } from '../config/schema.js';
import {
  DEFAULT_LOCAL_EMBEDDING_MODEL,
  DEFAULT_OLLAMA_EMBEDDING_MODEL,
  DEFAULT_OPENAI_EMBEDDING_MODEL,
} from '../config/defaults.js';
import { trimSlash } from '../util/http.js';
import { NO_EMBEDDING_PROMPTS, type EmbeddingPrompts } from '../../shared/embeddingPrompts.js';
import { AnthropicClient } from './anthropic.js';
import { OllamaClient, OllamaEmbeddingClient } from './ollama.js';
import { OpenAiCompatibleClient, OpenAiEmbeddingClient } from './openai.js';
import { AiError, type EmbeddingClient, type LlmClient } from './types.js';

const OPENAI_BASE = 'https://api.openai.com/v1';

export function azureDeploymentUrl(endpoint: string, deployment: string): string {
  const base = trimSlash(endpoint);
  if (/\/openai\/deployments\/[^/]+$/.test(base)) return base;
  return `${base.replace(/\/openai$/, '')}/openai/deployments/${encodeURIComponent(deployment)}`;
}

/** Room reserved for the thinking of local models when the context size is fixed. */
const OLLAMA_THINK_ROOM = 4096;

/** num_ctx for Ollama: the fixed context size, or 0 when it is sized per request. */
export function ollamaContextSize(ai: AppConfig['ai']): number {
  return ai.ollama.contextSize > 0 ? Math.min(ai.ollama.contextSize, ai.tokenLimit) : 0;
}

/**
 * Tokens a prompt and its answer may use together. Usually the configured token limit; with a
 * fixed Ollama context size the smaller of both, minus room for thinking unless it is switched off.
 */
export function contextBudget(ai: AppConfig['ai']): number {
  const fixed = ai.provider === 'ollama' ? ollamaContextSize(ai) : 0;
  if (!fixed) return ai.tokenLimit;
  return ai.ollama.think === 'off' ? fixed : fixed - Math.min(OLLAMA_THINK_ROOM, Math.floor(fixed / 4));
}

/** Name of the active model for display purposes. */
/** The AI settings with another model of the same provider (prompt rules). */
export function withModel(ai: AppConfig['ai'], model: string): AppConfig['ai'] {
  switch (ai.provider) {
    case 'openai':
      return { ...ai, openai: { ...ai.openai, model } };
    case 'anthropic':
      return { ...ai, anthropic: { ...ai.anthropic, model } };
    case 'ollama':
      return { ...ai, ollama: { ...ai.ollama, model } };
    case 'custom':
      return { ...ai, custom: { ...ai.custom, model } };
    case 'azure':
      return { ...ai, azure: { ...ai.azure, deployment: model } };
  }
}

/** A chat may choose another already configured provider and model without touching processing or embeddings. */
export function effectiveChatAi(cfg: AppConfig): AppConfig['ai'] {
  const { chatProvider, chatModel, chatTokenLimit } = cfg.rag;
  const ai = { ...cfg.ai, provider: chatProvider === 'processing' ? cfg.ai.provider : chatProvider, tokenLimit: chatTokenLimit || cfg.ai.tokenLimit };
  if (chatModel && ai.provider === 'azure' && ai.azure.endpoint) {
    // A fully qualified Azure endpoint takes precedence over the deployment argument.
    // Never claim an overridden chat deployment while sending to the old one.
    let parsed: URL;
    try { parsed = new URL(ai.azure.endpoint); } catch { throw new AiError('Invalid Azure chat endpoint'); }
    const match = /\/openai\/deployments\/([^/]+)\/?$/i.exec(parsed.pathname);
    if (parsed.search || parsed.hash || match) {
      throw new AiError('Use an Azure resource endpoint for a different chat deployment');
    }
  }
  return chatModel ? withModel(ai, chatModel) : ai;
}

export function activeModel(ai: AppConfig['ai']): string {
  switch (ai.provider) {
    case 'openai':
      return ai.openai.model;
    case 'anthropic':
      return ai.anthropic.model;
    case 'ollama':
      return ai.ollama.model;
    case 'custom':
      return ai.custom.model;
    case 'azure':
      return ai.azure.deployment;
  }
}

/** Returns a human readable reason why the AI provider is not usable, or null. */
export function aiConfigProblem(ai: AppConfig['ai']): string | null {
  switch (ai.provider) {
    case 'openai':
      if (!ai.openai.apiKey) return 'OpenAI API key is missing';
      if (!ai.openai.model) return 'OpenAI model is missing';
      return null;
    case 'anthropic':
      if (!ai.anthropic.apiKey) return 'Anthropic API key is missing';
      if (!ai.anthropic.model) return 'Anthropic model is missing';
      return null;
    case 'ollama':
      if (!ai.ollama.url) return 'Ollama URL is missing';
      if (!ai.ollama.model) return 'Ollama model is missing';
      return null;
    case 'custom':
      if (!ai.custom.baseUrl) return 'Base URL of the custom provider is missing';
      if (!ai.custom.model) return 'Model of the custom provider is missing';
      return null;
    case 'azure':
      if (!ai.azure.endpoint || !ai.azure.apiKey || !ai.azure.deployment) return 'Azure endpoint, API key and deployment are required';
      return null;
  }
}

export function createLlmClient(ai: AppConfig['ai']): LlmClient {
  const problem = aiConfigProblem(ai);
  if (problem) throw new AiError(problem);
  const timeoutMs = ai.timeoutSeconds * 1000;
  switch (ai.provider) {
    case 'openai':
      return new OpenAiCompatibleClient({
        provider: 'openai',
        baseUrl: OPENAI_BASE,
        apiKey: ai.openai.apiKey,
        model: ai.openai.model,
        contextWindow: ai.tokenLimit,
        timeoutMs,
      });
    case 'anthropic':
      return new AnthropicClient({
        apiKey: ai.anthropic.apiKey,
        model: ai.anthropic.model,
        baseUrl: ai.anthropic.baseUrl || undefined,
        contextWindow: ai.tokenLimit,
        timeoutMs,
      });
    case 'custom':
      return new OpenAiCompatibleClient({
        provider: 'custom',
        baseUrl: ai.custom.baseUrl,
        apiKey: ai.custom.apiKey || undefined,
        model: ai.custom.model,
        contextWindow: ai.tokenLimit,
        extraBody: ai.custom.extraBody ? (JSON.parse(ai.custom.extraBody) as Record<string, unknown>) : undefined,
        timeoutMs,
      });
    case 'azure':
      return new OpenAiCompatibleClient({
        provider: 'azure',
        baseUrl: azureDeploymentUrl(ai.azure.endpoint, ai.azure.deployment),
        apiKey: ai.azure.apiKey,
        model: ai.azure.deployment,
        azure: { apiVersion: ai.azure.apiVersion },
        contextWindow: ai.tokenLimit,
        timeoutMs,
      });
    case 'ollama':
      return new OllamaClient({
        baseUrl: ai.ollama.url,
        model: ai.ollama.model,
        contextWindow: ai.tokenLimit,
        numCtx: ollamaContextSize(ai) || undefined,
        think: ai.ollama.think,
        keepAlive: ai.ollama.keepAlive || undefined,
        timeoutMs,
      });
  }
}

export interface EmbeddingSpec {
  provider: AppConfig['rag']['embeddingProvider'];
  model: string;
}

export function embeddingSpec(cfg: AppConfig): EmbeddingSpec {
  const provider = cfg.rag.embeddingProvider;
  const explicit = cfg.rag.embeddingModel;
  switch (provider) {
    case 'local':
      return { provider, model: explicit || DEFAULT_LOCAL_EMBEDDING_MODEL };
    case 'openai':
    case 'custom':
      return { provider, model: explicit || DEFAULT_OPENAI_EMBEDDING_MODEL };
    case 'azure':
      return { provider, model: explicit };
    case 'ollama':
      return { provider, model: explicit || DEFAULT_OLLAMA_EMBEDDING_MODEL };
    case 'none':
      return { provider, model: '' };
  }
}

/** Effective connection information; credentials are never part of a persistent embedding index key. */
export function embeddingConnection(cfg: AppConfig): { baseUrl: string; apiKey: string; apiVersion?: string; keepAlive?: string; separate: boolean } | null {
  const separate = cfg.rag.embeddingSeparate;
  const connection = (url: string, key: string) => ({
    baseUrl: separate ? cfg.rag.embeddingUrl : url,
    apiKey: separate ? cfg.rag.embeddingApiKey : key,
    separate,
  });
  switch (cfg.rag.embeddingProvider) {
    case 'openai': return connection(OPENAI_BASE, cfg.ai.openai.apiKey);
    case 'custom': return connection(cfg.ai.custom.baseUrl, cfg.ai.custom.apiKey);
    case 'azure': return { ...connection(cfg.ai.azure.endpoint, cfg.ai.azure.apiKey), apiVersion: cfg.ai.azure.apiVersion };
    case 'ollama': return { ...connection(cfg.ai.ollama.url, ''), keepAlive: cfg.ai.ollama.keepAlive };
    default: return null;
  }
}

/** Preserve legacy identities; separate identities use a collision-resistant, credential-free tuple. */
export function embeddingIndexBase(cfg: AppConfig): string {
  const { provider, model } = embeddingSpec(cfg);
  const connection = embeddingConnection(cfg);
  if (connection?.separate) {
    // Don't persist/log the endpoint's full path. Only the vector-space identity is needed here.
    const hash = createHash('sha256').update(JSON.stringify([provider, model, connection.baseUrl])).digest('hex');
    return `separate:${hash}`;
  }
  const host = provider === 'openai' ? '' : connection?.baseUrl ?? '';
  return `${provider}:${model}@${host}`;
}

/** Error bodies are provider-controlled; never surface echoes of private passages or credentials. */
function protectSeparateEmbedder(client: EmbeddingClient): EmbeddingClient {
  return {
    id: 'separate embeddings',
    async embed(texts, kind, signal) {
      try {
        return await client.embed(texts, kind, signal);
      } catch (err) {
        if (signal?.aborted) throw signal.reason;
        if (err instanceof AiError) {
          const { status, rateLimited, unavailable, retryAfterMs } = err.info;
          const hint = status === 401 || status === 403 ? ' (check the dedicated API key)'
            : status === 404 ? ' (check the embedding endpoint and model)'
            : status === 429 ? (rateLimited ? ' (rate limit)' : ' (quota exhausted)')
            : status && status >= 300 && status < 400 ? ' (redirect refused)' : '';
          const message = status ? `Separate embedding request failed with HTTP ${status}${hint}` : 'Separate embedding request failed';
          throw new AiError(message, err.retryable, { status, rateLimited, unavailable, retryAfterMs });
        }
        throw new AiError('Separate embedding request failed');
      }
    },
    dispose: client.dispose ? () => client.dispose!() : undefined,
  };
}

/**
 * Create the embedding client for remote providers. Local embeddings are
 * handled by LocalEmbedder (worker thread) and created by the RAG module.
 */
export function createRemoteEmbeddingClient(cfg: AppConfig): EmbeddingClient | null {
  const spec = embeddingSpec(cfg);
  const connection = embeddingConnection(cfg);
  if (!connection) return null;
  const { baseUrl, apiKey, apiVersion, keepAlive, separate } = connection;
  // Do not redirect credentials or document text to a different endpoint.
  const redirect: RequestInit['redirect'] | undefined = separate ? 'manual' : undefined;
  const protect = (client: EmbeddingClient) => separate ? protectSeparateEmbedder(client) : client;
  if (separate && !baseUrl) throw new AiError('Separate embedding server URL is missing (RAG settings)');
  switch (spec.provider) {
    case 'openai':
      if (!apiKey) throw new AiError(separate ? 'Separate OpenAI embeddings need their own API key (RAG settings)' : 'OpenAI embeddings need an OpenAI API key (AI settings)');
      return protect(new OpenAiEmbeddingClient({ baseUrl, apiKey, model: spec.model, redirect }));
    case 'custom':
      if (!baseUrl) throw new AiError('Custom embeddings need the custom provider base URL');
      return protect(new OpenAiEmbeddingClient({ baseUrl, apiKey, model: spec.model, redirect }));
    case 'azure':
      if (!spec.model) throw new AiError('Azure embeddings need the name of an embedding deployment (RAG settings → model)');
      if (!baseUrl || (separate && !apiKey)) throw new AiError('Azure embeddings need an endpoint and API key');
      if (separate && /\/openai\/deployments(?:\/|$)/i.test(new URL(baseUrl).pathname)) throw new AiError('Use the Azure resource endpoint, not a deployment URL (RAG settings)');
      return protect(new OpenAiEmbeddingClient({
        baseUrl: azureDeploymentUrl(baseUrl, spec.model),
        apiKey,
        model: spec.model,
        azure: { apiVersion: apiVersion ?? cfg.ai.azure.apiVersion },
        redirect,
      }));
    case 'ollama':
      return protect(new OllamaEmbeddingClient({ baseUrl, model: spec.model, apiKey, keepAlive: keepAlive || undefined, redirect }));
    default:
      return null;
  }
}

/**
 * The prompts used before embedding prompts were configurable: only the built-in local model got
 * them. Stored embeddings made this way stay valid – see RagService.embeddingSetup().
 */
export function legacyEmbeddingPrompts(provider: AppConfig['rag']['embeddingProvider'], model: string): EmbeddingPrompts {
  if (provider !== 'local') return NO_EMBEDDING_PROMPTS;
  const m = model.toLowerCase();
  if (m.includes('e5')) return { query: 'query: ', document: 'passage: ' };
  if (m.includes('nomic-embed')) return { query: 'search_query: ', document: 'search_document: ' };
  if (m.includes('mxbai-embed')) return { query: 'Represent this sentence for searching relevant passages: ', document: '' };
  return NO_EMBEDDING_PROMPTS;
}
