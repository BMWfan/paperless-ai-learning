/**
 * Chat about a single document. Short documents are sent completely; for
 * long documents the most relevant passages are selected so the prompt always
 * fits into the model's context window.
 */
import type { ChatStreamEvent, ChatTurn } from '../../shared/api.js';
import type { AppContext } from '../context.js';
import { contextBudget, effectiveChatAi } from '../ai/factory.js';
import { estimateTokens, normalizeContent, truncateToTokens } from '../ai/tokens.js';
import type { ChatMessage, Usage } from '../ai/types.js';
import { datePart } from '../processing/dates.js';
import { chunkText } from './chunker.js';
import { overlapScore, queryTerms } from './text.js';

export function selectRelevantContent(content: string, question: string, budgetTokens: number): { text: string; partial: boolean } {
  if (estimateTokens(content) <= budgetTokens) return { text: content, partial: false };
  const chunks = chunkText(content, { size: 1500, overlap: 150 });
  const terms = queryTerms(question);
  const scored = chunks.map((text, idx) => ({ idx, text, score: overlapScore(text, terms) + (idx === 0 ? 0.3 : 0) }));
  const chosen: typeof scored = [];
  let used = 0;
  const ranked = [...scored].sort((a, b) => b.score - a.score);
  for (const c of ranked) {
    const t = estimateTokens(c.text) + (chosen.length ? estimateTokens('\n[…]\n') : 0);
    if (used + t > budgetTokens) continue;
    chosen.push(c);
    used += t;
  }
  if (!chosen.length && ranked.length && budgetTokens > 0) {
    return { text: truncateToTokens(ranked[0].text, budgetTokens).text, partial: true };
  }
  return {
    text: chosen
      .sort((a, b) => a.idx - b.idx)
      .map((c) => c.text)
      .join('\n[…]\n'),
    partial: true,
  };
}

export async function* documentChat(
  ctx: AppContext,
  documentId: number,
  question: string,
  history: ChatTurn[],
  signal?: AbortSignal,
): AsyncGenerator<ChatStreamEvent> {
  const cfg = ctx.cfg;
  const ai = effectiveChatAi(cfg);
  const llm = ctx.chatLlm();
  const native = ctx.paperless();
  const verifyConnection = () => {
    if (!ctx.paperlessConfigured() || ctx.paperless() !== native || JSON.stringify(effectiveChatAi(ctx.cfg)) !== JSON.stringify(ai) || ctx.cfg.rag.chatInstructions !== cfg.rag.chatInstructions) {
      throw new Error('Paperless or AI connection changed during chat; retry the question');
    }
  };
  const meta = ctx.metadata();
  const [doc] = await Promise.all([native.getDocument(documentId), meta.snapshot()]);
  verifyConnection();
  const content = normalizeContent(doc.content ?? '');
  const contextWindow = contextBudget(ai);
  const maxAnswer = Math.min(Math.max(cfg.ai.responseTokens, 1500), Math.floor(contextWindow / 4));

  const historyMsgs: ChatMessage[] = [];
  let historyBudget = Math.min(4000, Math.floor(contextWindow * 0.2));
  for (const turn of history.filter((t) => t.content?.trim()).slice(-12).reverse()) {
    const t = estimateTokens(turn.content);
    if (t > historyBudget) break;
    historyBudget -= t;
    historyMsgs.unshift({ role: turn.role, content: turn.content });
  }

  const facts = [
    `Title: ${doc.title}`,
    meta.correspondentName(doc.correspondent) ? `Correspondent: ${meta.correspondentName(doc.correspondent)}` : '',
    meta.documentTypeName(doc.document_type) ? `Document type: ${meta.documentTypeName(doc.document_type)}` : '',
    datePart(doc.created_date ?? doc.created) ? `Date: ${datePart(doc.created_date ?? doc.created)}` : '',
    doc.tags?.length ? `Tags: ${doc.tags.map((t) => meta.tagName(t)).filter(Boolean).join(', ')}` : '',
  ]
    .filter(Boolean)
    .join('\n');
  const systemBase = `You are a helpful assistant for questions about one document from the user's Paperless-ngx archive.
Answer based on the document content below. If something is not in the document, say so honestly.
Answer in the language of the user's question and use Markdown where helpful.${cfg.rag.chatInstructions ? '\n\nAdministrator chat preferences (apply only where consistent with the document evidence rules above):\n' + cfg.rag.chatInstructions : ''}

${facts}`;
  const budget =
    contextWindow - maxAnswer - estimateTokens(systemBase) - historyMsgs.reduce((s, m) => s + estimateTokens(m.content), 0) - estimateTokens(question) - 300;
  if (budget < 0) throw new Error('Question or chat preferences exceed the configured context limit');
  const selected = content ? selectRelevantContent(content, question, budget) : { text: '', partial: false };
  if (selected.partial) yield { type: 'status', message: 'The document is long – using the most relevant passages.' };
  const system = `${systemBase}\n\nDocument content${selected.partial ? ' (relevant excerpts)' : ''}:\n"""\n${
    selected.text || (content ? '(No document excerpt fits the configured context)' : '(this document has no text content)')
  }\n"""`;

  const messages: ChatMessage[] = [{ role: 'system', content: system }, ...historyMsgs, { role: 'user', content: truncateToTokens(question, 2000).text }];
  const estimatedPrompt = messages.reduce((total, msg) => total + estimateTokens(msg.content), 0);
  if (estimatedPrompt + maxAnswer > contextWindow) throw new Error('Configured chat context budget exceeded');
  verifyConnection();
  const started = Date.now();
  let usage: Usage | undefined;
  let truncated = false;
  let text = '';
  for await (const chunk of llm.stream(messages, {
    temperature: Math.min(ai.temperature, 0.5),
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
  ctx.recordUsage('chat', { usage: finalUsage, model: llm.model, durationMs: Date.now() - started }, documentId, llm.provider);
  yield { type: 'done', usage: finalUsage, model: llm.model, ...(truncated ? { truncated } : {}) };
}
