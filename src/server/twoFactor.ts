/**
 * Second sign-in factor of a user: a code of the authenticator app or a single-use recovery code.
 */
import type { TwoFactorStatus } from '../shared/api.js';
import type { AppContext } from './context.js';
import type { UserRow } from './db/repos.js';
import { logger } from './logger.js';
import { recoveryCodeMatches, verifyTotp } from './totp.js';

const log = logger.child({ module: 'auth' });

export type SecondFactorResult =
  | { ok: true; method: 'totp' | 'recovery'; recoveryCodesLeft: number }
  | { ok: false; reason: 'invalid' | 'reused' | 'off' | 'locked' | 'expired'; retryAfterMinutes?: number };

const MAX_FAILURES = 5;
const LOCK_MS = 15 * 60_000;
interface FailureState { createdAt: number; enabledAt: number; count: number; lockedUntil: number }
/** Serialize attempts per account so concurrent recovery-code checks cannot bypass the limit. */
const pending = new WeakMap<AppContext, Map<number, Promise<void>>>();

/** Validate the same credential snapshot at every async boundary, not the latest session version. */
export function factorSnapshotIsCurrent(ctx: AppContext, user: UserRow, expiresAt = Infinity): boolean {
  const current = ctx.repos.users.byId(user.id);
  return Boolean(Date.now() < expiresAt && current?.totp_secret && current.totp_enabled_at &&
    current.token_version === user.token_version && current.totp_secret === user.totp_secret &&
    current.totp_enabled_at === user.totp_enabled_at && current.created_at === user.created_at);
}

export async function checkSecondFactor(ctx: AppContext, user: UserRow, code: string, expiresAt = Infinity): Promise<SecondFactorResult> {
  let queue = pending.get(ctx);
  if (!queue) {
    queue = new Map();
    pending.set(ctx, queue);
  }
  const previous = queue.get(user.id) ?? Promise.resolve();
  let release!: () => void;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  const tail = previous.then(() => gate);
  queue.set(user.id, tail);
  await previous;
  try {
    if (!factorSnapshotIsCurrent(ctx, user, expiresAt)) return { ok: false, reason: 'expired' };
    const current = ctx.repos.users.byId(user.id)!;
    if (!current.totp_enabled_at) return { ok: false, reason: 'expired' };
    const key = `auth.2fa.failures.${user.id}`;
    const saved = ctx.repos.kv.get<FailureState>(key);
    // Store only counters, no secret or code. Persist across restarts, reset for re-enrollment.
    const state = saved?.createdAt === current.created_at && saved.enabledAt === current.totp_enabled_at
      ? saved
      : { createdAt: current.created_at, enabledAt: current.totp_enabled_at, count: 0, lockedUntil: 0 };
    if (state.lockedUntil > Date.now()) {
      return { ok: false, reason: 'locked', retryAfterMinutes: Math.ceil((state.lockedUntil - Date.now()) / 60_000) };
    }
    const result = await checkCode(ctx, current, code, expiresAt);
    if (!factorSnapshotIsCurrent(ctx, current, expiresAt)) return { ok: false, reason: 'expired' };
    if (result.ok) ctx.repos.kv.delete(key);
    else if (result.reason === 'invalid') {
      state.count++;
      if (state.count >= MAX_FAILURES) {
        state.count = 0;
        state.lockedUntil = Date.now() + LOCK_MS;
      }
      ctx.repos.kv.set(key, state);
    }
    return result;
  } finally {
    release();
    if (queue.get(user.id) === tail) queue.delete(user.id);
  }
}

async function checkCode(ctx: AppContext, user: UserRow, code: string, expiresAt: number): Promise<SecondFactorResult> {
  const users = ctx.repos.users;
  if (!user.totp_secret || !user.totp_enabled_at) return { ok: false, reason: 'off' };
  const compact = code.replace(/\s/g, '');
  if (/^\d{6}$/.test(compact)) {
    const step = verifyTotp(user.totp_secret, compact);
    if (step === null) return { ok: false, reason: 'invalid' };
    // Each code works once: a code seen on the screen or in transit cannot be replayed.
    if (!users.useTotpStep(user.id, step)) return { ok: false, reason: 'reused' };
    return { ok: true, method: 'totp', recoveryCodesLeft: users.unusedRecoveryCodes(user.id).length };
  }
  const unused = users.unusedRecoveryCodes(user.id);
  for (const row of unused) {
    const matches = await recoveryCodeMatches(code, row.code_hash);
    if (!factorSnapshotIsCurrent(ctx, user, expiresAt)) return { ok: false, reason: 'expired' };
    if (matches) {
      if (!users.useRecoveryCode(row.id)) return { ok: false, reason: 'reused' };
      return { ok: true, method: 'recovery', recoveryCodesLeft: unused.length - 1 };
    }
  }
  return { ok: false, reason: 'invalid' };
}

export function secondFactorError(reason: 'invalid' | 'reused' | 'off' | 'locked' | 'expired', retryAfterMinutes?: number): string {
  if (reason === 'locked') return `Too many wrong codes – try again in ${retryAfterMinutes ?? 15} minute(s)`;
  if (reason === 'reused') return 'This code was already used – wait for the next one';
  if (reason === 'expired') return 'The sign-in has expired – enter your password again';
  if (reason === 'off') return 'Two-factor authentication is not enabled';
  return 'Invalid code';
}

export function twoFactorStatus(ctx: AppContext, userId: number): TwoFactorStatus {
  const user = ctx.repos.users.byId(userId);
  const enabled = Boolean(user?.totp_enabled_at);
  return { enabled, enabledAt: user?.totp_enabled_at ?? null, recoveryCodesLeft: enabled ? ctx.repos.users.unusedRecoveryCodes(userId).length : 0 };
}

/**
 * Locked out (phone lost, no recovery codes)? PAPERLESS_AI_RESET_2FA=<username> switches 2FA off
 * for that account at the next start. The password stays.
 */
export function resetTwoFactorFromEnv(ctx: AppContext, env: NodeJS.ProcessEnv = process.env): void {
  const username = env.PAPERLESS_AI_RESET_2FA?.trim();
  if (!username) return;
  const user = ctx.repos.users.byUsername(username);
  if (!user) {
    log.error(`PAPERLESS_AI_RESET_2FA: there is no user "${username}"`);
    return;
  }
  if (user.totp_secret || user.totp_enabled_at) {
    ctx.repos.users.disableTotp(user.id);
    log.warn(`Two-factor authentication of "${user.username}" was switched off by PAPERLESS_AI_RESET_2FA – remove the variable and set it up again`);
  } else {
    log.warn(`PAPERLESS_AI_RESET_2FA: "${user.username}" has no two-factor authentication – remove the variable`);
  }
}
