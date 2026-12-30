import { afterEach, describe, expect, it } from 'vitest';
import { createHarness, type Harness } from '../helpers/appHarness.js';

let h: Harness | undefined;
afterEach(async () => { await h?.close(); h = undefined; });

describe('cookie mutation protection', () => {
  it('rejects unmarked, cross-site, and fake header requests without affecting bearer or API-key clients', async () => {
    h = await createHarness();
    const cookie = await h.login();
    const send = (headers: Record<string, string>) => h!.app.inject({ method: 'POST', url: '/api/processing/scan', headers });
    const badHeaders: Record<string, string>[] = [{}, { authorization: 'Bearer invalid' }, { 'x-api-key': 'invalid' }, { 'x-requested-with': 'wrong' }];
    for (const extra of badHeaders) {
      const bad = await send({ cookie, ...extra });
      expect(bad.statusCode).toBe(403);
      expect(bad.json().code).toBe('cross_site');
    }
    const foreign = await send({ cookie, 'x-requested-with': 'Paperless-AI', 'sec-fetch-site': 'same-site' });
    expect(foreign.statusCode).toBe(403);
    expect(foreign.json().code).toBe('cross_site');
    expect((await send({ cookie, 'x-requested-with': 'Paperless-AI', 'sec-fetch-site': 'same-origin' })).statusCode).toBe(200);
    expect((await send(h.apiKeyHeaders())).statusCode).toBe(200);
    expect((await send({ authorization: `Bearer ${cookie.split('=')[1]}` })).statusCode).toBe(200);
  });

  it('does not exempt public logout when a valid cookie authenticates it', async () => {
    h = await createHarness();
    const cookie = await h.login();
    const denied = await h.app.inject({ method: 'POST', url: '/api/auth/logout', headers: { cookie } });
    expect(denied.statusCode).toBe(403);
    expect(denied.cookies).toHaveLength(0);
    for (const headers of [{}, { origin: 'https://other.invalid' }, { origin: 'null' }]) {
      const noCookie = await h.app.inject({ method: 'POST', url: '/api/auth/logout', headers });
      expect(noCookie.statusCode).toBe(403);
      expect(noCookie.cookies).toHaveLength(0);
    }
    const ok = await h.app.inject({ method: 'POST', url: '/api/auth/logout', headers: { cookie, 'x-requested-with': 'Paperless-AI' } });
    expect(ok.statusCode).toBe(200);
  });
});
