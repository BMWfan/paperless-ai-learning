import { expect, it, vi } from 'vitest';
import { createHarness } from '../helpers/appHarness.js';

it('reports the installed fork release and looks up only its published releases through the authenticated route', async () => {
  const h = await createHarness({ env: { PAPERLESS_AI_RELEASE_VERSION: 'v4.4.0-learning-v2.6' } });
  const urls: string[] = [];
  const originalFetch = globalThis.fetch;
  const spy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
    const url = input instanceof Request ? input.url : String(input);
    if (url.startsWith('https://api.github.com/')) {
      urls.push(url);
      return Response.json([
        { tag_name: 'v4.4.0-learning-v2.6', draft: false, prerelease: true, published_at: '2026-11-30T10:00:00Z' },
        { tag_name: 'v4.4.0-learning-v2.7-rc.2', draft: false, prerelease: true, published_at: '2026-12-01T10:00:00Z' },
      ]);
    }
    return originalFetch(input, init);
  });
  try {
    expect((await h.inject({ method: 'GET', url: '/api/update-check' })).statusCode).toBe(401);
    expect(urls).toEqual([]);
    const res = await h.inject({ method: 'GET', url: '/api/update-check', headers: h.apiKeyHeaders() });
    expect(res.statusCode).toBe(200);
    expect(res.json()).toEqual({
      current: '4.4.0-learning-v2.6',
      latest: '4.4.0-learning-v2.7-rc.2',
      url: 'https://github.com/BMWfan/paperless-ai-learning/releases/tag/v4.4.0-learning-v2.7-rc.2',
      updateAvailable: true,
    });
    expect(urls).toEqual(['https://api.github.com/repos/BMWfan/paperless-ai-learning/releases?per_page=100']);
  } finally {
    spy.mockRestore();
    await h.close();
  }
});
