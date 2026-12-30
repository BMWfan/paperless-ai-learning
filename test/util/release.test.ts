import { describe, expect, it, vi } from 'vitest';
import { compareVersions, createUpdateChecker, installedReleaseVersion } from '../../src/server/util/release.js';

const api = 'https://api.github.com/repos/BMWfan/paperless-ai-learning/releases';
const release = (tag_name: string, prerelease = false, draft = false) => ({
  tag_name, prerelease, draft, published_at: '2026-12-01T10:00:00Z',
  html_url: 'https://github.com/clusterzx/paperless-ai/releases/tag/misleading',
});

describe('fork update check', () => {
  it('uses the fork stable endpoint, not the original and never the returned foreign URL', async () => {
    const fetchJson = vi.fn(async () => release('v4.5.0'));
    const check = createUpdateChecker('4.4.0', fetchJson);
    expect(await check()).toEqual({
      current: '4.4.0', latest: '4.5.0',
      url: 'https://github.com/BMWfan/paperless-ai-learning/releases/tag/v4.5.0', updateAvailable: true,
    });
    expect(fetchJson).toHaveBeenCalledTimes(1);
    expect(fetchJson).toHaveBeenCalledWith(api + '/latest');
  });

  it('ignores a preview if the stable endpoint were to return one', async () => {
    for (const candidate of [release('v4.5.0-learning-v2.7', true), release('v4.5.0', true), release('v4.5.0', false, true), release('v4.5.0-learning-v2.7-rc.1')]) {
      const result = await createUpdateChecker('4.4.0', async () => candidate)();
      expect(result).toMatchObject({ latest: null, url: null, updateAvailable: false });
    }
  });

  it('accepts stable Learning releases and does not opt a stable Learning installation into RCs', async () => {
    const latest = release('v4.4.0-learning-v2.9');
    const fetchJson = vi.fn(async (url: string) => url.endsWith('/latest') ? latest : [
      release('v4.4.0-learning-v2.8'), release('v4.4.0-learning-v2.10-rc.1', true), latest,
    ]);
    expect(await createUpdateChecker('4.4.0-learning-v2.8', fetchJson)()).toMatchObject({ latest: '4.4.0-learning-v2.9', updateAvailable: true });
    expect(fetchJson).toHaveBeenCalledWith(api + '/latest');
    expect(await createUpdateChecker('4.4.0', async () => latest)()).toMatchObject({ latest: '4.4.0-learning-v2.9', updateAvailable: true });
    // Unknown or missing release metadata cannot opt an installed Learning tag into previews.
    expect(await createUpdateChecker('4.4.0-learning-v2.8', async (url) => url.endsWith('/latest') ? latest : [release('v9.0.0-rc.1', true)])()).toMatchObject({ latest: '4.4.0-learning-v2.9' });
  });

  it('orders fork learning versions numerically including release candidates', async () => {
    expect(compareVersions('4.4.0-learning-v2.10', '4.4.0-learning-v2.9')).toBe(1);
    expect(compareVersions('4.4.0-learning-v2.7-rc.2', '4.4.0-learning-v2.7-rc.10')).toBe(-1);
    expect(compareVersions('4.4.0-learning-v2.7', '4.4.0-learning-v2.7-rc.10')).toBe(1);
    expect(compareVersions('4.4.0-learning-v2.6', '4.4.0')).toBe(1);
    expect(compareVersions('4.5.0', '4.4.0-learning-v2.10')).toBe(1);
    expect(compareVersions('4.5.0', '4.5.0-rc.1')).toBe(1);
    expect(compareVersions('4.4.0', '4.4.0')).toBe(0);
  });

  it('uses the preview channel only for explicitly preview-versioned builds, ignores drafts and invalid/missing release metadata', async () => {
    const fetchJson = vi.fn(async () => [
      release('v4.4.0-learning-v2.7-rc.2', true),
      release('v9.0.0', true, true),
      release('v4.4.0-learning-v2.6', true),
      release('v4.4.0'),
      release('v99.0.0-not-a-supported-tag', true),
      { ...release('v10.0.0'), published_at: null },
      { tag_name: 'v11.0.0' },
      null,
    ]);
    const result = await createUpdateChecker('4.4.0-learning-v2.6', fetchJson)();
    expect(result).toMatchObject({ latest: '4.4.0-learning-v2.7-rc.2', updateAvailable: true });
    expect(fetchJson).toHaveBeenCalledTimes(1);
    expect(fetchJson).toHaveBeenCalledWith(api + '?per_page=100');
  });

  it('never signals an update for an older or equal version', async () => {
    for (const tag of ['v4.4.0', 'v4.3.0', 'v4.4.0-learning-v2.5']) {
      const result = await createUpdateChecker('4.4.0-learning-v2.6', async () => [release('v4.4.0-learning-v2.6', true), release(tag, tag.includes('learning'))])();
      expect(result.updateAvailable).toBe(false);
    }
    const result = await createUpdateChecker('4.4.0', async () => release('v4.4.0'))();
    expect(result.updateAvailable).toBe(false);
  });

  it('coalesces requests, caches success and failure for six hours and recovers afterwards', async () => {
    let now = 0;
    const fetchJson = vi.fn<() => Promise<unknown>>()
      .mockResolvedValueOnce(release('v4.5.0'))
      .mockRejectedValueOnce(new Error('offline'))
      .mockResolvedValueOnce(release('v4.6.0'));
    const check = createUpdateChecker('4.4.0', fetchJson, () => now);
    const results = await Promise.all([check(), check()]);
    expect(results[0]).toEqual(results[1]);
    expect(fetchJson).toHaveBeenCalledTimes(1);
    now = 6 * 3600_000 - 1;
    expect((await check()).latest).toBe('4.5.0');
    now++;
    expect(await check()).toEqual({ current: '4.4.0', latest: null, url: null, updateAvailable: false });
    expect((await check()).latest).toBeNull();
    expect(fetchJson).toHaveBeenCalledTimes(2);
    now += 6 * 3600_000;
    expect((await check()).latest).toBe('4.6.0');
    expect(fetchJson).toHaveBeenCalledTimes(3);
  });

  it('falls back to the source version only if an explicit release tag is absent or invalid', () => {
    expect(installedReleaseVersion('v4.4.0-learning-v2.6', '4.4.0')).toBe('4.4.0-learning-v2.6');
    expect(installedReleaseVersion(undefined, '4.4.0')).toBe('4.4.0');
    expect(installedReleaseVersion('some/branch', '4.4.0')).toBe('4.4.0');
  });
});
