/** Fork release identity and update selection. No upstream or automatic install fallback. */
const REPOSITORY = 'BMWfan/paperless-ai-learning';
const API = `https://api.github.com/repos/${REPOSITORY}/releases`;
const CACHE_MS = 6 * 3600_000;

type Version = { name: string; parts: number[]; preview: boolean };

/**
 * Supported release tags: X.Y.Z, X.Y.Z-{alpha,beta,rc}.N, and the fork's
 * X.Y.Z-learning-vM.N[-rc.K]. Learning releases advance the corresponding
 * upstream base; unlike an ordinary SemVer prerelease, they follow X.Y.Z.
 */
function parseVersion(value: unknown): Version | null {
  if (typeof value !== 'string') return null;
  const name = value.replace(/^v/, '');
  const match = /^(\d{1,8})\.(\d{1,8})\.(\d{1,8})(?:(?:-(alpha|beta|rc)\.(\d{1,8}))|(?:-learning-v(\d{1,8})\.(\d{1,8})(?:-rc\.(\d{1,8}))?))?$/.exec(name);
  if (!match) return null;
  const [, major, minor, patch, phase, seq, learningMajor, learningMinor, candidate] = match;
  const base = [Number(major), Number(minor), Number(patch)];
  if (learningMajor !== undefined) {
    return { name, parts: [...base, 4, Number(learningMajor), Number(learningMinor), candidate === undefined ? 1 : 0, Number(candidate ?? 0)], preview: true };
  }
  if (phase) {
    return { name, parts: [...base, phase === 'alpha' ? 0 : phase === 'beta' ? 1 : 2, Number(seq)], preview: true };
  }
  return { name, parts: [...base, 3], preview: false };
}

function compareParsed(a: Version, b: Version): number {
  for (let i = 0; i < Math.max(a.parts.length, b.parts.length); i++) {
    const difference = (a.parts[i] ?? 0) - (b.parts[i] ?? 0);
    if (difference) return Math.sign(difference);
  }
  return 0;
}

/** Compare supported fork versions. Unknown tags cannot be advertised as releases. */
export function compareVersions(a: string, b: string): number {
  const left = parseVersion(a);
  const right = parseVersion(b);
  return left && right ? compareParsed(left, right) : 0;
}

/** Docker or development builds without a release tag use the source version. */
export function installedReleaseVersion(tag: string | undefined, sourceVersion: string): string {
  return parseVersion(tag)?.name ?? sourceVersion;
}

interface Candidate {
  version: Version;
  url: string;
}

function readCandidate(value: unknown, preview: boolean): Candidate | null {
  if (!value || typeof value !== 'object') return null;
  const release = value as Record<string, unknown>;
  if (release.draft !== false || typeof release.prerelease !== 'boolean') return null;
  // Trust only published releases with the fork's supported tag syntax.
  if (typeof release.published_at !== 'string' || !Number.isFinite(Date.parse(release.published_at))) return null;
  const version = parseVersion(release.tag_name);
  if (!version || (!preview && (version.preview || release.prerelease))) return null;
  // Build our own canonical URL instead of trusting arbitrary response links.
  return { version, url: `https://github.com/${REPOSITORY}/releases/tag/${String(release.tag_name)}` };
}

export interface UpdateInfo {
  current: string;
  latest: string | null;
  url: string | null;
  updateAvailable: boolean;
}

/** Stable uses GitHub's latest non-prerelease endpoint; preview sees published previews too. */
export function createUpdateChecker(current: string, fetchJson: (url: string) => Promise<unknown>, now = Date.now): () => Promise<UpdateInfo> {
  const installed = parseVersion(current);
  const preview = installed?.preview === true;
  let cache: { at: number; info: UpdateInfo } | null = null;
  let pending: Promise<UpdateInfo> | null = null;
  const refresh = async (): Promise<UpdateInfo> => {
    let candidate: Candidate | null = null;
    if (installed) {
      try {
        const response = await fetchJson(preview ? `${API}?per_page=100` : `${API}/latest`);
        const releases = preview ? (Array.isArray(response) ? response : []) : [response];
        for (const release of releases) {
          const next = readCandidate(release, preview);
          if (next && (!candidate || compareParsed(next.version, candidate.version) > 0)) candidate = next;
        }
      } catch {
        // The application works offline; don't falsely advertise another repository.
      }
    }
    const info: UpdateInfo = {
      current,
      latest: candidate?.version.name ?? null,
      url: candidate?.url ?? null,
      updateAvailable: Boolean(candidate && installed && compareParsed(candidate.version, installed) > 0),
    };
    cache = { at: now(), info };
    return info;
  };
  return async () => {
    if (cache && now() - cache.at < CACHE_MS) return cache.info;
    pending ??= refresh().finally(() => { pending = null; });
    return pending;
  };
}
