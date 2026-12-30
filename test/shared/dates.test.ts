import { afterEach, describe, expect, it } from 'vitest';
import { localDay } from '../../src/shared/dates.js';

const original = process.env.TZ;
afterEach(() => {
  if (original === undefined) delete process.env.TZ;
  else process.env.TZ = original;
});

describe('local calendar days', () => {
  it('uses the local date across midnight and DST, not the UTC date', () => {
    process.env.TZ = 'Europe/Berlin';
    expect(localDay(new Date('2026-11-24T23:30:00Z'))).toBe('2026-11-25');
    expect(localDay(new Date('2026-07-01T22:15:00Z'))).toBe('2026-07-02');
    process.env.TZ = 'UTC';
    expect(localDay(new Date('2026-11-24T23:30:00Z'))).toBe('2026-11-24');
    process.env.TZ = 'America/New_York';
    expect(localDay(new Date('2026-01-05T03:00:00Z'))).toBe('2026-01-04');
  });
});
