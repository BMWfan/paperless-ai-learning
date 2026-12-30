/** Validate select options without shifting legacy positional IDs or guessing their representation. */
export function cleanSelectOptions(raw: unknown): ({ id: string; label: string } | string)[] {
  if (!Array.isArray(raw)) return [];
  // A legacy string array is resolved by numeric index. Removing invalid entries would change IDs.
  if (raw.some((o) => typeof o === 'string')) {
    return raw.every((o) => typeof o === 'string') ? raw as string[] : [];
  }
  const options: { id: string; label: string }[] = [];
  for (const value of raw) {
    if (!value || typeof value !== 'object') continue;
    const { id, label } = value as { id?: unknown; label?: unknown };
    if ((typeof id === 'string' || typeof id === 'number') && typeof label === 'string') {
      options.push({ id: String(id), label });
    }
  }
  return options;
}
