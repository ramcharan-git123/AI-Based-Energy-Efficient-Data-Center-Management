export function toProductLanguage(value: string): string {
  return value
    .replace(/\bphase\s*1\b/gi, 'Existing Implementation')
    .replace(/\bphase\s*2\b/gi, 'Proposed AI Implementation');
}
