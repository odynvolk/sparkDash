/**
 * Match a configured port to its LLM entry. Explicit ports win; a positional
 * entry is usable only when it has no port of its own and positional matching
 * is allowed. By default, positional matching requires equal array lengths.
 */
export function llmEntryForPort(entries, ports, index, allowPositional = entries.length === ports.length) {
  const port = ports[index];
  if (!Number.isInteger(port)) return null;
  const explicit = entries.find((entry) => Number.isInteger(entry?.port) && entry.port === port);
  if (explicit) return explicit;
  const positioned = entries[index];
  return allowPositional && positioned?.port == null ? positioned : null;
}
