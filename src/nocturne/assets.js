// The standalone build supplies Blob URLs. The Pages build uses ordinary
// relative URLs, including on sites hosted under a project path.
export function asset(path) {
  return globalThis.embeddedStarryAssets?.[path] ?? './'+path;
}
