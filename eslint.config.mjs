// Run with: npx eslint@9   (no package.json needed; the site has no build step)
const browser = Object.fromEntries(["window", "document", "navigator", "location", "fetch", "URL", "Blob", "FileReader", "getComputedStyle", "requestAnimationFrame", "setTimeout", "clearTimeout", "console", "self", "caches", "HTMLElement", "Event", "CustomEvent", "performance", "structuredClone", "TextDecoder", "TextEncoder", "Intl"].map(k => [k, "readonly"]));
const node = { process: "readonly", console: "readonly", URL: "readonly", document: "readonly" }; // document: used inside page.evaluate callbacks
export default [
  { ignores: ["web/vendor/**", "web/models/**", "data/**", "node_modules/**"] },
  { files: ["web/assets/js/**/*.js"], languageOptions: { ecmaVersion: 2024, sourceType: "module", globals: { ...browser, Chart: "readonly" } },
    rules: { "no-undef": "error", "no-unused-vars": "error", "no-unreachable": "error", "no-dupe-keys": "error", "no-redeclare": "error", "no-use-before-define": ["error", { functions: false, variables: true }] } },
  { files: ["tests/**/*.mjs", "eslint.config.mjs"], languageOptions: { ecmaVersion: 2024, sourceType: "module", globals: node }, rules: { "no-undef": "error", "no-unused-vars": "error" } },
];
