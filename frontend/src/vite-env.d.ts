/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_API_BASE?: string;
  // Optional. Embedded in the built JS, so prefer pasting the token in the
  // broker panel on a public site. See the README.
  readonly VITE_BROKER_API_TOKEN?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
