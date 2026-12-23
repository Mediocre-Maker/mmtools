import { defineConfig } from "vite";
import { fileURLToPath, URL } from "node:url";

export default defineConfig({
  base: process.env.VITE_BASE_PATH || "./",
  resolve: {
    alias: {
      "voice-clone-loader": fileURLToPath(
        new URL("../crates/voice-wasm/js/loader.js", import.meta.url)
      ),
    },
  },
  worker: {
    format: "es",
  },
  build: {
    target: "es2022",
    assetsInlineLimit: 0,
    sourcemap: false,
  },
  server: {
    fs: {
      allow: ["..", "../.."],
    },
  },
});
