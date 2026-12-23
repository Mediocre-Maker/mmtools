/// <reference types="vite/client" />

declare module "../../crates/voice-wasm/pkg/voice_wasm_bg.wasm?url" {
  const wasmUrl: string;
  export default wasmUrl;
}
