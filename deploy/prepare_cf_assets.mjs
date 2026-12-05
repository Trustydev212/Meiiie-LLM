import { cpSync, existsSync, mkdirSync, rmSync } from "node:fs";
import { resolve } from "node:path";

const root = resolve(import.meta.dirname, "..");
const src = resolve(root, "meiiie", "web_chat", "aurora_app");
const dst = resolve(root, "deploy", "cf_assets");

if (!existsSync(src)) {
  throw new Error(`Missing Neko Aurora assets at ${src}`);
}

rmSync(dst, { recursive: true, force: true });
mkdirSync(resolve(dst, "app"), { recursive: true });

// Serve Neko Aurora at /app/* AND root index.html + icon.svg at /
cpSync(src, resolve(dst, "app"), { recursive: true });
cpSync(resolve(src, "index.html"), resolve(dst, "index.html"));
cpSync(resolve(src, "icon.svg"), resolve(dst, "icon.svg"));
cpSync(resolve(src, "manifest.webmanifest"), resolve(dst, "manifest.webmanifest"));

console.log("[prepare_cf_assets] Prepared Workers Static Assets in deploy/cf_assets");
