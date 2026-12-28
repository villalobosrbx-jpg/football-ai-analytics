// Bundles the TypeScript tests with esbuild and runs them with node:test.
import { spawnSync } from "node:child_process";
import { createRequire } from "node:module";
import { build } from "esbuild";

globalThis.require = createRequire(import.meta.url);
const outfile = "dist/test/import.test.cjs";
await build({
  entryPoints: ["tests/import.test.ts"],
  outfile,
  bundle: true,
  platform: "node",
  format: "cjs",
  external: ["pg-native"],
  logLevel: "warning",
});
const env = { ...process.env, NODE_ENV: "production", LOG_LEVEL: "silent" };
const node = spawnSync("node", ["--test", outfile], { stdio: "inherit", env });
const python = spawnSync(
  "python3",
  ["-B", "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"],
  { stdio: "inherit", env },
);
process.exit(node.status || python.status ? 1 : 0);
