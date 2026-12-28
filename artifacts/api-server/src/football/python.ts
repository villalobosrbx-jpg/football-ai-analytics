import { spawn } from "node:child_process";
import path from "node:path";

// Resolves from both src/football (source) and dist (bundle).
const SCRIPT = path.resolve(__dirname, "../src/football/models.py");

export class ModelError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

export function runModel(
  mode: "analyze" | "team" | "backtest",
  payload: unknown,
): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const child = spawn("python3", [SCRIPT, mode], { timeout: 180_000 });
    let out = "";
    let err = "";
    child.stdout.setEncoding("utf8").on("data", (d) => (out += d));
    child.stderr.setEncoding("utf8").on("data", (d) => (err += d));
    child.on("error", reject);
    child.stdin.on("error", () => {});
    child.on("close", (code) => {
      if (code === 0) {
        try {
          resolve(JSON.parse(out));
        } catch (e) {
          reject(e);
        }
      } else {
        reject(
          new ModelError(
            err.trim().slice(-500) || "El modelo estadístico no respondió.",
            code === 2 ? 400 : 500,
          ),
        );
      }
    });
    child.stdin.end(JSON.stringify(payload));
  });
}
