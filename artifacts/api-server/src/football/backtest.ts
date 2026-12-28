import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import path from "node:path";
import { and, eq } from "drizzle-orm";
import { db, footballDataSourcesTable } from "@workspace/db";
import { logger } from "../lib/logger";
import { LEAGUE, matchesWithOdds, seasons } from "./data";
import { runModel } from "./python";

export type Backtest = {
  metrics: { market: string; verdict: string | null }[];
};

let memory: { key: string; value: Promise<Backtest> } | null = null;

const currentRow = () =>
  and(
    eq(footballDataSourcesTable.league, LEAGUE.name),
    eq(footballDataSourcesTable.season, seasons().at(-1)!),
  );

/** Cached by data and model version, in memory and in the database. */
export async function getBacktest(): Promise<Backtest> {
  const matches = await matchesWithOdds();
  const key = createHash("sha1")
    .update(readFileSync(path.resolve(__dirname, "../src/football/models.py")))
    .update(JSON.stringify(matches))
    .digest("hex");
  if (memory?.key !== key) {
    const value = (async () => {
      const [row] = await db
        .select({ cached: footballDataSourcesTable.backtest })
        .from(footballDataSourcesTable)
        .where(currentRow());
      if (row?.cached?.key === key) return row.cached.value as Backtest;
      const result = (await runModel("backtest", { matches })) as Backtest;
      await db
        .update(footballDataSourcesTable)
        .set({ backtest: { key, value: result } })
        .where(currentRow());
      return result;
    })();
    memory = { key, value };
    value.catch((err) => {
      logger.error({ err }, "Backtest failed");
      memory = null;
    });
  }
  return memory.value;
}

/** Verdict per "market · selection", shown next to each probability. */
export async function marketSkill(): Promise<Record<string, string>> {
  try {
    const { metrics } = await getBacktest();
    return Object.fromEntries(
      metrics.flatMap((m) => (m.verdict ? [[m.market, m.verdict]] : [])),
    );
  } catch {
    return {};
  }
}
