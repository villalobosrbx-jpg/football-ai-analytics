// Run with `pnpm test`. Uses real football-data.co.uk CSVs and the development
// database. Rejected imports must leave every match row untouched.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { after, test } from "node:test";
import { sql } from "drizzle-orm";
import { db, pool } from "@workspace/db";
import { importSeason, LEAGUE } from "../src/football/data";
import {
  missingWarning,
  parseCsv,
  toMatches,
  validateSeason,
} from "../src/football/validate";

const csv = readFileSync(
  path.resolve(process.cwd(), "tests/fixtures/E0_2223.csv"),
  "utf8",
);
const matches = () =>
  toMatches(parseCsv(csv), "2223", LEAGUE, "football-data.co.uk", new Date());

// xmin changes on any UPDATE, so this detects writes, not only new or lost rows.
async function snapshot() {
  const r = await db.execute(
    sql`select count(*)::int as n, md5(coalesce(string_agg(id || ':' || xmin::text, ',' order by id), '')) as h from football_matches`,
  );
  return r.rows[0] as { n: number; h: string };
}

async function attempt(text: string) {
  const statuses: { status?: string; errorText?: string | null }[] = [];
  const before = await snapshot();
  const result = await importSeason("2223", {
    download: async () => ({ text, updatedAt: new Date() }),
    recordStatus: async (_season, values) => {
      statuses.push(values);
    },
  });
  assert.deepEqual(await snapshot(), before, "match rows were written");
  return { result, statuses, before };
}

after(() => pool.end());

test("a truncated real CSV is rejected without writing", async () => {
  const truncated = csv.split("\n").slice(0, 101).join("\n");
  const { result, statuses, before } = await attempt(truncated);
  assert.ok(before.n >= 380, "development database must hold season 2223");
  assert.equal(result.status, "error");
  assert.match(result.error!, /menos que los 380 guardados/);
  assert.equal(statuses[0]?.status, "error");
});

test("a CSV cut in the middle of a line is rejected without writing", async () => {
  const { result } = await attempt(csv.slice(0, Math.floor(csv.length * 0.6)));
  assert.equal(result.status, "error");
});

test("an HTML error page is rejected without writing", async () => {
  const { result } = await attempt("<html><body>Error</body></html>");
  assert.equal(result.status, "error");
});

test("the complete real season is valid", () => {
  assert.equal(matches().length, 380);
  validateSeason(matches(), "2223", 380);
});

test("each validation rule rejects the season", () => {
  const rejects = (change: (m: ReturnType<typeof matches>) => void, why: RegExp) => {
    const list = matches();
    change(list);
    assert.throws(() => validateSeason(list, "2223", 0), why);
  };
  rejects((l) => l.push({ ...l[0]!, externalKey: "extra" }), /máximo 380/);
  rejects((l) => (l[1] = { ...l[0]! }), /duplicados/);
  rejects((l) => (l[0]!.homeTeam = "Equipo 21"), /máximo 20/);
  rejects((l) => (l[0]!.matchDate = "2024-01-01"), /fuera de la temporada/);
  rejects((l) => (l[0]!.homeGoals = null), /ausentes o negativos/);
  rejects((l) => (l[0]!.awayGoals = -1), /ausentes o negativos/);
  rejects((l) => (l[0]!.halfHomeGoals = l[0]!.homeGoals! + 1), /descanso/);
});

test("goals above shots on target are accepted (own goals)", () => {
  const list = matches();
  list[0]!.homeShotsOnTarget = 0;
  list[0]!.homeGoals = 3;
  list[0]!.halfHomeGoals = 0;
  validateSeason(list, "2223", 380);
});

test("stored matches missing from the CSV are reported, not removed", () => {
  const list = matches();
  const keys = list.map((m) => m.externalKey);
  assert.equal(missingWarning(keys, list), null);
  assert.match(
    missingWarning([...keys, "E0|2223|Equipo A|Equipo B"], list)!,
    /1 partido.*se conservan.*Equipo A–Equipo B/,
  );
});
