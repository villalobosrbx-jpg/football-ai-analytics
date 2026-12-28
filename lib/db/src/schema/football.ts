import { createInsertSchema } from "drizzle-zod";
import { z } from "zod/v4";
import {
  date,
  doublePrecision,
  index,
  integer,
  jsonb,
  pgTable,
  serial,
  text,
  timestamp,
  uniqueIndex,
} from "drizzle-orm/pg-core";

export const footballMatchesTable = pgTable(
  "football_matches",
  {
    id: serial("id").primaryKey(),
    externalKey: text("external_key").notNull(),
    league: text("league").notNull(),
    season: text("season").notNull(),
    source: text("source").notNull(),
    sourceUpdatedAt: timestamp("source_updated_at", { withTimezone: true }),
    matchDate: date("match_date", { mode: "string" }).notNull(),
    kickoff: text("kickoff"),
    homeTeam: text("home_team").notNull(),
    awayTeam: text("away_team").notNull(),
    homeGoals: integer("home_goals"),
    awayGoals: integer("away_goals"),
    halfHomeGoals: integer("half_home_goals"),
    halfAwayGoals: integer("half_away_goals"),
    homeShots: integer("home_shots"),
    awayShots: integer("away_shots"),
    homeShotsOnTarget: integer("home_shots_on_target"),
    awayShotsOnTarget: integer("away_shots_on_target"),
    homeCorners: integer("home_corners"),
    awayCorners: integer("away_corners"),
    homeYellowCards: integer("home_yellow_cards"),
    awayYellowCards: integer("away_yellow_cards"),
    homeRedCards: integer("home_red_cards"),
    awayRedCards: integer("away_red_cards"),
    homeXg: doublePrecision("home_xg"),
    awayXg: doublePrecision("away_xg"),
    avgCloseHome: doublePrecision("avg_close_home"),
    avgCloseDraw: doublePrecision("avg_close_draw"),
    avgCloseAway: doublePrecision("avg_close_away"),
    avgCloseOver25: doublePrecision("avg_close_over25"),
    avgCloseUnder25: doublePrecision("avg_close_under25"),
  },
  (table) => [
    uniqueIndex("football_matches_external_key_idx").on(table.externalKey),
    index("football_matches_date_idx").on(table.matchDate),
    index("football_matches_home_team_idx").on(table.homeTeam),
    index("football_matches_away_team_idx").on(table.awayTeam),
  ],
);

export const footballDataSourcesTable = pgTable(
  "football_data_sources",
  {
    id: serial("id").primaryKey(),
    league: text("league").notNull(),
    season: text("season").notNull(),
    source: text("source").notNull(),
    status: text("status").notNull().default("pending"),
    attemptedAt: timestamp("attempted_at", { withTimezone: true }),
    dataUpdatedAt: timestamp("data_updated_at", { withTimezone: true }),
    matchCount: integer("match_count").notNull().default(0),
    errorText: text("error_text"),
    warningText: text("warning_text"),
    importVersion: integer("import_version"),
    backtest: jsonb("backtest").$type<{ key: string; value: unknown }>(),
  },
  (table) => [
    uniqueIndex("football_data_sources_league_season_idx").on(
      table.league,
      table.season,
    ),
  ],
);

export const footballPredictionsTable = pgTable(
  "football_predictions",
  {
    id: serial("id").primaryKey(),
    homeTeam: text("home_team").notNull(),
    awayTeam: text("away_team").notNull(),
    createdAt: timestamp("created_at", { withTimezone: true })
      .notNull()
      .defaultNow(),
    report: jsonb("report").$type<Record<string, unknown>>().notNull(),
  },
  (table) => [
    index("football_predictions_created_at_idx").on(table.createdAt),
    index("football_predictions_matchup_idx").on(
      table.homeTeam,
      table.awayTeam,
    ),
  ],
);

export const insertFootballMatchSchema = createInsertSchema(
  footballMatchesTable,
).omit({ id: true });
export const insertFootballPredictionSchema = createInsertSchema(
  footballPredictionsTable,
).omit({ id: true, createdAt: true });

export type InsertFootballMatch = z.infer<typeof insertFootballMatchSchema>;
export type FootballMatch = typeof footballMatchesTable.$inferSelect;
export type FootballDataSource = typeof footballDataSourcesTable.$inferSelect;
export type FootballPrediction = typeof footballPredictionsTable.$inferSelect;
