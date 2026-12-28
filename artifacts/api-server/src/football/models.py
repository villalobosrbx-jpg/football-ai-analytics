import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom, poisson
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


UNAVAILABLE = ["xG", "posesión", "lesiones", "córners por tiempo"]
LINES = [6.5, 7.5, 8.5, 9.5, 10.5, 11.5]
SOURCE_NOTE = "football-data.co.uk, CSV E0 de temporadas 2223–2627"


def clean_frame(records):
    frame = pd.DataFrame(records)
    if frame.empty:
        return frame
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce", utc=True)
    for col in [
        "homeGoals", "awayGoals", "halfHomeGoals", "halfAwayGoals",
        "homeShots", "awayShots", "homeShotsOnTarget", "awayShotsOnTarget",
        "homeCorners", "awayCorners", "homeYellowCards", "awayYellowCards",
        "homeRedCards", "awayRedCards",
    ]:
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame.dropna(subset=["date", "homeTeam", "awayTeam"]).sort_values("date").reset_index(drop=True)


def weighted_mean(values, dates, anchor, half_life=180):
    values = pd.to_numeric(values, errors="coerce")
    valid = values.notna()
    if not valid.any():
        return None
    age = (anchor - dates[valid]).dt.total_seconds().clip(lower=0) / 86400
    weights = np.exp2(-age.to_numpy() / half_life)
    return float(np.average(values[valid].to_numpy(dtype=float), weights=weights))


def team_rows(frame, team, venue, anchor):
    home = frame[frame["homeTeam"] == team]
    away = frame[frame["awayTeam"] == team]
    if venue == "home":
        selected, side = home, "home"
    elif venue == "away":
        selected, side = away, "away"
    else:
        selected = pd.concat([home, away]).sort_values("date")
        side = "all"
    if selected.empty and venue != "all":
        selected = pd.concat([home, away]).sort_values("date")
        side = "all"
    return selected, side


def side_values(frame, team, venue, anchor):
    selected, side = team_rows(frame, team, venue, anchor)
    if selected.empty:
        return {"n": 0}
    home_side = selected["homeTeam"].eq(team)
    away_side = selected["awayTeam"].eq(team)

    def mean_for(home_col, away_col, both=None):
        values = pd.Series(np.nan, index=selected.index, dtype=float)
        if side == "home":
            values = selected[home_col]
        elif side == "away":
            values = selected[away_col]
        else:
            values.loc[home_side] = selected.loc[home_side, home_col]
            values.loc[away_side] = selected.loc[away_side, away_col]
        return weighted_mean(values, selected["date"], anchor)

    result = {"n": int(len(selected))}
    pairs = {
        "gf": ("homeGoals", "awayGoals"),
        "ga": ("awayGoals", "homeGoals"),
        "cornersFor": ("homeCorners", "awayCorners"),
        "cornersAgainst": ("awayCorners", "homeCorners"),
        "shotsFor": ("homeShots", "awayShots"),
        "shotsAgainst": ("awayShots", "homeShots"),
        "shotsOnTargetFor": ("homeShotsOnTarget", "awayShotsOnTarget"),
        "shotsOnTargetAgainst": ("awayShotsOnTarget", "homeShotsOnTarget"),
        "yellowFor": ("homeYellowCards", "awayYellowCards"),
        "yellowAgainst": ("awayYellowCards", "homeYellowCards"),
        "redFor": ("homeRedCards", "awayRedCards"),
        "redAgainst": ("awayRedCards", "homeRedCards"),
        "halfFor": ("halfHomeGoals", "halfAwayGoals"),
        "halfAgainst": ("halfAwayGoals", "halfHomeGoals"),
    }
    for key, (home_col, away_col) in pairs.items():
        if home_col not in selected or away_col not in selected:
            result[key] = None
        else:
            result[key] = mean_for(home_col, away_col)
    return result


def league_rates(frame, anchor):
    return {
        "home": weighted_mean(frame["homeGoals"], frame["date"], anchor) or 1.35,
        "away": weighted_mean(frame["awayGoals"], frame["date"], anchor) or 1.10,
    }


def team_lambdas(frame, home_team, away_team, anchor):
    league = league_rates(frame, anchor)
    neutral = max(0.2, (league["home"] + league["away"]) / 2)
    advantage = float(np.clip(np.sqrt(league["home"] / max(0.2, league["away"])), 0.85, 1.25))
    home_stats = side_values(frame, home_team, "home", anchor)
    away_stats = side_values(frame, away_team, "away", anchor)
    home_attack = (home_stats.get("gf") or neutral) / neutral
    home_defense = (home_stats.get("ga") or neutral) / neutral
    away_attack = (away_stats.get("gf") or neutral) / neutral
    away_defense = (away_stats.get("ga") or neutral) / neutral
    lam_home = neutral * home_attack * away_defense * advantage
    lam_away = neutral * away_attack * home_defense / advantage
    return float(np.clip(lam_home, 0.08, 4.5)), float(np.clip(lam_away, 0.08, 4.5)), home_stats, away_stats, advantage


def dc_tau(home_goals, away_goals, lam_home, lam_away, rho):
    if home_goals == 0 and away_goals == 0:
        return max(0.05, 1 - lam_home * lam_away * rho)
    if home_goals == 0 and away_goals == 1:
        return max(0.05, 1 + lam_home * rho)
    if home_goals == 1 and away_goals == 0:
        return max(0.05, 1 + lam_away * rho)
    if home_goals == 1 and away_goals == 1:
        return max(0.05, 1 - rho)
    return 1.0


def fit_rho(frame, anchor):
    if len(frame) < 40:
        return -0.05
    rates = league_rates(frame, anchor)
    neutral = max(0.2, (rates["home"] + rates["away"]) / 2)
    home_goals = frame["homeGoals"].fillna(0).to_numpy(dtype=int)
    away_goals = frame["awayGoals"].fillna(0).to_numpy(dtype=int)
    # Estimate one competition-level low-score correction from the training window.
    lh = np.full(len(frame), rates["home"], dtype=float)
    la = np.full(len(frame), rates["away"], dtype=float)

    def objective(rho):
        correction = np.fromiter(
            (dc_tau(h, a, x, y, rho) for h, a, x, y in zip(home_goals, away_goals, lh, la)),
            dtype=float,
            count=len(frame),
        )
        return -float(np.log(np.clip(correction, 1e-8, None)).sum())

    result = minimize_scalar(objective, bounds=(-0.15, 0.15), method="bounded")
    return float(np.clip(result.x, -0.15, 0.15)) if result.success else -0.05


def score_grid(lh, la, rho, max_goals=8):
    matrix = np.outer(poisson.pmf(np.arange(max_goals + 1), lh), poisson.pmf(np.arange(max_goals + 1), la))
    for home_goals in (0, 1):
        for away_goals in (0, 1):
            matrix[home_goals, away_goals] *= dc_tau(home_goals, away_goals, lh, la, rho)
    total = matrix.sum()
    return matrix / total if total else matrix


def corner_model(frame, home_team, away_team, anchor):
    home = side_values(frame, home_team, "home", anchor)
    away = side_values(frame, away_team, "away", anchor)
    home_for = home.get("cornersFor")
    home_against = home.get("cornersAgainst")
    away_for = away.get("cornersFor")
    away_against = away.get("cornersAgainst")
    if any(value is None for value in [home_for, home_against, away_for, away_against]):
        return None, None, None, "no disponible", None
    expected_home = max(0.1, (home_for + away_against) / 2)
    expected_away = max(0.1, (away_for + home_against) / 2)
    totals = frame["homeCorners"].fillna(0) + frame["awayCorners"].fillna(0)
    valid = frame[frame["homeCorners"].notna() & frame["awayCorners"].notna()]
    values = (valid["homeCorners"] + valid["awayCorners"]).to_numpy(dtype=float)
    mean = float(np.mean(values)) if len(values) else None
    variance = float(np.var(values, ddof=1)) if len(values) > 1 else None
    if variance is not None and mean is not None and variance > mean + 0.15:
        dispersion = max(0.02, mean * mean / max(variance - mean, 0.02))
        probability = dispersion / (dispersion + mean)
        distribution = nbinom.pmf(np.arange(31), dispersion, probability)
        model_name = f"Binomial negativa (varianza {variance:.2f} > media {mean:.2f})"
    else:
        distribution = poisson.pmf(np.arange(31), expected_home + expected_away)
        model_name = "Poisson (dispersión no superior a la media)"
    distribution = np.asarray(distribution, dtype=float)
    distribution = distribution / distribution.sum()
    return expected_home, expected_away, distribution, model_name, len(values)


def expected_count(frame, columns, anchor):
    if any(column not in frame for column in columns):
        return None
    values = frame[columns].sum(axis=1, min_count=len(columns))
    return weighted_mean(values, frame["date"], anchor)


def poisson_tail(lam, line):
    cutoff = int(np.floor(line)) + 1
    return float(np.clip(1 - poisson.cdf(cutoff - 1, max(0.01, lam)), 0, 1))


def distribution_tail(distribution, line):
    cutoff = int(np.floor(line)) + 1
    return float(np.clip(distribution[cutoff:].sum(), 0, 1))


def result_probabilities(matrix):
    home_win = float(np.tril(matrix, -1).sum())
    draw = float(np.trace(matrix))
    away_win = float(np.triu(matrix, 1).sum())
    total = home_win + draw + away_win
    return np.array([home_win, draw, away_win]) / total


def make_market(market, selection, probability, sample_size, evidence, factors, limitations):
    if sample_size >= 250:
        confidence = "alta"
    elif sample_size >= 80:
        confidence = "media"
    else:
        confidence = "baja"
    return {
        "market": market,
        "selection": selection,
        "probability": float(np.clip(probability, 0, 1)),
        "confidence": confidence,
        "matchesUsed": int(sample_size),
        "evidence": evidence,
        "factors": factors,
        "limitations": limitations,
    }


def logistic_features(frame, home_team, away_team):
    histories = {}
    rows = []
    targets = []

    def current(team, venue, fallback):
        values = histories.get((team, venue), [])
        if not values:
            return fallback
        recent = values[-5:]
        return float(np.mean([x[0] for x in recent])), float(np.mean([x[1] for x in recent]))

    home_fallback = (1.35, 1.1)
    away_fallback = (1.1, 1.35)
    for row in frame.itertuples(index=False):
        hf, ha = current(row.homeTeam, "home", home_fallback)
        af, aa = current(row.awayTeam, "away", away_fallback)
        all_home, all_away = current(row.homeTeam, "all", home_fallback), current(row.awayTeam, "all", away_fallback)
        rows.append([hf, ha, af, aa, all_home[0] - all_home[1], all_away[0] - all_away[1]])
        if pd.notna(row.homeGoals) and pd.notna(row.awayGoals):
            targets.append("H" if row.homeGoals > row.awayGoals else "A" if row.homeGoals < row.awayGoals else "D")
        histories.setdefault((row.homeTeam, "home"), []).append((row.homeGoals, row.awayGoals))
        histories.setdefault((row.awayTeam, "away"), []).append((row.awayGoals, row.homeGoals))
        histories.setdefault((row.homeTeam, "all"), []).append((row.homeGoals, row.awayGoals))
        histories.setdefault((row.awayTeam, "all"), []).append((row.awayGoals, row.homeGoals))
    return rows, targets, histories


def train_logistic(frame):
    rows, targets, histories = logistic_features(frame, None, None)
    if len(rows) < 50 or len(set(targets)) < 3:
        return None, histories
    estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=17))
    estimator.fit(np.asarray(rows, dtype=float), np.asarray(targets))
    return estimator, histories


def current_logistic_feature(home_team, away_team, histories):
    def recent(team, venue, fallback):
        values = histories.get((team, venue), [])
        return tuple(np.mean(values[-5:], axis=0)) if values else fallback
    hf, ha = recent(home_team, "home", (1.35, 1.1))
    af, aa = recent(away_team, "away", (1.1, 1.35))
    hgf, hga = recent(home_team, "all", (1.35, 1.1))
    agf, aga = recent(away_team, "all", (1.1, 1.35))
    return np.asarray([[hf, ha, af, aa, hgf - hga, agf - aga]], dtype=float)


def report_for(frame, home_team, away_team, anchor):
    if frame.empty:
        raise ValueError("No hay partidos históricos importados.")
    teams = set(frame["homeTeam"]).union(set(frame["awayTeam"]))
    canonical = {name.casefold(): name for name in teams}
    home_team = canonical.get(home_team.casefold(), home_team)
    away_team = canonical.get(away_team.casefold(), away_team)
    if home_team == away_team:
        raise ValueError("El equipo local y visitante deben ser distintos.")
    if home_team not in teams or away_team not in teams:
        raise ValueError("Uno o ambos equipos no aparecen en los datos importados.")

    lh, la, home_stats, away_stats, advantage = team_lambdas(frame, home_team, away_team, anchor)
    rho = fit_rho(frame, anchor)
    matrix = score_grid(lh, la, rho)
    poisson_1x2 = result_probabilities(matrix)
    logistic, histories = train_logistic(frame)
    blended_1x2 = poisson_1x2.copy()
    logistic_note = "Regresión logística no disponible: muestra insuficiente o falta alguna clase de resultado."
    if logistic is not None:
        prediction = logistic.predict_proba(current_logistic_feature(home_team, away_team, histories))[0]
        classes = list(logistic.classes_)
        logistic_probs = np.array([prediction[classes.index(label)] if label in classes else 0 for label in ["H", "D", "A"]])
        if logistic_probs.sum() > 0:
            blended_1x2 = (poisson_1x2 + logistic_probs) / 2
            logistic_note = "1X2 combina Poisson Dixon–Coles y regresión logística (promedio 50/50); la segunda solo se usa con muestra suficiente."

    goals = np.arange(matrix.shape[0])
    total_goal_probs = matrix.sum(axis=0)
    total_goal_probs = np.array([sum(matrix[h, a] for h in range(matrix.shape[0]) for a in range(matrix.shape[1]) if h + a == total) for total in goals])
    btts = float(sum(matrix[h, a] for h in range(1, matrix.shape[0]) for a in range(1, matrix.shape[1])))
    rho_text = f"Dixon–Coles corrige marcadores 0–0, 0–1, 1–0 y 1–1 (rho={rho:.3f}, estimado con entrenamiento histórico)."
    sample_size = len(frame)
    factors = [
        f"Localía: factor estimado {advantage:.2f} a partir de goles locales y visitantes de la competición.",
        "Ataque y defensa combinan promedios por sede con ponderación temporal de semivida 180 días.",
        rho_text,
    ]
    limitations = [
        "La confianza indica tamaño de muestra, no certeza del resultado.",
        "No se incluyen xG, posesión, lesiones ni córners por tiempo porque no existen en estas fuentes.",
        "Modelo exploratorio; no es consejo ni recomendación de apuestas.",
    ]
    evidence = [
        f"Fuente: {SOURCE_NOTE}.",
        f"{home_team} como local: {home_stats.get('n', 0)} partidos usados.",
        f"{away_team} como visitante: {away_stats.get('n', 0)} partidos usados.",
    ]
    markets = []
    for label, idx in [("Local", 0), ("Empate", 1), ("Visitante", 2)]:
        markets.append(make_market("1X2", label, blended_1x2[idx], sample_size, evidence, factors, limitations))
    for selection, probability in [
        ("Local o empate", blended_1x2[0] + blended_1x2[1]),
        ("Local o visitante", blended_1x2[0] + blended_1x2[2]),
        ("Empate o visitante", blended_1x2[1] + blended_1x2[2]),
    ]:
        markets.append(make_market("Doble oportunidad", selection, probability, sample_size, evidence, factors, limitations))
    local_dnb = blended_1x2[0] / max(1e-9, blended_1x2[0] + blended_1x2[2])
    away_dnb = blended_1x2[2] / max(1e-9, blended_1x2[0] + blended_1x2[2])
    markets.extend([
        make_market("Draw No Bet", "Local (empate excluido)", local_dnb, sample_size, evidence, factors, limitations),
        make_market("Draw No Bet", "Visitante (empate excluido)", away_dnb, sample_size, evidence, factors, limitations),
    ])

    for line in [0.5, 1.5, 2.5, 3.5]:
        over = float(sum(total_goal_probs[int(np.floor(line)) + 1:]))
        markets.append(make_market("Total de goles", f"Más de {line}", over, sample_size, evidence, factors, limitations))
        markets.append(make_market("Total de goles", f"Menos de {line}", 1 - over, sample_size, evidence, factors, limitations))
    home_goal_margin = matrix.sum(axis=1)
    away_goal_margin = matrix.sum(axis=0)
    for label, values in [("Goles local", home_goal_margin), ("Goles visitante", away_goal_margin)]:
        for line in [0.5, 1.5, 2.5]:
            over = float(values[int(np.floor(line)) + 1:].sum())
            markets.append(make_market(label, f"Más de {line}", over, sample_size, evidence, factors, limitations))
    markets.extend([
        make_market("Ambos marcan", "Sí", btts, sample_size, evidence, factors, limitations),
        make_market("Ambos marcan", "No", 1 - btts, sample_size, evidence, factors, limitations),
    ])

    ht_h = expected_count(frame, ["halfHomeGoals"], anchor)
    ht_a = expected_count(frame, ["halfAwayGoals"], anchor)
    if ht_h is not None and ht_a is not None:
        ht = score_grid(max(0.05, ht_h), max(0.05, ht_a), rho=0, max_goals=5)
        ht_probs = result_probabilities(ht)
        for label, idx in [("Local al descanso", 0), ("Empate al descanso", 1), ("Visitante al descanso", 2)]:
            markets.append(make_market("Resultado al descanso", label, ht_probs[idx], sample_size, evidence, factors, limitations))

    corner_home, corner_away, corner_distribution, corner_name, corner_n = corner_model(frame, home_team, away_team, anchor)
    if corner_distribution is not None:
        for line in LINES:
            over = distribution_tail(corner_distribution, line)
            corner_evidence = evidence + [f"Córners modelados con {corner_n} partidos con conteo disponible."]
            corner_factors = factors + [f"Selección de distribución: {corner_name}."]
            markets.append(make_market("Córners totales", f"Más de {line}", over, corner_n, corner_evidence, corner_factors, limitations))
            markets.append(make_market("Córners totales", f"Menos de {line}", 1 - over, corner_n, corner_evidence, corner_factors, limitations))

    cards = expected_count(frame, ["homeYellowCards", "awayYellowCards"], anchor)
    if cards is not None:
        cards += expected_count(frame, ["homeRedCards", "awayRedCards"], anchor) or 0
        for line in [2.5, 3.5, 4.5, 5.5]:
            over = poisson_tail(cards, line)
            markets.append(make_market("Tarjetas totales", f"Más de {line}", over, sample_size, evidence, factors, limitations))
            markets.append(make_market("Tarjetas totales", f"Menos de {line}", 1 - over, sample_size, evidence, factors, limitations))
    shots = expected_count(frame, ["homeShots", "awayShots"], anchor)
    if shots is not None:
        for line in [18.5, 20.5, 22.5, 24.5]:
            over = poisson_tail(shots, line)
            markets.append(make_market("Tiros totales", f"Más de {line}", over, sample_size, evidence, factors, limitations))
            markets.append(make_market("Tiros totales", f"Menos de {line}", 1 - over, sample_size, evidence, factors, limitations))

    rng = np.random.default_rng(2031)
    simulations = 10000
    sim_home = rng.poisson(lh, simulations)
    sim_away = rng.poisson(la, simulations)
    sim_total_corners = rng.choice(np.arange(len(corner_distribution)), size=simulations, p=corner_distribution) if corner_distribution is not None else None
    monte_carlo = f"Monte Carlo: {simulations:,} escenarios reproducibles; media de goles simulada {sim_home.mean():.2f}–{sim_away.mean():.2f}."
    if sim_total_corners is not None:
        monte_carlo += f" Media de córners simulada {sim_total_corners.mean():.2f}."
    full_goals = matrix[:7, :7].tolist()
    corner_rows = (
        [{"totalCorners": int(i), "probability": float(p)} for i, p in enumerate(corner_distribution)]
        if corner_distribution is not None else []
    )
    return {
        "homeTeam": home_team,
        "awayTeam": away_team,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "dataSource": SOURCE_NOTE,
        "matchesUsed": sample_size,
        "expectedHomeGoals": lh,
        "expectedAwayGoals": la,
        "countProjections": {
            "expectedCards": cards,
            "expectedShots": shots,
            "expectedHomeCorners": corner_home,
            "expectedAwayCorners": corner_away,
            "cornerModel": corner_name,
            "expectedHalfTimeHomeGoals": ht_h,
            "expectedHalfTimeAwayGoals": ht_a,
        },
        "markets": markets,
        "goalGrid": full_goals,
        "cornerDistribution": corner_rows,
        "unavailableMetrics": UNAVAILABLE,
        "modelNotes": [logistic_note, monte_carlo, "Poisson de goles con tasas ataque/defensa, sede y corrección Dixon–Coles; resultados recalibrados por truncamiento del marcador a 0–8."],
    }


def frame_before(frame, date_value):
    when = pd.to_datetime(date_value, utc=True, errors="coerce")
    if pd.isna(when):
        return frame.iloc[0:0]
    return frame[frame["date"] < when]


def evaluate_binary(probabilities, outcomes, market):
    if not probabilities:
        return {"market": market, "brierScore": None, "logLoss": None, "sampleSize": 0, "calibration": []}
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(outcomes, dtype=float)
    bins = []
    for low, high in zip(np.linspace(0, 1, 6)[:-1], np.linspace(0, 1, 6)[1:]):
        mask = (p >= low) & (p < high if high < 1 else p <= high)
        if mask.any():
            bins.append({
                "range": f"{low:.1f}–{high:.1f}",
                "predicted": float(p[mask].mean()),
                "observed": float(y[mask].mean()),
                "count": int(mask.sum()),
            })
    return {
        "market": market,
        "brierScore": float(np.mean((p - y) ** 2)),
        "logLoss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "sampleSize": int(len(p)),
        "calibration": bins,
    }


def backtest(records):
    full = clean_frame(records)
    full = full.dropna(subset=["homeGoals", "awayGoals"])
    if len(full) < 80:
        return {
            "method": "Sin prueba disponible: se necesitan al menos 80 partidos finalizados.",
            "dataSource": SOURCE_NOTE,
            "evaluatedMatches": 0,
            "metrics": [],
            "note": "No se fabrican métricas de validación cuando falta una muestra temporal suficiente.",
        }
    split = int(len(full) * 0.8)
    train = full.iloc[:split].copy()
    holdout = full.iloc[split:].copy()
    if train.empty or holdout.empty:
        return {"method": "Muestra temporal insuficiente.", "dataSource": SOURCE_NOTE, "evaluatedMatches": 0, "metrics": [], "note": "Sin resultados evaluables."}
    anchor = holdout.iloc[0]["date"]
    logistic, histories = train_logistic(train)
    outcomes_1x2, probs_1x2 = [], []
    btts_probs, btts_outcomes = [], []
    corner_probs, corner_outcomes = [], []
    for row in holdout.itertuples(index=False):
        lh, la, _, _, _ = team_lambdas(train, row.homeTeam, row.awayTeam, anchor)
        matrix = score_grid(lh, la, fit_rho(train, anchor))
        p = result_probabilities(matrix)
        if logistic is not None:
            prediction = logistic.predict_proba(current_logistic_feature(row.homeTeam, row.awayTeam, histories))[0]
            classes = list(logistic.classes_)
            lp = np.array([prediction[classes.index(label)] if label in classes else 0 for label in ["H", "D", "A"]])
            if lp.sum():
                p = (p + lp) / 2
        actual = 0 if row.homeGoals > row.awayGoals else 2 if row.homeGoals < row.awayGoals else 1
        outcomes_1x2.append(actual)
        probs_1x2.append(p)
        btts_probs.append(float(sum(matrix[h, a] for h in range(1, matrix.shape[0]) for a in range(1, matrix.shape[1]))))
        btts_outcomes.append(int(row.homeGoals > 0 and row.awayGoals > 0))
        if pd.notna(row.homeCorners) and pd.notna(row.awayCorners):
            c_home, c_away, dist, _, _ = corner_model(train, row.homeTeam, row.awayTeam, anchor)
            if dist is not None:
                corner_probs.append(distribution_tail(dist, 8.5))
                corner_outcomes.append(int(row.homeCorners + row.awayCorners >= 9))
    if probs_1x2:
        p_arr = np.asarray(probs_1x2)
        y_arr = np.asarray(outcomes_1x2, dtype=int)
        multiclass_brier = float(np.mean(np.sum((p_arr - np.eye(3)[y_arr]) ** 2, axis=1)))
        class_prob = np.clip(p_arr[np.arange(len(y_arr)), y_arr], 1e-6, 1)
        top_home = evaluate_binary(p_arr[:, 0].tolist(), (y_arr == 0).astype(int).tolist(), "1X2 · Local")
        one_x_two = {
            "market": "1X2 · Brier multiclase",
            "brierScore": multiclass_brier,
            "logLoss": float(-np.mean(np.log(class_prob))),
            "sampleSize": int(len(y_arr)),
            "calibration": top_home["calibration"],
        }
    else:
        one_x_two = {"market": "1X2 · Brier multiclase", "brierScore": None, "logLoss": None, "sampleSize": 0, "calibration": []}
    return {
        "method": "Corte cronológico 80/20: entrenamiento con partidos previos al inicio del bloque de prueba; ningún resultado de prueba se incorpora al modelo.",
        "dataSource": SOURCE_NOTE,
        "evaluatedMatches": int(len(holdout)),
        "metrics": [
            one_x_two,
            evaluate_binary(btts_probs, btts_outcomes, "Ambos marcan · Sí"),
            evaluate_binary(corner_probs, corner_outcomes, "Córners · Más de 8.5"),
        ],
        "note": "Las métricas del bloque final son evaluación fuera de muestra; calibración en intervalos de 0.2. Brier multiclase suma las tres clases.",
    }


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "analyze"
    payload = json.load(sys.stdin)
    if mode == "backtest":
        result = backtest(payload["matches"])
    else:
        frame = clean_frame(payload["matches"])
        frame = frame.dropna(subset=["homeGoals", "awayGoals"])
        home = payload["homeTeam"]
        away = payload["awayTeam"]
        anchor = pd.Timestamp.now(tz="UTC")
        result = report_for(frame, home, away, anchor)
    sys.stdout.write(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.stderr.write(f"{type(error).__name__}: {error}\n")
        sys.exit(1)
