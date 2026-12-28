"""Modelos estadísticos. Entrada JSON por stdin, salida JSON por stdout.

Modos: analyze | team | backtest. Solo usa los partidos que recibe.
"""
import json
import sys
import zlib
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom, poisson
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LEAGUE = "Premier League"
SOURCE = "football-data.co.uk (CSV E0)"
# (semivida en días, contracción, umbral varianza/media para binomial negativa)
# Se eligen con tune.py usando solo 2023/24 y 2024/25.
PARAMS = {
    "goals": (365.0, 5.0, None),
    "half": (1460.0, 10.0, None),
    "corners": (180.0, 40.0, 1.05),
    "shots": (90.0, 10.0, 1.0),
    "cards": (90.0, 20.0, 1.05),
}
TUNING_SEASONS = ["2324", "2425"]
BOOTSTRAP = 200
GRID = 11  # goles 0..10 por equipo
CORNER_LINES = [6.5, 7.5, 8.5, 9.5, 10.5, 11.5]
CARD_LINES = [2.5, 3.5, 4.5, 5.5]
SHOT_LINES = [20.5, 22.5, 24.5, 26.5]
SKILL_YES = "supera la media histórica"
SKILL_NO = "sin ventaja demostrada"
ODDS = ["avgCloseHome", "avgCloseDraw", "avgCloseAway", "avgCloseOver25", "avgCloseUnder25"]
UNAVAILABLE = ["posesión", "lesiones", "córners por tiempo", "xG (el CSV solo lo trae en algunas temporadas; no se usa en los modelos)"]
METRICS = {
    "goals": ("homeGoals", "awayGoals"),
    "half": ("halfHomeGoals", "halfAwayGoals"),
    "corners": ("homeCorners", "awayCorners"),
    "shots": ("homeShots", "awayShots"),
    "cards": ("homeCards", "awayCards"),
}


def prepare(records):
    frame = pd.DataFrame(records)
    if frame.empty:
        raise ValueError("No hay partidos históricos importados. Revisa el estado de las fuentes.")
    numeric = [c for pair in METRICS.values() for c in pair if not c.endswith("Cards")]
    numeric += ["homeYellowCards", "awayYellowCards", "homeRedCards", "awayRedCards", "homeShotsOnTarget", "awayShotsOnTarget"]
    for col in numeric:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["homeCards"] = frame["homeYellowCards"] + frame["homeRedCards"]
    frame["awayCards"] = frame["awayYellowCards"] + frame["awayRedCards"]
    frame["day"] = pd.to_datetime(frame["date"])
    frame = frame.dropna(subset=["homeGoals", "awayGoals"])
    return frame.sort_values(["day", "homeTeam"]).reset_index(drop=True)


class Model:
    """Todo lo que se estima usa exclusivamente `train` y la fecha `anchor`."""

    def __init__(self, train, anchor, params=None, logistic=True):
        self.params = params or PARAMS
        self.n = len(train)
        self.home = train["homeTeam"].to_numpy()
        self.away = train["awayTeam"].to_numpy()
        self.teams = sorted(set(self.home) | set(self.away))
        age = (anchor - train["day"]).dt.days.clip(lower=0).to_numpy(dtype=float)
        self.w = {k: np.exp2(-age / self.params[k][0]) for k in METRICS}
        self.values = {k: (train[h].to_numpy(dtype=float), train[a].to_numpy(dtype=float)) for k, (h, a) in METRICS.items()}
        self.league = {}
        self.moments = {}
        for key, (h, a) in self.values.items():
            ok = ~np.isnan(h) & ~np.isnan(a)
            if not ok.any():
                continue
            w = self.w[key][ok]
            self.league[key] = (np.dot(w, h[ok]) / w.sum(), np.dot(w, a[ok]) / w.sum())
            total = h[ok] + a[ok]
            self.moments[key] = (float(total.mean()), float(total.var(ddof=1)) if len(total) > 1 else 0.0)
        self.index = {t: (np.flatnonzero(self.home == t), np.flatnonzero(self.away == t)) for t in self.teams}
        self._cache = {}
        self.rho = self._fit_rho()
        self.logistic = None
        if logistic:
            self._fit_logistic(train)
        outcome = self._outcomes(*self.values["goals"])
        self.base_rates = np.array([(outcome == i).mean() for i in range(3)])

    def alpha(self, key, threshold=None):
        mean, var = self.moments[key]
        limit = self.params[key][2] if threshold is None else threshold
        return (var - mean) / mean**2 if mean > 0 and var > mean * limit else 0.0

    # ---- tasas por equipo ----
    def rates(self, key, team, side):
        """(a favor, en contra, partidos, peso efectivo) con contracción a la media de la liga."""
        cache_key = (key, team, side)
        if cache_key not in self._cache:
            idx = self.index.get(team, (np.array([], int), np.array([], int)))[0 if side == "home" else 1]
            h, a = self.values[key]
            mine, theirs = (h, a) if side == "home" else (a, h)
            idx = idx[~np.isnan(mine[idx]) & ~np.isnan(theirs[idx])]
            weights = self.w[key][idx]
            shrink = self.params[key][1]
            prior_for, prior_against = self.league[key] if side == "home" else self.league[key][::-1]
            total = weights.sum()
            self._cache[cache_key] = (
                (np.dot(weights, mine[idx]) + shrink * prior_for) / (total + shrink),
                (np.dot(weights, theirs[idx]) + shrink * prior_against) / (total + shrink),
                len(idx),
                float(total),
            )
        return self._cache[cache_key]

    def expected(self, key, home, away):
        if key not in self.league:
            return None
        league_home, league_away = self.league[key]
        h_for, h_against, *_ = self.rates(key, home, "home")
        a_for, a_against, *_ = self.rates(key, away, "away")
        lam_home = h_for * a_against / max(league_home, 1e-6)
        lam_away = a_for * h_against / max(league_away, 1e-6)
        return float(np.clip(lam_home, 0.05, 40)), float(np.clip(lam_away, 0.05, 40))

    def count_dist(self, key, mean, size=61, threshold=None):
        alpha = self.alpha(key, threshold)
        k = np.arange(size)
        if alpha > 0:
            r = 1 / alpha
            dist = nbinom.pmf(k, r, r / (r + mean))
        else:
            dist = poisson.pmf(k, mean)
        return dist / dist.sum()

    def dist_name(self, key):
        mean, var = self.moments[key]
        alpha = self.alpha(key)
        kind = "Binomial negativa" if alpha > 0 else "Poisson"
        return f"{kind} (en la liga: media {mean:.2f}, varianza {var:.2f})"

    # ---- Dixon-Coles ----
    def _fit_rho(self):
        h, a = self.values["goals"]
        lams = np.array([self.expected("goals", x, y) for x, y in zip(self.home, self.away)])
        lh, la = lams[:, 0], lams[:, 1]
        m00, m01 = (h == 0) & (a == 0), (h == 0) & (a == 1)
        m10, m11 = (h == 1) & (a == 0), (h == 1) & (a == 1)

        def objective(rho):
            tau = np.ones(len(h))
            tau[m00] = 1 - lh[m00] * la[m00] * rho
            tau[m01] = 1 + lh[m01] * rho
            tau[m10] = 1 + la[m10] * rho
            tau[m11] = 1 - rho
            return -float(np.dot(self.w["goals"], np.log(np.clip(tau, 1e-6, None))))

        return float(minimize_scalar(objective, bounds=(-0.15, 0.15), method="bounded").x)

    def grid(self, lh, la, rho):
        matrix = np.outer(poisson.pmf(np.arange(GRID), lh), poisson.pmf(np.arange(GRID), la))
        matrix[0, 0] *= max(1e-6, 1 - lh * la * rho)
        matrix[0, 1] *= max(1e-6, 1 + lh * rho)
        matrix[1, 0] *= max(1e-6, 1 + la * rho)
        matrix[1, 1] *= max(1e-6, 1 - rho)
        return matrix / matrix.sum()

    # ---- regresión logística (segundo modelo 1X2) ----
    @staticmethod
    def _outcomes(h, a):
        return np.where(h > a, 0, np.where(h == a, 1, 2))

    @staticmethod
    def _features(history, home, away):
        def recent(key, fallback):
            values = history.get(key)
            return np.mean(values[-n_recent:], axis=0) if values else np.array(fallback)

        n_recent = 8
        hv = recent((home, "home"), (1.5, 1.2))
        av = recent((away, "away"), (1.2, 1.5))
        ho = recent((home, "all"), (1.35, 1.35))
        ao = recent((away, "all"), (1.35, 1.35))
        return [*hv, *av, ho[0] - ho[1], ao[0] - ao[1]]

    def _fit_logistic(self, train):
        history, rows, targets = {}, [], []
        for r in train.itertuples(index=False):
            rows.append(self._features(history, r.homeTeam, r.awayTeam))
            targets.append(0 if r.homeGoals > r.awayGoals else 1 if r.homeGoals == r.awayGoals else 2)
            for key, pair in (
                ((r.homeTeam, "home"), (r.homeGoals, r.awayGoals)),
                ((r.homeTeam, "all"), (r.homeGoals, r.awayGoals)),
                ((r.awayTeam, "away"), (r.awayGoals, r.homeGoals)),
                ((r.awayTeam, "all"), (r.awayGoals, r.homeGoals)),
            ):
                history.setdefault(key, []).append(pair)
        self.history = history
        if len(rows) >= 150 and len(set(targets)) == 3:
            self.logistic = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000))
            self.logistic.fit(np.array(rows), np.array(targets))

    # ---- predicción ----
    def predict(self, home, away):
        lh, la = self.expected("goals", home, away)
        matrix = self.grid(lh, la, self.rho)
        p_pois = np.array([np.tril(matrix, -1).sum(), np.trace(matrix), np.triu(matrix, 1).sum()])
        p_log = None
        p = p_pois
        if self.logistic is not None:
            p_log = self.logistic.predict_proba(np.array([self._features(self.history, home, away)]))[0]

        markets = []  # (grupo, mercado, selección, probabilidad)
        add = lambda group, market, selection, prob: markets.append((group, market, selection, float(np.clip(prob, 0, 1))))
        for i, label in enumerate(["Local", "Empate", "Visitante"]):
            add("goals", "1X2", label, p[i])
        if p_log is not None:
            for i, label in enumerate(["Local", "Empate", "Visitante"]):
                add("logistic", "1X2 segundo modelo (logística)", label, p_log[i])
        add("goals", "Doble oportunidad", "Local o empate", p[0] + p[1])
        add("goals", "Doble oportunidad", "Local o visitante", p[0] + p[2])
        add("goals", "Doble oportunidad", "Empate o visitante", p[1] + p[2])
        add("goals", "Draw No Bet", "Local (empate excluido)", p[0] / (p[0] + p[2]))
        add("goals", "Draw No Bet", "Visitante (empate excluido)", p[2] / (p[0] + p[2]))
        totals = np.add.outer(np.arange(GRID), np.arange(GRID))
        for line in [0.5, 1.5, 2.5, 3.5]:
            over = matrix[totals > line].sum()
            add("goals", "Total de goles", f"Más de {line}", over)
            add("goals", "Total de goles", f"Menos de {line}", 1 - over)
        for market, marginal in [("Goles del local", matrix.sum(axis=1)), ("Goles del visitante", matrix.sum(axis=0))]:
            for line in [0.5, 1.5, 2.5, 3.5]:
                over = marginal[np.arange(GRID) > line].sum()
                add("goals", market, f"Más de {line}", over)
                add("goals", market, f"Menos de {line}", 1 - over)
        btts = matrix[1:, 1:].sum()
        add("goals", "Ambos marcan", "Sí", btts)
        add("goals", "Ambos marcan", "No", 1 - btts)

        half = self.expected("half", home, away)
        if half:
            hm = self.grid(half[0], half[1], 0.0)
            for label, prob in zip(["Local", "Empate", "Visitante"], [np.tril(hm, -1).sum(), np.trace(hm), np.triu(hm, 1).sum()]):
                add("half", "Resultado al descanso", label, prob)

        dists, expected = {}, {}
        for key, market, lines in [("corners", "Córners totales", CORNER_LINES), ("cards", "Tarjetas totales", CARD_LINES), ("shots", "Tiros totales", SHOT_LINES)]:
            pair = self.expected(key, home, away)
            if not pair:
                continue
            expected[key] = pair
            dists[key] = self.count_dist(key, sum(pair))
            for line in lines:
                over = dists[key][np.arange(len(dists[key])) > line].sum()
                add(key, market, f"Más de {line}", over)
                add(key, market, f"Menos de {line}", 1 - over)
        return {"lambdas": (lh, la), "half": half, "matrix": matrix, "p": p, "p_pois": p_pois, "p_log": p_log, "markets": markets, "dists": dists, "expected": expected}


def sample_level(effective):
    return "alta" if effective >= 10 else "media" if effective >= 5 else "baja"


def pct(p):
    """Nunca muestra 0 % ni 100 %."""
    return "<0.1 %" if p < 0.001 else ">99.9 %" if p > 0.999 else f"{p * 100:.1f} %"


def skill_key(market, selection):
    """La selección complementaria tiene exactamente el mismo Brier."""
    if selection.startswith("Menos"):
        selection = "Más" + selection[len("Menos"):]
    if market == "Ambos marcan":
        selection = "Sí"
    return f"{market} · {selection}"


def scenarios(matrix):
    totals = np.add.outer(np.arange(GRID), np.arange(GRID))
    both = np.zeros((GRID, GRID), bool)
    both[1:, 1:] = True
    return matrix[both & (totals > 2)].sum()


def bootstrap(train, anchor, home, away):
    """Percentiles 2,5–97,5 remuestreando los partidos de entrenamiento.
    La regresión logística no se reajusta."""
    rng = np.random.default_rng(zlib.crc32(f"boot|{home}|{away}".encode()))
    probs, corners, grids, combined = {}, [], [], []
    for _ in range(BOOTSTRAP):
        sample = train.take(np.sort(rng.integers(0, len(train), len(train))))
        model = Model(sample, anchor, logistic=False)
        out = model.predict(home, away)
        for _, market, selection, prob in out["markets"]:
            probs.setdefault((market, selection), []).append(prob)
        if "corners" in out["dists"]:
            corners.append(out["dists"]["corners"])
        grids.append(out["matrix"].ravel())
        combined.append(scenarios(out["matrix"]))
    interval = lambda x: np.percentile(x, [2.5, 97.5], axis=0)
    return {k: interval(v) for k, v in probs.items()}, interval(np.array(corners)) if corners else None, interval(np.array(grids)), interval(combined)


def resolve(frame, name):
    teams = {t.casefold(): t for t in set(frame["homeTeam"]) | set(frame["awayTeam"])}
    if name.casefold() not in teams:
        raise ValueError(f"El equipo «{name}» no aparece en los datos importados.")
    return teams[name.casefold()]


def last_played(frame, team):
    return frame[(frame["homeTeam"] == team) | (frame["awayTeam"] == team)]["day"].max()


def analyze(payload):
    frame = prepare(payload["matches"])
    home, away = resolve(frame, payload["homeTeam"]), resolve(frame, payload["awayTeam"])
    if home == away:
        raise ValueError("El equipo local y el visitante deben ser distintos.")
    today = pd.Timestamp(date.today())
    train = frame[frame["day"] <= today].reset_index(drop=True)
    model = Model(train, today)
    out = model.predict(home, away)
    ranges, corner_range, grid_range, combined_range = bootstrap(train, today, home, away)
    skill = payload.get("skill") or {}

    def sample(group):
        key = "goals" if group == "logistic" else group
        h = model.rates(key, home, "home")
        a = model.rates(key, away, "away")
        return h[2] + a[2], h[3] + a[3], sample_level(min(h[3], a[3]))

    stale = []
    for team in (home, away):
        days = (today - last_played(frame, team)).days
        if days > 120:
            stale.append(f"{team} no tiene partidos de Premier League en los últimos {days} días: datos antiguos.")

    def evidence(group):
        if group == "logistic":
            return ["Regresión logística sobre goles a favor y en contra de los últimos 8 partidos de cada equipo (general y por sede)."]
        label = {"goals": "goles", "half": "goles al descanso", "corners": "córners", "cards": "tarjetas", "shots": "tiros"}[group]
        h = model.rates(group, home, "home")
        a = model.rates(group, away, "away")
        lg = model.league[group]
        return [
            f"{home} en casa ({h[2]} partidos, {h[3]:.1f} efectivos): {label} a favor {h[0]:.2f}, en contra {h[1]:.2f} (ponderado).",
            f"{away} fuera ({a[2]} partidos, {a[3]:.1f} efectivos): {label} a favor {a[0]:.2f}, en contra {a[1]:.2f} (ponderado).",
            f"Media de la liga local/visitante: {lg[0]:.2f} / {lg[1]:.2f}.",
        ]

    common = ["Alineaciones, lesiones y sanciones (no incluidas).", "Expulsiones, cambios de entrenador, calendario y clima."]
    method = {
        "logistic": ["Segundo modelo de 1X2, independiente del Poisson; se muestra para contrastar. Sin rango."],
        "goals": [f"Poisson de ataque/defensa con corrección Dixon-Coles (rho {model.rho:.3f})."],
        "half": ["Poisson sobre goles al descanso, sin corrección Dixon-Coles."],
    }
    for key in out["dists"]:
        method[key] = [f"Modelo de conteo: {model.dist_name(key)}."]

    limitations = [
        "Es una estimación, no una certeza ni una recomendación de apuesta.",
        "La muestra reciente mide cuántos datos hay, no la probabilidad de acertar.",
        "El rango refleja la variación al remuestrear los partidos; no es una garantía ni cubre errores del modelo.",
        *stale,
    ]
    if min(model.rates("goals", home, "home")[2], model.rates("goals", away, "away")[2]) < 10:
        limitations.append("Muestra corta (equipo recién ascendido o poco visto): la estimación se acerca a la media de la liga y puede sobrevalorarlo.")

    markets = []
    for group, market, selection, prob in out["markets"]:
        total, effective, level = sample(group)
        interval = None if group == "logistic" else ranges.get((market, selection))
        markets.append({
            "market": market, "selection": selection, "probability": prob,
            "recentSample": "baja" if stale else level,
            "matchesUsed": total, "effectiveMatches": effective,
            "rangeLow": None if interval is None else float(interval[0]),
            "rangeHigh": None if interval is None else float(interval[1]),
            "validation": skill.get(skill_key(market, selection), "validación no disponible"),
            "evidence": evidence(group), "factors": method[group] + common, "limitations": limitations,
        })

    rng = np.random.default_rng(zlib.crc32(f"{home}|{away}".encode()))
    sims = 20000
    flat = rng.choice(GRID * GRID, size=sims, p=out["matrix"].ravel())
    sh, sa = np.divmod(flat, GRID)
    scores, counts = np.unique(flat, return_counts=True)
    top = ", ".join(
        f"{s // GRID}-{s % GRID} {pct(c / sims)} (rango {pct(grid_range[0][s])} a {pct(grid_range[1][s])})"
        for s, c in sorted(zip(scores, counts), key=lambda x: -x[1])[:5]
    )
    notes = [
        f"Monte Carlo ({sims:,} simulaciones de goles): marcadores más frecuentes {top}.",
        f"Escenario simulado «ambos marcan y más de 2.5 goles»: {pct(((sh > 0) & (sa > 0) & (sh + sa > 2)).mean())} (rango {pct(combined_range[0])} a {pct(combined_range[1])}).",
        f"Rangos: percentiles 2,5 a 97,5 de {BOOTSTRAP} remuestreos de los partidos de entrenamiento; no son una garantía.",
        f"Ponderación temporal de goles: un partido pesa la mitad cada {int(PARAMS['goals'][0])} días.",
    ]
    if "corners" in out["dists"]:
        sim = rng.choice(len(out["dists"]["corners"]), size=sims, p=out["dists"]["corners"])
        notes.append(f"Córners simulados: el 80% central queda entre {int(np.quantile(sim, 0.1))} y {int(np.quantile(sim, 0.9))}.")

    expected = out["expected"]
    return {
        "homeTeam": home, "awayTeam": away, "league": LEAGUE,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "dataSource": SOURCE, "dataUpdatedAt": payload.get("dataUpdatedAt"),
        "matchesUsed": sample("goals")[0],
        "effectiveMatches": sample("goals")[1],
        "expectedHomeGoals": out["lambdas"][0], "expectedAwayGoals": out["lambdas"][1],
        "countProjections": {
            "expectedCards": float(sum(expected["cards"])) if "cards" in expected else None,
            "expectedShots": float(sum(expected["shots"])) if "shots" in expected else None,
            "expectedHomeCorners": expected["corners"][0] if "corners" in expected else None,
            "expectedAwayCorners": expected["corners"][1] if "corners" in expected else None,
            "cornerModel": model.dist_name("corners") if "corners" in expected else "no disponible",
            "expectedHalfTimeHomeGoals": out["half"][0] if out["half"] else None,
            "expectedHalfTimeAwayGoals": out["half"][1] if out["half"] else None,
        },
        "markets": markets,
        "goalGrid": out["matrix"][:6, :6].tolist(),
        "cornerDistribution": [
            {"totalCorners": i, "probability": float(x), "rangeLow": float(corner_range[0][i]), "rangeHigh": float(corner_range[1][i])}
            for i, x in enumerate(out["dists"].get("corners", [])[:26])
        ],
        "unavailableMetrics": UNAVAILABLE,
        "modelNotes": notes,
    }


def team_stats(payload):
    frame = prepare(payload["matches"])
    team = resolve(frame, payload["team"])
    window, venue = int(payload["window"]), payload["venue"]
    today = pd.Timestamp(date.today())
    model = Model(frame[frame["day"] <= today], today, logistic=False)
    records = {r["id"]: r for r in payload["matches"]}
    mine = frame[(frame["homeTeam"] == team) | (frame["awayTeam"] == team)]

    def pick(v):
        rows = mine if v == "all" else mine[mine["homeTeam" if v == "home" else "awayTeam"] == team]
        return rows.tail(window)

    def average(rows, home_col, away_col):
        is_home = rows["homeTeam"] == team
        values_for = rows[home_col].where(is_home, rows[away_col]).dropna()
        values_against = rows[away_col].where(is_home, rows[home_col]).dropna()
        if values_for.empty:
            return 0, None, None
        return len(values_for), float(values_for.mean()), float(values_against.mean())

    selected = pick(venue)
    form, series = [], []
    for r in selected.iloc[::-1].itertuples(index=False):
        at_home = r.homeTeam == team
        gf, ga = (r.homeGoals, r.awayGoals) if at_home else (r.awayGoals, r.homeGoals)
        form.append({"match": records[r.id], "venue": "local" if at_home else "visitante", "goalsFor": int(gf), "goalsAgainst": int(ga), "result": "G" if gf > ga else "E" if gf == ga else "P"})
    for r in selected.itertuples(index=False):
        if pd.isna(r.homeCorners) or pd.isna(r.awayCorners):
            continue
        at_home = r.homeTeam == team
        cf, ca = (r.homeCorners, r.awayCorners) if at_home else (r.awayCorners, r.homeCorners)
        series.append({"date": r.date, "opponent": r.awayTeam if at_home else r.homeTeam, "venue": "local" if at_home else "visitante", "cornersFor": int(cf), "cornersAgainst": int(ca), "total": int(cf + ca)})

    totals = np.array([s["total"] for s in series])
    n = len(totals)
    thresholds, histogram, corner_model, trend = [], [], "no disponible", "No disponible"
    if n:
        shrink = PARAMS["corners"][1]
        league_mean = model.moments["corners"][0]
        mean = (totals.sum() + shrink * league_mean) / (n + shrink)
        dist = model.count_dist("corners", mean)
        corner_model = f"{model.dist_name('corners')}; media del equipo contraída a la liga: {mean:.2f}"
        k = np.arange(len(dist))
        # Remuestreo de la ventana del equipo y de la liga.
        rng = np.random.default_rng(zlib.crc32(f"team|{team}|{window}|{venue}".encode()))
        h, a = model.values["corners"]
        league = (h + a)[~np.isnan(h + a)]
        boot = []
        for _ in range(500):
            sample = rng.choice(totals, n)
            pool = rng.choice(league, len(league))
            lm, lv = pool.mean(), pool.var(ddof=1)
            mu = (sample.sum() + shrink * lm) / (n + shrink)
            alpha = (lv - lm) / lm**2 if lv > lm * PARAMS["corners"][2] else 0.0
            boot.append(nbinom.pmf(k, 1 / alpha, 1 / (1 + alpha * mu)) if alpha > 0 else poisson.pmf(k, mu))
        boot = np.array(boot)
        boot /= boot.sum(axis=1, keepdims=True)
        for line in CORNER_LINES:
            over = float(dist[k > line].sum())
            low, high = np.percentile(boot[:, k > line].sum(axis=1), [2.5, 97.5])
            thresholds.append({
                "line": line, "overProbability": over, "underProbability": 1 - over, "sampleSize": n,
                "observedCount": int((totals > line).sum()), "rangeLow": float(low), "rangeHigh": float(high),
                "validation": f"{SKILL_NO} (cálculo por equipo, no validado)",
            })
        histogram = [{"totalCorners": i, "observed": int((totals == i).sum()), "probability": float(dist[i])} for i in range(0, max(20, int(totals.max()) + 1))]
        if n < 10:
            trend = f"Se necesitan al menos 10 partidos (hay {n})."
        else:
            half = n // 2
            before, after = totals[:half].mean(), totals[-half:].mean()
            word = "Al alza" if after - before > 0.75 else "A la baja" if before - after > 0.75 else "Estable"
            trend = f"{word}: {before:.1f} → {after:.1f} córners totales (mitad antigua frente a mitad reciente)"

    splits = []
    for v, label in [("home", "Local"), ("away", "Visitante")]:
        count, f, a = average(pick(v), "homeCorners", "awayCorners")
        splits.append({"venue": label, "matches": count, "cornersFor": f, "cornersAgainst": a})
    averages = []
    for label, cols in [("Goles", METRICS["goals"]), ("Goles al descanso", METRICS["half"]), ("Tiros", METRICS["shots"]), ("Tiros a puerta", ("homeShotsOnTarget", "awayShotsOnTarget")), ("Córners", METRICS["corners"]), ("Tarjetas amarillas", ("homeYellowCards", "awayYellowCards")), ("Tarjetas rojas", ("homeRedCards", "awayRedCards"))]:
        count, f, a = average(selected, *cols)
        averages.append({"label": label, "matches": count, "valueFor": f, "valueAgainst": a})

    opponent = payload.get("h2hWith")
    h2h = []
    if opponent:
        opp = resolve(frame, opponent)
        rows = mine[(mine["homeTeam"] == opp) | (mine["awayTeam"] == opp)]
        h2h = [records[i] for i in rows["id"].iloc[::-1]]

    _, f, a = average(selected, "homeCorners", "awayCorners")
    limitations = [
        "Frecuencias de una ventana corta: varían mucho con pocos partidos.",
        "No tiene en cuenta la fuerza del próximo rival; para un cruce concreto usa el análisis local/visitante.",
        "El rango sale de remuestrear los partidos; no es una garantía.",
    ]
    if (today - last_played(frame, team)).days > 120:
        limitations.append(f"{team} no tiene partidos recientes en la Premier League.")
    age = (today - selected["day"]).dt.days.clip(lower=0).to_numpy(dtype=float)
    effective = float(np.exp2(-age / PARAMS["corners"][0]).sum())
    return {
        "team": team, "window": window, "venue": venue, "matchesUsed": int(len(selected)),
        "form": form, "cornersForAverage": f, "cornersAgainstAverage": a, "totalCornerTrend": trend,
        "cornerThresholds": thresholds, "h2h": h2h, "unavailableMetrics": UNAVAILABLE,
        "league": LEAGUE, "dataSource": SOURCE, "dataUpdatedAt": payload.get("dataUpdatedAt"),
        "recentSample": sample_level(effective), "effectiveMatches": effective, "cornerModel": corner_model,
        "cornerSeries": series, "cornerHistogram": histogram, "cornerSplits": splits, "averages": averages,
        "factors": ["Rival, localía, expulsiones, marcador durante el partido y cambios tácticos."],
        "limitations": limitations,
    }


# ---- backtesting ----
def actual(market, selection, r):
    """True/False según el resultado real; None si no es evaluable."""
    h, a = r["homeGoals"], r["awayGoals"]
    over = selection.startswith("Más")
    line = float(selection.split()[-1]) if selection.startswith(("Más", "Menos")) else None

    def total(x, y):
        if pd.isna(r[x]) or pd.isna(r[y]):
            return None
        return (r[x] + r[y] > line) == over

    if market.startswith("1X2"):
        return {"Local": h > a, "Empate": h == a, "Visitante": h < a}[selection]
    if market == "Doble oportunidad":
        return {"Local o empate": h >= a, "Local o visitante": h != a, "Empate o visitante": h <= a}[selection]
    if market == "Draw No Bet":
        return None if h == a else (h > a if selection.startswith("Local") else a > h)
    if market == "Total de goles":
        return (h + a > line) == over
    if market == "Goles del local":
        return (h > line) == over
    if market == "Goles del visitante":
        return (a > line) == over
    if market == "Ambos marcan":
        return (h > 0 and a > 0) == (selection == "Sí")
    if market == "Resultado al descanso":
        x, y = r["halfHomeGoals"], r["halfAwayGoals"]
        if pd.isna(x) or pd.isna(y):
            return None
        return {"Local": x > y, "Empate": x == y, "Visitante": x < y}[selection]
    if market == "Córners totales":
        return total("homeCorners", "awayCorners")
    if market == "Tarjetas totales":
        return total("homeCards", "awayCards")
    return total("homeShots", "awayShots")


def calibration(p, y):
    bins = []
    edges = np.linspace(0, 1, 6)
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (p >= low) & ((p < high) if high < 1 else (p <= 1))
        if mask.any():
            bins.append({"range": f"{low:.0%}–{high:.0%}", "predicted": float(p[mask].mean()), "observed": float(y[mask].mean()), "observedCount": int(y[mask].sum()), "count": int(mask.sum())})
    return bins


def walk_forward(frame, seasons, params=None, logistic=True):
    """(partido, modelo, predicción) usando solo partidos anteriores al mes."""
    test = frame[frame["season"].isin(seasons)]
    for _, group in test.groupby(test["day"].dt.to_period("M")):
        cutoff = group["day"].min().replace(day=1)
        train = frame[frame["day"] < cutoff]
        model = Model(train, cutoff, params, logistic)
        for r in group.to_dict("records"):
            yield r, train, model, model.predict(r["homeTeam"], r["awayTeam"])


def collect(frame, seasons, params=None):
    """Filas (probabilidad, resultado, referencia, temporada, semana) por mercado."""
    records = frame.to_dict("records")
    history, rows, references = {}, {}, {}

    def base_rate(name, market, selection, n):
        if (name, n) not in references:
            if name not in history:
                history[name] = np.array([np.nan if (v := actual(market, selection, r)) is None else float(v) for r in records])
            # `frame` está ordenado por fecha: las primeras n filas son el entrenamiento.
            references[(name, n)] = float(np.nanmean(history[name][:n]))
        return references[(name, n)]

    for r, train, model, out in walk_forward(frame, seasons, params):
        meta = (r["season"], str(r["day"].to_period("W")))
        result = 0 if r["homeGoals"] > r["awayGoals"] else 1 if r["homeGoals"] == r["awayGoals"] else 2
        for name, p in [("Poisson Dixon-Coles", out["p_pois"]), ("regresión logística", out["p_log"]), ("referencia (frecuencias históricas)", model.base_rates)]:
            if p is not None:
                rows.setdefault(f"1X2 multiclase · {name}", []).append((p, result, model.base_rates, *meta))
        if all(pd.notna(r.get(c)) for c in ODDS[:3]):
            implied = 1 / np.array([r[c] for c in ODDS[:3]], dtype=float)
            rows.setdefault("1X2 multiclase · referencia de mercado sin margen", []).append((implied / implied.sum(), result, model.base_rates, *meta))
        for _, market, selection, prob in out["markets"]:
            # el lado "Menos de" / "No" es el complemento exacto
            if selection.startswith("Menos") or (market == "Ambos marcan" and selection == "No"):
                continue
            y = actual(market, selection, r)
            if y is None:
                continue
            name = f"{market} · {selection}"
            reference = base_rate(name, market, selection, len(train))
            rows.setdefault(name, []).append((prob, int(y), reference, *meta))
            if name == "Total de goles · Más de 2.5" and all(pd.notna(r.get(c)) for c in ODDS[3:]):
                over, under = 1 / float(r["avgCloseOver25"]), 1 / float(r["avgCloseUnder25"])
                rows.setdefault(f"{name} · referencia de mercado sin margen", []).append((over / (over + under), int(y), reference, *meta))
    return rows


def scores(items):
    """Brier y log loss por partido, del modelo y de la referencia."""
    p = np.array([x[0] for x in items], dtype=float)
    y = np.array([x[1] for x in items])
    base = np.array([x[2] for x in items], dtype=float)
    if p.ndim == 2:
        one_hot = np.eye(3)[y]
        row = np.arange(len(y))
        return (
            np.sum((p - one_hot) ** 2, axis=1), -np.log(np.clip(p[row, y], 1e-6, 1)),
            np.sum((base - one_hot) ** 2, axis=1), -np.log(np.clip(base[row, y], 1e-6, 1)),
            p.ravel(), one_hot.ravel(),
        )
    loss = lambda q: -(y * np.log(np.clip(q, 1e-6, 1 - 1e-6)) + (1 - y) * np.log(np.clip(1 - q, 1e-6, 1)))
    return (p - y) ** 2, loss(p), (base - y) ** 2, loss(base), p, y.astype(float)


def summary(items, label):
    brier, loss, base_brier, base_loss, _, _ = scores(items)
    return {
        "label": label, "sampleSize": len(items),
        "brierScore": float(brier.mean()), "referenceBrier": float(base_brier.mean()),
        "logLoss": float(loss.mean()), "referenceLogLoss": float(base_loss.mean()),
    }


def skill_interval(items, draws=4000):
    """IC 95 % de (Brier modelo − Brier referencia), remuestreando semanas."""
    brier, _, base, _, _, _ = scores(items)
    weeks = pd.DataFrame({"d": brier - base, "w": [x[4] for x in items]}).groupby("w")["d"].agg(["sum", "count"]).to_numpy()
    pick = np.random.default_rng(2026).integers(0, len(weeks), (draws, len(weeks)))
    means = weeks[pick, 0].sum(axis=1) / weeks[pick, 1].sum(axis=1)
    return np.percentile(means, [2.5, 97.5])


def backtest(payload, params=None):
    frame = prepare(payload["matches"])
    seasons = sorted(frame["season"].unique())
    if len(seasons) < 2:
        return {"method": "Sin prueba disponible", "dataSource": SOURCE, "evaluatedMatches": 0, "metrics": [], "note": "Se necesitan al menos dos temporadas."}
    rows = collect(frame, seasons[1:], params)
    later = [s for s in seasons[1:] if s not in TUNING_SEASONS]
    metrics = []
    for name, items in rows.items():
        report = [x for x in items if x[3] in later]
        if not report:
            continue
        periods = []
        tuning = [x for x in items if x[3] in TUNING_SEASONS]
        if tuning:
            periods.append(summary(tuning, "Ajuste 2023/24–2024/25"))
        for season in later:
            part = [x for x in report if x[3] == season]
            if part:
                periods.append(summary(part, f"20{season[:2]}/{season[2:]}"))
        whole = summary(report, "")
        del whole["label"]
        _, _, _, _, p, y = scores(report)
        verdict, low, high = None, None, None
        if "referencia" not in name:
            low, high = (float(v) for v in skill_interval(report))
            verdict = SKILL_YES if high < 0 else SKILL_NO
        metrics.append({"market": name, **whole, "verdict": verdict, "ciLow": low, "ciHigh": high, "periods": periods, "calibration": calibration(p, y)})
    return {
        "method": "Validación temporal por bloques mensuales: cada mes se predice con un modelo entrenado solo con partidos anteriores al día 1 de ese mes. Parámetros elegidos solo con 2023/24 y 2024/25.",
        "dataSource": SOURCE,
        "evaluatedMatches": int(frame["season"].isin(later).sum()),
        "metrics": metrics,
        "note": "Las cifras principales son de 2025/26 y 2026/27, temporadas no usadas para elegir parámetros pero ya observadas antes. «Supera la media histórica» exige que todo el intervalo del 95 % de la diferencia de Brier sea negativo; no corrige por comparar muchos mercados. La referencia de mercado (cuotas de cierre sin margen) es solo un punto de comparación estadístico y no entra en el modelo.",
    }


if __name__ == "__main__":
    try:
        mode = sys.argv[1]
        result = {"analyze": analyze, "team": team_stats, "backtest": backtest}[mode](json.load(sys.stdin))
        sys.stdout.write(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except ValueError as error:
        sys.stderr.write(str(error))
        sys.exit(2)
    except Exception as error:
        sys.stderr.write(f"{type(error).__name__}: {error}")
        sys.exit(1)
