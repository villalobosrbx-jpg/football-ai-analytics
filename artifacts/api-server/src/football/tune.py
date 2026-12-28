"""Elige semivida, contracción y umbral de dispersión por métrica.

Solo ve partidos hasta 2024/25 y puntúa 2023/24 y 2024/25 (log loss).
Uso: python3 tune.py < matches.json
"""
import json
import sys

import numpy as np

import models as M

HALF_LIVES = [90.0, 180.0, 365.0, 730.0, 1460.0]
SHRINKS = [1.0, 2.0, 5.0, 10.0, 20.0, 40.0]
THRESHOLDS = [1.0, 1.05, 1.15, 1.3, float("inf")]
LINES = {"corners": M.CORNER_LINES, "cards": M.CARD_LINES, "shots": M.SHOT_LINES}


def log_loss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.log(p if y else 1 - p)


def three_way(matrix, h, a):
    p = [np.tril(matrix, -1).sum(), np.trace(matrix), np.triu(matrix, 1).sum()]
    return -np.log(max(1e-6, p[0 if h > a else 1 if h == a else 2]))


def evaluate(frame, half_life, shrink):
    params = {k: (half_life, shrink, M.PARAMS[k][2]) for k in M.METRICS}
    totals = np.add.outer(np.arange(M.GRID), np.arange(M.GRID))
    loss = {}
    test = frame[frame["season"].isin(M.TUNING_SEASONS)]
    for _, block in test.groupby(test["day"].dt.to_period("M")):
        cutoff = block["day"].min().replace(day=1)
        model = M.Model(frame[frame["day"] < cutoff], cutoff, params, logistic=False)
        for r in block.to_dict("records"):
            home, away, h, a = r["homeTeam"], r["awayTeam"], r["homeGoals"], r["awayGoals"]
            matrix = model.grid(*model.expected("goals", home, away), model.rho)
            goals = [three_way(matrix, h, a)]
            goals += [log_loss(matrix[totals > line].sum(), h + a > line) for line in [0.5, 1.5, 2.5, 3.5]]
            for marginal, value in [(matrix.sum(axis=1), h), (matrix.sum(axis=0), a)]:
                goals += [log_loss(marginal[np.arange(M.GRID) > line].sum(), value > line) for line in [0.5, 1.5, 2.5, 3.5]]
            goals.append(log_loss(matrix[1:, 1:].sum(), h > 0 and a > 0))
            loss.setdefault(("goals", None), []).append(np.mean(goals))
            half = model.grid(*model.expected("half", home, away), 0.0)
            loss.setdefault(("half", None), []).append(three_way(half, r["halfHomeGoals"], r["halfAwayGoals"]))
            for key, lines in LINES.items():
                columns = M.METRICS[key]
                observed = r[columns[0]] + r[columns[1]]
                mean = sum(model.expected(key, home, away))
                for threshold in THRESHOLDS:
                    dist = model.count_dist(key, mean, threshold=threshold)
                    k = np.arange(len(dist))
                    loss.setdefault((key, threshold), []).append(np.mean([log_loss(dist[k > line].sum(), observed > line) for line in lines]))
    return {k: float(np.mean(v)) for k, v in loss.items()}


def main():
    frame = M.prepare(json.load(sys.stdin)["matches"])
    frame = frame[frame["season"] <= max(M.TUNING_SEASONS)].reset_index(drop=True)
    results = {(h, k): evaluate(frame, h, k) for h in HALF_LIVES for k in SHRINKS}
    for key in M.METRICS:
        current = (180.0, 5.0, 1.05 if key in LINES else None)
        now = results[current[:2]][(key, current[2])]
        best = min(
            ((values[(k, t)], h, shrink, t) for (h, shrink), values in results.items() for (k, t) in values if k == key),
            key=lambda x: x[0],
        )
        chosen = best[1:] if best[0] < now else current
        print(f"{key}: actual {current} log loss {now:.5f} | mejor {best[1:]} {best[0]:.5f} | adoptar {chosen}")


if __name__ == "__main__":
    main()
