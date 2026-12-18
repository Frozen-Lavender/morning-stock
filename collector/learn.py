"""예상 등락률과 실제 등락률의 차이로 계산 비중을 조금씩 고친다.

예상 등락률(%) = (호재 × w0 + 악재 × w1 + 종가 위치 × w2 + 5일 추세 × w3 + 거래량 신호 × w4) × 크기 보정

맞음/틀림이 아니라 몇 %p 빗나갔는지로 배운다. 두 단계로 고친다.
1단계 비중(w): 후보 종목 전체로, 어떤 정보를 얼마나 믿을지
2단계 크기 보정: 실제로 화면에 낸 종목으로, 예상 크기가 과했는지 부족했는지 (예: +1%로 냈는데 늘 +0.8%면 0.8배)

- 매일 후보 종목 전체의 예상과 실제를 비교해 비중(w)을 다시 계산한다 (릿지 회귀).
- 자료가 적을 때는 처음 비중 쪽으로 강하게 당겨, 며칠의 우연에 끌려가지 않게 한다.
- 오래된 날의 영향은 서서히 줄여 시장 변화에 맞춘다.
- 결과를 보기 전에 한 예상끼리만 비교해, 학습한 비중이 처음 비중보다 나을 때만 실제로 쓴다.
"""
import numpy as np

START = [0.6, 0.6, 0.3, 0.3, 0.3]        # 처음 비중
LOW, HIGH = [0.0, 0.0, -1.5, -1.5, -1.5], [2.5, 2.5, 1.5, 1.5, 1.5]    # 비중이 벗어날 수 없는 범위
PULL = 1000.0                       # 처음 비중으로 당기는 힘. 클수록 천천히 바뀐다
FADE = 0.99                         # 하루 지날 때마다 과거의 영향이 줄어드는 비율 (약 70일에 절반)
TRIAL_DAYS = 20                     # 학습한 비중을 시험하는 최소 기간
SIZE_PULL = 60.0                    # 크기 보정을 1배 쪽으로 당기는 힘
SIZE_TRIAL_DAYS = 10                # 크기 보정을 시험하는 최소 기간
SIZE_RANGE = (0.1, 1.5)


def new_model():
    return {"A": np.zeros((5, 5)).tolist(), "b": [0.0] * 5, "learned": START[:], "log": [], "pending": {}}


def migrate(model):
    """뉴스를 호재와 악재로 나누기 전(입력값 4개)의 기록을 새 형식으로 옮긴다."""
    if len(model["learned"]) == 5:
        return model
    a, b = np.zeros((5, 5)), np.zeros(5)
    a[2:, 2:], b[2:] = np.array(model["A"])[1:, 1:], np.array(model["b"])[1:]
    news, *price = model["learned"]
    return {**model, "A": a.tolist(), "b": b.tolist(), "learned": [news, news, *price],
            "pending": {t: {c: split(x) for c, x in s.items()} for t, s in model["pending"].items()}}


def split(x):
    """[뉴스, 시세 신호 3개] → [호재, 악재, 시세 신호 3개]"""
    return [max(x[0], 0), min(x[0], 0), *x[1:]]


def group(impact):
    return "good" if impact > 0 else "bad" if impact < 0 else "price"


def sizes(history):
    """화면에 낸 종목의 예상과 실제를 날짜순으로 되짚어 크기 보정값을 구한다."""
    total = {g: [SIZE_PULL, SIZE_PULL] for g in ("good", "bad", "price")}
    factor = lambda g: min(max(total[g][0] / total[g][1], SIZE_RANGE[0]), SIZE_RANGE[1])
    log = []
    for h in sorted(history, key=lambda h: h["target"]):
        mid = (h.get("result") or {}).get("mid")
        if mid is None:
            continue
        # 시장 전체가 움직인 몫은 예상에 없으므로 빼고 비교한다
        rows = [(x["group"], x["raw"], max(-10.0, min(10.0, x["actual"] - mid)))
                for x in h["up"] + h["down"] if "raw" in x and x.get("actual") is not None]
        if not rows:
            continue
        # 고치기 전의 보정값으로 먼저 채점한다
        log.append((sum(abs(r - y) for _, r, y in rows) / len(rows),
                    sum(abs(r * factor(g) - y) for g, r, y in rows) / len(rows)))
        for g, r, y in rows:
            total[g][0] += r * y
            total[g][1] += r * r
    recent = log[-60:]
    plain, sized = (sum(x[i] for x in recent) / len(recent) if recent else 0 for i in (0, 1))
    return {"days": len(log), "trial": SIZE_TRIAL_DAYS, "active": len(recent) >= SIZE_TRIAL_DAYS and sized < plain,
            "factors": {g: round(factor(g), 2) for g in total}, "plain": round(plain, 2), "sized": round(sized, 2)}


def using_learned(model):
    log = model["log"][-60:]
    return len(log) >= TRIAL_DAYS and sum(x["learned"] for x in log) < sum(x["start"] for x in log)


def weights(model):
    return model["learned"] if using_learned(model) else START


def remember(model, target, samples):
    """오늘 예상에 쓴 입력값을 결과가 나올 때까지 보관한다. samples: {종목코드: [호재, 악재, 종가, 추세, 거래량]}"""
    model["pending"][target] = samples


def update(model, days):
    """결과가 나온 날을 채점하고 비중을 고친다. days: [(날짜, {종목코드: 시세})]"""
    by_day = {d.isoformat(): rows for d, rows in days}
    newest = max(by_day)
    for target in sorted(model["pending"]):
        if target > newest:
            continue
        samples, rows = model["pending"].pop(target), by_day.get(target)
        both = [(x, rows[c]["fluc"]) for c, x in samples.items() if c in rows and rows[c]["volume"] > 0] if rows else []
        if len(both) < 20:           # 휴장일이거나 자료가 부족한 날
            continue
        x, y = np.array([a for a, _ in both], float), np.array([b for _, b in both], float)
        miss = lambda w: round(float(np.abs(x @ np.array(w) - y).mean()), 3)
        # 고치기 전의 비중으로 먼저 채점한다
        model["log"].append({"date": target, "start": miss(START), "learned": miss(model["learned"]),
                             "used": miss(weights(model)), "zero": round(float(np.abs(y).mean()), 3)})
        # 시장 전체가 오르내린 몫을 빼고, 상한가 같은 극단값의 영향을 줄여 배운다
        xc, yc = x - x.mean(axis=0), np.clip(y - np.median(y), -10, 10)
        a = np.array(model["A"]) * FADE + xc.T @ xc
        b = np.array(model["b"]) * FADE + xc.T @ (yc - yc.mean())
        w = np.linalg.solve(a + PULL * np.eye(5), b + PULL * np.array(START))
        model.update(A=a.round(4).tolist(), b=b.round(4).tolist(), learned=np.clip(w, LOW, HIGH).round(4).tolist())
    model["log"] = model["log"][-250:]
    return model


def report(model):
    """화면에 보여줄 요약. 시장이 얼마나 출렁였는지에 따라 오차가 달라지므로 '0%로 예상'과 비교한다."""
    log = model["log"]
    if not log:
        return None
    mean = lambda xs, k: sum(x[k] for x in xs) / len(xs)
    part = lambda xs: {"used": round(mean(xs, "used"), 2), "start": round(mean(xs, "start"), 2),
                       "zero": round(mean(xs, "zero"), 2), "days": len(xs)}
    return {"days": len(log), "active": using_learned(model), "weights": weights(model), "startWeights": START,
            "recent": part(log[-20:]), "first": part(log[:20]) if len(log) >= 40 else None}
