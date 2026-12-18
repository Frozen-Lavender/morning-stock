"""가짜 시세·뉴스·AI 응답으로 전체 흐름을 검사한다. 실행: python tests/test_update.py [미리보기 저장 경로]"""
import json
import os
import random
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "collector"))
import numpy as np  # noqa: E402
import learn  # noqa: E402
import longterm as lt  # noqa: E402
import update as u  # noqa: E402

TODAY = date(2026, 12, 16)
HOLIDAY = date(2026, 12, 10)      # 휴장일 흉내
A = ["가람", "누리", "다온", "라온", "마루", "바름", "새벽", "아라", "자람", "차오름", "하늘", "한별"]
B = ["전자", "바이오", "중공업", "화학", "에너지", "소프트", "물산", "제약", "해운", "건설"]
NAMES = [a + b for b in B for a in A]


def stock_rows(path, day):
    if day.weekday() >= 5 or day == HOLIDAY or day >= TODAY:
        return []
    kosdaq, rows = "ksq" in path, []
    for i, name in enumerate(NAMES):
        if (i % 2 == 1) != kosdaq:
            continue
        rnd = random.Random(f"{name}{day}")
        prev = 5000 + i * 900
        vol = [0.15, 1, 2, 3, 5, 9][i % 6]
        fl = max(-29, min(29, rnd.gauss(0.1, vol)))
        close = round(prev * (1 + fl / 100))
        hi = round(max(prev, close) * (1 + abs(rnd.gauss(0, vol / 250))))
        lo = round(min(prev, close) * (1 - abs(rnd.gauss(0, vol / 250))))
        v = rnd.randint(200_000, 900_000)
        rows.append(dict(ISU_CD=f"X{i:04d}0", ISU_NM=name, TDD_CLSPRC=f"{close}", CMPPREVDD_PRC=f"{close - prev}",
                         FLUC_RT=f"{(close / prev - 1) * 100:.2f}", TDD_OPNPRC=f"{prev}", TDD_HGPRC=f"{hi}",
                         TDD_LWPRC=f"{lo}", ACC_TRDVOL=f"{v}", ACC_TRDVAL=f"{v * close}", MKTCAP="500000000000"))
    special = dict(rows[0])
    rows.append({**special, "ISU_CD": "999990", "ISU_NM": "거래정지사", "TDD_OPNPRC": "0", "TDD_HGPRC": "0", "TDD_LWPRC": "0", "ACC_TRDVOL": "0"})
    rows.append({**special, "ISU_CD": "999980", "ISU_NM": "예시1호스팩"})
    rows.append({**special, "ISU_CD": "999975", "ISU_NM": "예시우"})
    rows.append({**special, "ISU_CD": "999960", "ISU_NM": "거래부진", "ACC_TRDVAL": "1000"})
    return rows


def index_rows(path, day):
    out = [dict(IDX_NM="코스피 200", CLSPRC_IDX="400", CMPPREVDD_IDX="1", FLUC_RT="0.2", HGPRC_IDX="405", LWPRC_IDX="390"),
           dict(IDX_NM="건설", CLSPRC_IDX="-", CMPPREVDD_IDX="-", FLUC_RT="-", HGPRC_IDX="-", LWPRC_IDX="-")]
    names = ["화학", "제약", "전기전자", "기계ㆍ장비", "통신", "보험", "유통", "운송·창고", "IT 서비스"]
    for i, n in enumerate(names):
        rnd = random.Random(f"{path}{n}{day}")
        fl = rnd.gauss(0, 0.3 + i * .3)
        c = 1000 * (1 + fl / 100)
        out.append(dict(IDX_NM=n, CLSPRC_IDX=f"{c:,.2f}", CMPPREVDD_IDX=f"{c - 1000:.2f}", FLUC_RT=f"{fl:.2f}",
                        HGPRC_IDX=f"{max(1000, c) + 2 + i:,.2f}", LWPRC_IDX=f"{min(1000, c) - 2:,.2f}"))
    return out


CLOCK = {"now": None}


def published(day):
    """다음 영업일 오후 1시가 지나야 자료가 올라온다."""
    nxt = day + timedelta(days=1)
    while nxt.weekday() >= 5 or nxt == HOLIDAY:
        nxt += timedelta(days=1)
    return CLOCK["now"] >= datetime(nxt.year, nxt.month, nxt.day, 13, tzinfo=u.KST)


def fake_fsc(path, day):
    if not published(day):
        return []
    out = []
    for kind, en in (("stk", "KOSPI"), ("ksq", "KOSDAQ")):
        if path == u.STOCK_API:
            out += [dict(srtnCd=r["ISU_CD"], itmsNm=r["ISU_NM"], mrktCtg=en, clpr=r["TDD_CLSPRC"], vs=r["CMPPREVDD_PRC"],
                         fltRt=r["FLUC_RT"], mkp=r["TDD_OPNPRC"], hipr=r["TDD_HGPRC"], lopr=r["TDD_LWPRC"], trqu=r["ACC_TRDVOL"],
                         trPrc=r["ACC_TRDVAL"], mrktTotAmt=r["MKTCAP"]) for r in stock_rows(kind, day)]
        elif day != HOLIDAY:
            out += [dict(idxNm=r["IDX_NM"], idxCsf=en + "시리즈", clpr=r["CLSPRC_IDX"], vs=r["CMPPREVDD_IDX"], fltRt=r["FLUC_RT"],
                         hipr=r["HGPRC_IDX"], lopr=r["LWPRC_IDX"]) for r in index_rows(kind, day)]
    return out + [dict(srtnCd="777770", itmsNm="코넥스사", mrktCtg="KONEX")] * (path == u.STOCK_API and bool(out))


HEAD = ["[예시] 반도체 수출 넉 달 연속 증가", "[예시] 가람전자, 해외 대형 공급 계약", "[예시] 원자재 가격 급등에 화학업계 부담",
        "[예시] 누리바이오 임상 결과 기대 못 미쳐", "[예시] 기준금리 동결 전망 우세", "[예시] 해상 운임 상승세"]


def fake_news(since, warnings):
    return [dict(title=t, desc="", link="https://example.com/news", source="예시일보", time="2026-12-16T07:00:00+09:00") for t in HEAD]


AI = {
    "issues": [
        {"title": "반도체 수출이 넉 달째 늘었습니다", "lines": ["수출 증가가 이어지며 업황 회복 기대가 커졌습니다.", "부품과 장비 회사에도 주문이 늘 수 있습니다."], "news": [1, 2], "industries": ["전기전자", "없는업종"]},
        {"title": "원자재 값이 올라 화학업계 부담이 커졌습니다", "lines": ["원료비가 제품 가격보다 빨리 올랐습니다.", "이번 분기 이익이 줄 수 있습니다.", "재고가 많은 회사는 영향이 작습니다.", "네 번째 줄은 잘려야 합니다."], "news": [3], "industries": ["화학"]},
        {"title": "기준금리는 동결될 전망입니다", "lines": ["시장 예상과 같아 주가 영향은 크지 않을 수 있습니다."], "news": [5], "industries": ["보험"]},
        {"title": "바닷길 운임이 오르고 있습니다", "lines": ["해운사 매출에는 도움이 됩니다.", "수출 기업은 물류비가 늘어납니다."], "news": [6], "industries": ["운송·창고"]},
        {"title": "근거 없는 이슈", "lines": ["빠져야 합니다."], "news": [99]}],
    "stocks": [
        {"name": "가람전자", "impact": 3, "reason": "대형 공급 계약으로 매출이 늘어날 수 있습니다.", "news": [2]},
        {"name": "다온전자", "impact": 2, "reason": "반도체 수출 증가로 주문이 늘 가능성이 있습니다.", "news": [1]},
        {"name": "라온해운", "impact": 2, "reason": "운임 상승이 매출에 바로 반영됩니다.", "news": [6]},
        {"name": "마루해운", "impact": 1, "reason": "운임 상승의 간접 수혜가 예상됩니다.", "news": [6]},
        {"name": "누리바이오", "impact": -3, "reason": "임상 결과가 기대에 못 미쳐 실망 매물이 나올 수 있습니다.", "news": [4]},
        {"name": "가람화학", "impact": -2, "reason": "원료비 상승으로 이익이 줄 수 있습니다.", "news": [3]},
        {"name": "새벽화학", "impact": -2, "reason": "원료비 상승분을 제품 가격에 옮기기 어렵습니다.", "news": [3]},
        {"name": "하늘물산", "impact": -1, "reason": "물류비가 늘어날 수 있습니다.", "news": [6]},
        {"name": "존재하지않는회사", "impact": 3, "reason": "빠져야 함", "news": [1]},
        {"name": "한별전자", "impact": 3, "reason": "기사 근거가 없어 빠져야 함", "news": []}],
    "industries": [
        {"name": "전기전자", "impact": 2, "reason": "반도체 수출 증가가 이어지고 있습니다.", "news": [1]},
        {"name": "운송·창고", "impact": 1, "reason": "해상 운임이 오르고 있습니다.", "news": [6]},
        {"name": "화학", "impact": -2, "reason": "원자재 가격이 빠르게 올랐습니다.", "news": [3]}],
}


def run(today=TODAY, previous=None, ai=lambda p: "```json\n" + json.dumps(AI, ensure_ascii=False) + "\n```", hour=8):
    CLOCK["now"] = datetime(today.year, today.month, today.day, hour, 10, tzinfo=u.KST)
    with mock.patch.object(u, "fsc_rows", fake_fsc), mock.patch.object(u, "fetch_news", fake_news), \
            mock.patch.object(u, "ask_ai", ai):
        return u.build(CLOCK["now"], previous)


CORP = {f"X{i:04d}0": f"{i:08d}" for i in range(len(NAMES))}
FILED = {"11013": "0515", "11012": "0814", "11014": "1114", "11011": "0320"}


def fake_dart(path, **q):
    if path == "list.json":
        i = int(q["corp_code"])
        rows = [dict(report_nm="[기재정정]단일판매ㆍ공급계약체결", rcept_no=f"20261102{i:06d}", rcept_dt="20261102"),
                dict(report_nm="현금ㆍ현물배당결정", rcept_no=f"20260210{i:06d}", rcept_dt="20260210")]
        return rows + ([dict(report_nm="횡령ㆍ배임혐의발생", rcept_no="20260901000001", rcept_dt="20260901")] if i % 10 == 3 else [])
    out, y, rep = [], int(q["bsns_year"]), q["reprt_code"]
    part = {"11013": .25, "11012": .5, "11014": .75, "11011": 1}[rep]
    for corp in q["corp_code"].split(","):
        i = int(corp)
        op = (-50 if i % 10 == 7 else 200 + i * 7) * 1e8
        filed = f"{y + (rep == '11011')}{FILED[rep]}"
        base = dict(stock_code=f"X{i:04d}0", fs_div="CFS", rcept_no=filed + "000001")
        for nm, v in (("유동자산", 2e11), ("자산총계", 5e11), ("부채총계", 4e11 if i % 10 == 8 else 1.5e11 + i * 1e8), ("자본총계", 1e11 if i % 10 == 8 else 3.5e11 - i * 1e8), ("자본금", 1e10)):
            out.append({**base, "account_nm": nm, "thstrm_amount": f"{v:,.0f}"})
        for nm, k in (("영업이익(손실)", 1), ("당기순이익", .7)):
            g = 1 + (i % 5) / 20
            x = {**base, "account_nm": nm, "thstrm_amount": f"{op * k * g * .25:,.0f}", "frmtrm_amount": f"{op * k * .25:,.0f}"}
            x.update({"thstrm_amount": f"{op * k * g:,.0f}", "frmtrm_amount": f"{op * k:,.0f}"} if rep == "11011" else
                     {"thstrm_add_amount": f"{op * k * g * part:,.0f}", "frmtrm_add_amount": f"{op * k * part:,.0f}"})
            out.append(x)
    return out


def fake_ai(prompt):
    if "<회사>" not in prompt:
        return json.dumps(AI, ensure_ascii=False)
    codes = [l.split()[0] for l in prompt.split("<회사>")[1].splitlines() if l.startswith("X")]
    return json.dumps([{"code": c, "short": [1, 0, 2, 0, -1][i % 5], "long": [1, 2, 0, 0, -1][i % 5],
                        "reason": "꾸준한 이익에 비해 주가가 비싸지 않고, 공급 계약 공시가 있었습니다.",
                        "risk": "업황이 나빠지면 계약 물량이 줄 수 있습니다.", "events": [i * 2 + 1]} for i, c in enumerate(codes)] +
                      [{"code": "ZZZZZZ", "short": 9}], ensure_ascii=False)


def run_long(previous=None, years=3, hour=13):
    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(lt, "CACHE", Path(tmp) / "c" / "x.bin"), \
            mock.patch.object(lt, "YEARS", years), mock.patch.object(lt, "corp_codes", lambda: CORP), \
            mock.patch.object(lt, "dart_list", fake_dart), mock.patch.object(u, "ITERATIONS", 10), \
            mock.patch.dict(os.environ, {"DART_API_KEY": "k", "SITE_PASSWORD": "abcdefghijkl"}):
        d = run(TODAY, previous, fake_ai, hour)
        s = lt.load_store("abcdefghijkl", u.derive)
        return d, s


def with_history():
    d = None
    for back in range(14, -1, -1):
        day = TODAY - timedelta(days=back)
        if day.weekday() < 5:
            d = run(day, d)
            if day != TODAY:
                d = run(day, d, hour=14)
    return d


class Tests(unittest.TestCase):
    def test_forecast(self):
        d = run()
        self.assertEqual((d["target"], d["base"]), ("2026-12-16", "2026-12-14"))
        f = d["forecast"]
        self.assertEqual((len(f["up"]), len(f["down"])), (5, 5))
        self.assertTrue(all(x["pred"] > 0 for x in f["up"]) and all(x["pred"] < 0 for x in f["down"]))
        self.assertFalse({x["code"] for x in f["up"]} & {x["code"] for x in f["down"]})
        names = {x["name"] for x in f["up"]}
        self.assertIn("가람전자", names)
        self.assertNotIn("존재하지않는회사", names)
        self.assertEqual(len(d["issues"]), 4)
        self.assertTrue(all(len(i["lines"]) <= 3 for i in d["issues"]))
        self.assertEqual(d["issues"][0]["industries"], ["전기전자"])

    def test_range(self):
        d = run()
        w, n = d["wide"]["stocks"], d["narrow"]["stocks"]
        self.assertEqual((len(w), len(n)), (10, 10))
        self.assertEqual([x["range"] for x in w], sorted((x["range"] for x in w), reverse=True))
        self.assertEqual([x["range"] for x in n], sorted(x["range"] for x in n))
        self.assertFalse({"거래정지사", "예시1호스팩", "예시우", "거래부진"} & {x["name"] for x in w + n})
        self.assertNotIn("건설", {x["name"] for x in d["wide"]["industries"] + d["narrow"]["industries"]})
        x = u.add_range({"prev": 100, "high": 110, "low": 95})
        self.assertEqual((x["range"], x["highPct"], x["lowPct"]), (15.0, 10.0, -5.0))

    def test_ai_failure_still_publishes(self):
        d = run(ai=lambda p: "죄송합니다")
        self.assertEqual((len(d["forecast"]["up"]), d["issues"]), (5, []))
        self.assertTrue(d["notes"] and d["headlines"])

    def test_morning_then_afternoon(self):
        a = run(TODAY, hour=8)
        self.assertEqual((a["forecastBase"], a["base"], a["late"]), ("2026-12-14", "2026-12-14", False))
        changed = lambda p: self.fail("오후에는 예상을 다시 만들면 안 된다")
        b = run(TODAY, a, changed, hour=13)
        self.assertEqual((b["forecastBase"], b["base"]), ("2026-12-14", "2026-12-15"))
        self.assertEqual(a["forecast"], b["forecast"])
        self.assertTrue(u.up_to_date(a, datetime(2026, 12, 16, 8, 30, tzinfo=u.KST)))
        self.assertFalse(u.up_to_date(a, datetime(2026, 12, 16, 13, 30, tzinfo=u.KST)))

    def test_late_forecast_is_not_recorded(self):
        d = run(TODAY, hour=10)
        self.assertTrue(d["late"])
        self.assertEqual(d["history"], [])

    def test_grading(self):
        h = {x["target"]: x for x in with_history()["history"]}
        self.assertNotIn("2026-12-10", h)                       # 휴장일에 낸 예상은 버린다
        self.assertNotIn("result", h["2026-12-15"])             # 12/16 오전에는 아직 결과를 모른다
        rows = {r["ISU_CD"]: float(r["FLUC_RT"]) for p in ("stk", "ksq") for r in stock_rows(p, date(2026, 12, 11))}
        self.assertEqual(h["2026-12-11"]["result"]["upHit"], sum(rows[x["code"]] > 0 for x in h["2026-12-11"]["up"]))

    def test_fsc_paging_and_key_errors(self):
        pages = []

        def get(url, params, timeout):
            pages.append(params["pageNo"])
            self.assertEqual(params["serviceKey"], "a+b/c==")
            r = mock.Mock(status_code=200, text="{}")
            r.json.return_value = {"response": {"body": {"totalCount": 3, "items": {"item": [{"n": 1}, {"n": 2}] if len(pages) == 1 else [{"n": 3}]}}}}
            return r
        with mock.patch.dict(os.environ, {"DATA_GO_KR_KEY": "a%2Bb%2Fc%3D%3D"}), mock.patch.object(u.time, "sleep"):
            with mock.patch.object(u.HTTP, "get", get):
                self.assertEqual(len(u.fsc_rows("x", TODAY)), 3)
            bad = mock.Mock(status_code=200, text="<returnAuthMsg>SERVICE_KEY_IS_NOT_REGISTERED_ERROR</returnAuthMsg>")
            with mock.patch.object(u.HTTP, "get", return_value=bad), self.assertRaises(u.SetupError):
                u.fsc_rows("x", TODAY)
            boom = u.requests.ConnectionError("https://x/?serviceKey=a+b/c==")
            with mock.patch.object(u.HTTP, "get", side_effect=boom), self.assertRaises(RuntimeError) as e:
                u.fsc_rows("x", TODAY)
            self.assertNotIn("a+b", str(e.exception))

    def test_longterm(self):
        d, store = run_long()
        x = d["longterm"]
        self.assertIsNone(x["status"])
        json.dumps(d)      # 파일로 저장할 수 있어야 한다
        self.assertEqual([h["key"] for h in x["horizons"]], ["w1", "m1", "m3", "m6", "y1"])
        for h in x["horizons"]:
            self.assertEqual(len(h["picks"]), 5)
            self.assertTrue(h["test"] and h["test"]["n"] >= 12)
            preds = [p["pred"] for p in h["picks"]]
            self.assertEqual(preds, sorted(preds, reverse=True) if None not in preds else preds)
            for p in h["picks"]:
                i = int(p["code"][1:5])
                self.assertNotIn(i % 10, (3, 7, 8))      # 횡령 공시, 적자, 부채비율 400%
                self.assertTrue(p["est"]["lo"] <= p["est"]["mid"] <= p["est"]["hi"])
                self.assertLessEqual(p["fin"]["debt"], 200)
        self.assertEqual(x["records"][-1]["base"], "2026-12-15")
        # 예상은 미래 시세를 보지 않는다: 이후 날짜를 바꿔도 t일 점수는 그대로
        m, fins = lt.Market(store["px"]), lt.Financials(store["fin"])
        t = 400
        ok, s, _ = lt.factors_at(m, fins, t)
        px = {k: v if k <= m.days[t] else (v[0], v[1] * -3) for k, v in store["px"].items()}
        ok2, s2, _ = lt.factors_at(lt.Market(px), fins, t)
        self.assertTrue((ok == ok2).all() and np.allclose(s, s2))

    def test_financials_point_in_time(self):
        fin = {f"{y}-{r}": lt.parse_accounts(fake_dart("x", corp_code="00000001", bsns_year=y, reprt_code=r))
               for y in (2024, 2025) for r in lt.REPORTS}
        f = lt.Financials(fin)
        self.assertEqual(f.at("X00010", "20250814")["period"], "2025년 1분기")   # 공시 당일은 아직 모름
        g = f.at("X00010", "20250815")
        self.assertEqual(g["period"], "2025년 반기")
        op = 207e8
        self.assertAlmostEqual(g["op"], op * 1.05 + op * 1.05 * .5 - op * .5, delta=2)

    def test_forward_and_record(self):
        days = [(date(2026, 1, 1) + timedelta(days=i)).isoformat() for i in range(10)]
        px = {d: (np.array(["A00010", "B00010"][: 1 if i > 6 else 2], dtype="S6"),
                  np.array([[1, 2e11, 2e9], [-50 if i == 6 else 0, 2e11, 2e9]][: 1 if i > 6 else 2], np.float32)) for i, d in enumerate(days)}
        m = lt.Market(px)
        self.assertTrue(np.allclose(m.forward(1, 5), [1.01 ** 5 - 1, -0.5]))      # 상장폐지 손실도 남는다
        r = lt.grade([{"base": days[1], "picks": {"w1": ["A00010"]}, "results": {}}], m)
        self.assertEqual(r[0]["results"]["w1"], {"top": 5.1, "market": -22.4})

    def test_gemini_falls_back_and_hides_key(self):
        calls = []

        def post(url, headers, json, timeout):
            calls.append(url)
            self.assertNotIn("secret", url)
            r = mock.Mock(status_code=429 if len(calls) == 1 else 200, text="quota")
            r.json.return_value = {"candidates": [{"content": {"parts": [{"text": "생각", "thought": True}, {"text": "{}"}]}}]}
            return r
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "secret"}), mock.patch.object(u.requests, "post", post):
            self.assertEqual(u.ask_ai("x"), "{}")
        self.assertEqual(len(calls), 2)

    @staticmethod
    def simulate(truth, n=80, noise=2.5):
        """진짜 비중이 truth인 시장에서 매일 예상하고 채점하며 배우게 한다."""
        rng, model, day = np.random.default_rng(3), learn.new_model(), date(2026, 1, 1)
        for k in range(n):
            n_ = rng.integers(-3, 4, 200) * (rng.random(200) < .1)
            x = np.c_[np.maximum(n_, 0), np.minimum(n_, 0), rng.uniform(-1, 1, (200, 3))]
            y = x @ np.array(truth) + rng.normal(0, noise, 200) + rng.normal(0, 1)
            d = day + timedelta(days=k)
            learn.remember(model, d.isoformat(), {str(i): v.tolist() for i, v in enumerate(x)})
            learn.update(model, [(d, {str(i): {"fluc": float(v), "volume": 1} for i, v in enumerate(y)})])
        return model

    def test_learning_reduces_error(self):
        truth = [1.5, 0.3, -0.6, 0.9, 0.0]
        m = self.simulate(truth)
        gap = lambda w: np.abs(np.array(w) - truth).sum()
        self.assertLess(gap(m["learned"]), gap(learn.START) / 3)
        self.assertTrue(learn.using_learned(m))
        r = learn.report(m)
        self.assertLess(r["recent"]["used"], r["recent"]["start"])
        self.assertEqual((len(m["log"]), m["pending"]), (80, {}))

    def test_learning_stays_put_without_evidence(self):
        self.assertFalse(learn.using_learned(self.simulate([1.5, 0.3, -0.6, 0.9, 0.0], n=10)))     # 시험 기간이 짧다
        m = learn.new_model()
        m["log"] = [{"date": "x", "start": 2.0, "learned": 2.1, "used": 2.0, "zero": 2.0}] * 30
        self.assertEqual(learn.weights(m), learn.START)                                      # 나아지지 않았다

    @staticmethod
    def picks_history(ratio, days, noise, seed=1):
        rng = np.random.default_rng(seed)
        row = lambda g, r, mid: {"group": g, "raw": r, "actual": float(r * ratio + mid + rng.normal(0, noise))}
        out = []
        for k in range(days):
            mid = float(rng.normal(0, 1))
            out.append({"target": f"2026-{k // 28 + 1:02d}-{k % 28 + 1:02d}", "result": {"mid": mid},
                        "up": [row("good", 1.0, mid) for _ in range(5)], "down": [row("bad", -1.2, mid) for _ in range(5)]})
        return out

    def test_size_correction(self):
        s = learn.sizes(self.picks_history(0.8, 100, 0.1))        # 1% 예상하면 늘 0.8%만 움직인 경우
        self.assertTrue(s["active"])
        self.assertAlmostEqual(s["factors"]["good"], 0.8, delta=0.05)
        self.assertLess(s["sized"], s["plain"])
        self.assertEqual(s["factors"]["price"], 1)
        self.assertFalse(learn.sizes(self.picks_history(0.8, 9, 0.1))["active"])     # 시험 기간이 짧다
        first = learn.sizes(self.picks_history(0.8, 1, 0))["factors"]["good"]
        self.assertTrue(0.97 < first < 1)                                              # 하루 만에 크게 바뀌지 않는다
        self.assertEqual(learn.sizes([])["days"], 0)

    def test_old_records_are_converted(self):
        old = {"A": (np.eye(4) * 7).tolist(), "b": [1, 2, 3, 4], "learned": [.6, .1, .2, .3], "log": [{"date": "x"}],
               "pending": {"2026-12-18": {"1": [-2, .1, .2, .3]}}}
        m = learn.migrate(old)
        self.assertEqual((m["learned"], m["b"]), ([.6, .6, .1, .2, .3], [0, 0, 2, 3, 4]))
        self.assertEqual(m["pending"]["2026-12-18"]["1"], [0, -2, .1, .2, .3])
        self.assertEqual(m["log"], old["log"])
        # 예전 형식의 오전 자료를 오후에 이어받아도 기록이 이어진다
        a = run(date(2026, 12, 14), hour=8)
        a["model"]["pending"] = {k: {c: [x[0] + x[1], *x[2:]] for c, x in v.items()} for k, v in a["model"]["pending"].items()}
        a["model"].update(A=np.zeros((4, 4)).tolist(), b=[0.0] * 4, learned=[.6, .3, .3, .3])
        for x in a["history"][-1]["up"] + a["history"][-1]["down"]:
            del x["raw"], x["group"]
        b = run(date(2026, 12, 14), a, hour=14)
        self.assertTrue(all("raw" in x and "group" in x for x in b["history"][-1]["up"]))
        c = run(date(2026, 12, 15), b, hour=14)
        self.assertEqual((c["size"]["days"], len(c["model"]["log"])), (1, 1))

    @staticmethod
    def teach(effects, dates=100, noise=.1, seed=5):
        rng, l, ok = np.random.default_rng(seed), lt.Learner(), np.ones(300, bool)
        for k in range(dates):
            g = rng.uniform(-1, 1, (5, 300))
            l.add("m1", 100 + k, g, ok, .01 + np.array(effects) @ g + rng.normal(0, noise, 300))
        return l

    def test_expected_return(self):
        true = [.0, .03, .0, .02, .0]
        l = self.teach(true)
        self.assertIsNone(l.fit("m1", 21, 99, 10))                       # 아직 확정된 결과가 없다
        average, effect, _ = l.fit("m1", 21, 300, 10)
        self.assertAlmostEqual(average, .01, delta=.003)
        self.assertLess(np.abs(effect - true).max(), .01)
        g = np.random.default_rng(1).uniform(-1, 1, (5, 300))
        order, pred = lt.choose((average, effect, effect), "learned", "m1", g)
        self.assertEqual(order.argmax(), pred.argmax())                  # 예상 수익률이 높은 순서다

    def test_expected_return_stays_near_average_on_noise(self):
        for seed in range(10):
            average, effect, plain = self.teach([0] * 5, seed=seed).fit("m1", 21, 300, 10)
            self.assertLess(np.abs(effect).sum(), .01)
            self.assertLess(np.abs(plain).sum(), .01)

    def test_financials_resume_after_time_limit(self):
        corps, store = ["00000001"], {**lt.empty_store()}
        with mock.patch.object(lt, "dart_list", fake_dart), mock.patch.object(lt, "FINANCE_SECONDS", -1):
            left = lt.update_financials(store, corps, TODAY)
        self.assertGreater(left, 20)
        with mock.patch.object(lt, "dart_list", fake_dart):
            self.assertEqual(lt.update_financials(store, corps, TODAY), 0)
        self.assertEqual(len(store["fin"]), left)
        with mock.patch.object(lt, "dart_list", side_effect=AssertionError("방금 받은 것을 다시 받으면 안 된다")):
            lt.update_financials(store, corps, TODAY)

    def test_slow_server_stops_early(self):
        clock = iter(range(0, 100000, 100))
        corps, store = [f"{i:08d}" for i in range(1000)], lt.empty_store()
        calls = mock.Mock(return_value=[])
        with mock.patch.object(lt, "dart_list", calls), mock.patch.object(lt.time, "monotonic", lambda: next(clock)):
            self.assertGreater(lt.update_financials(store, corps, TODAY), 20)
        self.assertEqual((calls.call_count, store["fin"]), (3, {}))

    def test_feed_and_crypto(self):
        xml = """<?xml version="1.0"?><rss><channel>
        <item><title><![CDATA[새 <b>기사</b> &amp; 소식]]></title><link>https://a.kr/1</link><pubDate>Wed, 16 Dec 2026 07:00:00 +0900</pubDate></item>
        <item><title>옛 기사</title><link>https://a.kr/2</link><pubDate>Mon, 14 Dec 2026 07:00:00 +0900</pubDate></item>
        <item><title>위험</title><link>javascript:alert(1)</link><pubDate>Wed, 16 Dec 2026 07:00:00 +0900</pubDate></item>
        </channel></rss>""".encode()
        items = u.parse_feed(xml, "x", datetime(2026, 12, 15, 15, 30, tzinfo=u.KST))
        self.assertEqual([i["title"] for i in items], ["새 기사 & 소식"])
        self.assertEqual(u.decrypt(u.encrypt({"가": 1}, "abcdefghijkl"), "abcdefghijkl"), {"가": 1})


if __name__ == "__main__":
    if len(sys.argv) > 1:
        out = Path(sys.argv[1])
        data = {**run_long(with_history())[0], "demo": True}
        page = (ROOT / "docs" / "index.html").read_text()
        blob = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
        out.mkdir(parents=True, exist_ok=True)
        (out / "index.html").write_text(page.replace('type="application/json">null<', f'type="application/json">{blob}<'))
        (out / "data.json").write_text(json.dumps({**data, "demo": False}, ensure_ascii=False))
        print("미리보기 저장:", out)
    else:
        unittest.main()
