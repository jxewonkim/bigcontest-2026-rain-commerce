# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.4.6", "pandas==3.0.6", "scipy==1.17.1", "statsmodels==0.15.0", "matplotlib==3.11.2", "patsy==1.0.3", "openpyxl==3.1.5"]
# ///
"""호우특보일 추가 분석: (1) 강도 3단계 비교 (2) 특보 발효 시간대 매칭 (3) 피해 규모·2단계 알고리즘.

03_vulnerability의 패널과 함수(EB, 등급), 01_rain_baseline의 달력 HAC를 그대로 재사용한다.
단계: prepare → day → bins → damage → figures
"""
import os
import sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
sys.dont_write_bytecode = True   # 기존 폴더에 __pycache__를 만들지 않는다
import argparse
import hashlib
import importlib.util
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PAIR = ROOT.parent
VUDIR = PAIR / "03_vulnerability"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
CFG_PATH = ROOT / "hr_config.json"
CFG = json.loads(CFG_PATH.read_text())
XLSX = ROOT / "sources" / "호우특보일_강남_춘천_원자료포함_최종.xlsx"

# 어제 만든 취약도 분석 모듈을 불러오면 v1 모형 함수도 함께 들어온다(어느 파일도 수정하지 않음).
_spec = importlib.util.spec_from_file_location("vu", VUDIR / "vulnerability.py")
VU = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(VU)
v1 = VU.v1
REGIONS = ["강원 춘천시", "서울 강남구"]
REGION_OF = {"강남(서울동남권)": "서울 강남구", "춘천": "강원 춘천시"}
BINS = ["00_05", "06_11", "12_17", "18_23"]
Z = 1.959963984540054


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(name, df):
    df.to_csv(OUT / name, index=False, encoding="utf-8-sig")


def load(name, **kw):
    return pd.read_csv(OUT / name, **kw)


# ---------------------------------------------------------------- prepare
def advisory_tables():
    """엑셀에서 일 단위 특보일과 발효 구간을 읽고 서로 일치하는지 확인한다."""
    day = pd.read_excel(XLSX, sheet_name="5_일자별")
    day.columns = ["date", "서울 강남구", "강원 춘천시"]
    day["date"] = pd.to_datetime(day.date)
    day = day.melt(id_vars="date", var_name="region", value_name="adv")
    iv = pd.read_excel(XLSX, sheet_name="4_발효구간", dtype=str)
    iv.columns = ["region_raw", "start", "end", "note"]
    iv["region"] = iv.region_raw.map(REGION_OF)
    iv["start_missing"] = ~iv.start.str.match(r"\d{4}-")
    # 발표 행이 없는 강남 7/19 구간은 해제일 0시 시작으로 둔다(설정 advisory_interval_rule).
    iv.loc[iv.start_missing, "start"] = pd.to_datetime(iv.loc[iv.start_missing, "end"]).dt.normalize().dt.strftime("%Y-%m-%d %H:%M")
    iv["start"], iv["end"] = pd.to_datetime(iv.start, format="%Y-%m-%d %H:%M"), pd.to_datetime(iv.end, format="%Y-%m-%d %H:%M")
    assert (iv.end > iv.start).all() and iv.start_missing.sum() == 1
    # 구간이 걸친 날짜 = 일 단위 1인 날짜인지 대조한다.
    covered = set()
    for r in iv.itertuples():
        d = r.start.normalize()
        while d < r.end:
            covered.add((r.region, d))
            d += pd.Timedelta(days=1)
    flagged = set(zip(day.region[day.adv.eq(1)], day.date[day.adv.eq(1)]))
    assert covered == flagged, (sorted(covered - flagged), sorted(flagged - covered))
    return day, iv


def overlap_hours(iv, region, t0, t1):
    """특정 시간 구간 [t0, t1)과 특보 발효 구간이 겹친 시간(시간 단위)."""
    s = iv[iv.region.eq(region)]
    lo = np.maximum(s.start.values, np.datetime64(t0))
    hi = np.minimum(s.end.values, np.datetime64(t1))
    return float(np.clip((hi - lo) / np.timedelta64(1, "h"), 0, None).sum())


def prepare():
    """특보 표시를 일별·시간대별 패널에 붙이고 지역·등급 묶음 합계를 만든다."""
    day, iv = advisory_tables()
    save("advisory_intervals.csv", iv[["region", "start", "end", "start_missing", "note"]])
    a, b = CFG["window"]
    p = pd.read_csv(VUDIR / "outputs" / "panel.csv", parse_dates=["date"])
    p = p[p.date.between(a, b)].merge(day, on=["region", "date"], how="left", validate="many_to_one")
    assert p.adv.notna().all()
    # 모든 특보일은 10mm 이상 강수일이어야 한다(날씨 자료로 사전 확인한 사실).
    assert (p.R[p.adv.eq(1)] == 1).all()
    p["adv0"] = p.adv.astype(float)
    p["ord0"] = p.R * (1 - p.adv0)
    p["ord_light"] = p.ord0 * (p.rain_mm < 30)
    p["ord_heavy"] = p.ord0 * (p.rain_mm >= 30)
    # 영업시간(09~22시)에 걸친 특보만 특보일로 보는 민감도 표시
    bh = {}
    for (region, date), _ in p[p.adv0.eq(1)].groupby(["region", "date"]):
        bh[(region, date)] = overlap_hours(iv, region, date + pd.Timedelta(hours=9), date + pd.Timedelta(hours=22)) > 0
    p["adv_bh"] = [float(bh.get((r, d), False)) for r, d in zip(p.region, p.date)]
    p["ord_bh"] = p.R * (1 - p.adv_bh)
    tiers = pd.read_csv(VUDIR / "outputs" / "rain_eb_count.csv")[["region", "industry", "tier"]]
    p = p.merge(tiers, on=["region", "industry"], validate="many_to_one")
    save("panel_jul_sep.csv", p)

    # 지역 합계 / 등급 묶음 합계 시계열(날씨 열은 날짜마다 같으므로 첫 값)
    wcols = ["R", "rain_mm", "lag12", "lag37", "heat0", "dow", "holiday", "chuseok", "time", "temp_previous",
             "adv0", "ord0", "ord_light", "ord_heavy", "adv_bh", "ord_bh"]
    def series(frame, unit):
        g = frame.groupby(["region", "date"])
        s = g[["count", "amount"]].sum().join(g[wcols].first()).reset_index()
        s["unit"] = unit
        return s
    ser = pd.concat([series(p, "지역 전체"), series(p[p.tier.eq("고취약")], "고취약 묶음"),
                     series(p[p.tier.eq("중취약")], "중취약 묶음")])
    save("series_day.csv", ser)

    # 시간대 패널: 지역 전체·고취약 묶음의 (날짜, 시간대) 합계와 특보 발효 비율
    tb = pd.read_csv(VUDIR / "outputs" / "timebin_panel.csv", parse_dates=["date"])
    tb = tb[tb.date.between(a, b)].merge(tiers, on=["region", "industry"])
    rows = []
    for unit, sub in [("지역 전체", tb), ("고취약 묶음", tb[tb.tier.eq("고취약")])]:
        g = sub.groupby(["region", "date", "TIME_GB"], as_index=False)["count"].sum()
        g["unit"] = unit
        rows.append(g)
    tbs = pd.concat(rows)
    full = pd.MultiIndex.from_product([tbs.unit.unique(), REGIONS, sorted(tbs.date.unique()), BINS],
                                      names=["unit", "region", "date", "TIME_GB"]).to_frame(index=False)
    tbs = full.merge(tbs, how="left")
    assert tbs["count"].notna().all() and (tbs["count"] > 0).all()
    h0 = tbs.TIME_GB.str[:2].astype(int)
    tbs["A"] = [overlap_hours(iv, r, d + pd.Timedelta(hours=int(h)), d + pd.Timedelta(hours=int(h) + 6)) / 6
                for r, d, h in zip(tbs.region, tbs.date, h0)]
    w = ser[ser.unit.eq("지역 전체")][["region", "date", "R", "dow", "adv0"]]
    tbs = tbs.merge(w, on=["region", "date"], validate="many_to_one")
    excl = pd.to_datetime(["2025-07-18", "2025-07-19"])
    tbs["excluded"] = tbs.region.eq("서울 강남구") & tbs.date.isin(excl)
    save("series_bin.csv", tbs)
    manifest = {"created_at": datetime.now().astimezone().isoformat(), "config_sha256": sha(CFG_PATH),
                "xlsx_sha256": sha(XLSX), "advisory_days": p.groupby("region").apply(lambda g: int(g.groupby("date").adv0.first().sum()), include_groups=False).to_dict(),
                "business_hours_days": p.groupby("region").apply(lambda g: int(g.groupby("date").adv_bh.first().sum()), include_groups=False).to_dict(),
                "ord_heavy_days": p.groupby("region").apply(lambda g: int(g.groupby("date").ord_heavy.first().sum()), include_groups=False).to_dict(),
                "industries": p.groupby("region").industry.nunique().to_dict()}
    VU.dump_json(OUT / "prepare_manifest.json", manifest)
    print("PREPARED", manifest, flush=True)


# ---------------------------------------------------------------- day-level models
def fit_day(frame, outcome, formula):
    """준포아송 + 달력 HAC(7일). 계수·공분산·설계행렬·적합값을 돌려준다."""
    d = frame.sort_values("date").reset_index(drop=True)
    X = patsy.dmatrix(formula, d, return_type="dataframe")
    X = X.drop(columns=[c for c in X if c != "Intercept" and np.allclose(X[c], 0)])
    assert np.linalg.matrix_rank(X.to_numpy()) == X.shape[1], ("rank", list(X.columns))
    unit = 1.0 if outcome == "count" else 1_000_000.0
    y = d[outcome].to_numpy(float) / unit
    res = sm.GLM(y, X.to_numpy(), family=sm.families.Poisson()).fit(scale="X2", maxiter=200, tol=1e-10)
    assert res.converged
    cov = v1.calendar_hac(X.to_numpy(), y, res.mu, d.date, V1HAC)
    ev, vec = np.linalg.eigh(cov)
    cov = (vec * np.maximum(ev, 0)) @ vec.T
    return d, X, pd.Series(res.params, index=X.columns), pd.DataFrame(cov, index=X.columns, columns=X.columns), res.mu * unit, float(res.scale)


V1HAC = v1.CFG["hac_lags"]


def contrast(b, V, plus, minus=None):
    """계수 차이(plus − minus)의 추정치와 표준오차."""
    est = b[plus] - (b[minus] if minus else 0)
    var = V.loc[plus, plus] + (V.loc[minus, minus] - 2 * V.loc[plus, minus] if minus else 0)
    return float(est), float(np.sqrt(max(var, 0)))


def day_records(frame, outcome, key):
    """주 모형·강수량 대조 모형·두 민감도를 적합해 비교값을 기록한다."""
    base = CFG["analysis1_intensity"]["formula"]
    out = []
    specs = {"main": (frame, base, "adv0", "ord0"),
             "heavy_ord": (frame, base.replace("ord0", "ord_light + ord_heavy"), "adv0", "ord_heavy"),
             "drop_gangnam_0719": (frame[~(frame.region.eq("서울 강남구") & frame.date.eq("2025-07-19"))], base, "adv0", "ord0"),
             "business_hours": (frame, base.replace("adv0", "adv_bh").replace("ord0", "ord_bh"), "adv_bh", "ord_bh")}
    for spec, (f, formula, adv, ref) in specs.items():
        d, X, b, V, mu, disp = fit_day(f, outcome, formula)
        ea, sa = contrast(b, V, adv)
        eo, so = contrast(b, V, ref)
        ei, si = contrast(b, V, adv, ref)
        advmask = d[adv].eq(1).to_numpy()
        baseline = float(np.mean(mu[advmask] / np.exp(b[adv])))     # 특보일이 10mm 미만이었다면의 기대값
        out.append(key | {"outcome": outcome, "spec": spec, "adv_days": int(advmask.sum()), "ref_days": int(d[ref].sum()),
                          "beta_adv": ea, "se_adv": sa, "beta_ref": eo, "se_ref": so, "beta_inc": ei, "se_inc": si,
                          "baseline_advday": baseline, "dispersion": disp, "n": len(d)})
    return out


def day_stage():
    """지역·등급 묶음(주결과)과 업종별(보조) 강도 3단계 모형."""
    ser = load("series_day.csv", parse_dates=["date"])
    rows = []
    for (unit, region), f in ser.groupby(["unit", "region"]):
        for outcome in ["count", "amount"]:
            rows.extend(day_records(f, outcome, {"unit": unit, "region": region}))
    save("day_effects.csv", pd.DataFrame(rows))
    # 업종별: 주 모형만
    p = load("panel_jul_sep.csv", parse_dates=["date"])
    ind, errs, store = [], [], {}
    for (region, industry), f in p.groupby(["region", "industry"]):
        for outcome in ["count", "amount"]:
            try:
                d, X, b, V, mu, disp = fit_day(f, outcome, CFG["analysis1_intensity"]["formula"])
                ea, sa = contrast(b, V, "adv0"); eo, so = contrast(b, V, "ord0"); ei, si = contrast(b, V, "adv0", "ord0")
                m = d.adv0.eq(1).to_numpy()
                # 업종 간 오차 상관을 반영한 EB를 위해 날짜별 영향함수를 저장한다(vulnerability와 같은 방식).
                scale = 1.0 if outcome == "count" else 1_000_000.0
                y, mus = d[outcome].to_numpy(float) / scale, mu / scale
                ga = (X.columns == "adv0").astype(float); gi = ga - (X.columns == "ord0").astype(float)
                ka, ki = VU.ikey("adv", outcome, region, industry), VU.ikey("inc", outcome, region, industry)
                store[ka] = VU.inf_record(X, y, mus, d.date, ga)
                store[ki] = VU.inf_record(X, y, mus, d.date, gi)
                ind.append({"region": region, "industry": industry, "tier": f.tier.iloc[0], "data_tier": f.data_tier.iloc[0],
                            "outcome": outcome, "beta_adv": ea, "se_adv": sa, "beta_ord": eo, "se_ord": so, "beta_inc": ei, "se_inc": si,
                            "baseline_advday": float(np.mean(mu[m] / np.exp(b['adv0']))), "key_adv": ka, "key_inc": ki})
            except (AssertionError, ValueError, np.linalg.LinAlgError) as exc:
                errs.append({"region": region, "industry": industry, "outcome": outcome, "error": repr(exc)})
    ind = pd.DataFrame(ind)
    parts = []
    for outcome, g in ind.groupby("outcome"):
        g = VU.apply_eb_corr(g, "beta_adv", "key_adv", ["region"], "adv", store)
        g = VU.apply_eb_corr(g, "beta_inc", "key_inc", ["region"], "inc", store)
        parts.append(g)
    ind = pd.concat(parts)
    # 영향함수의 대각이 HAC 표준오차와 같은지 확인한다(구현 일치).
    for prefix in ["adv", "inc"]:
        assert np.allclose(ind[prefix + "_se_joint"], ind["se_" + prefix], rtol=1e-6)
    save("industry_day_effects.csv", ind)
    VU.dump_json(OUT / "day_errors.json", errs)
    show = pd.DataFrame(rows)
    show = show[show.spec.eq("main") & show.outcome.eq("count")]
    print(show.assign(adv=100 * np.expm1(show.beta_adv), ord=100 * np.expm1(show.beta_ref), inc=100 * np.expm1(show.beta_inc))[
        ["unit", "region", "adv_days", "ref_days", "adv", "ord", "inc", "se_inc"]].round(3).to_string(), flush=True)
    print("INDUSTRY FIT ERRORS", len(errs), flush=True)


# ---------------------------------------------------------------- time-bin model
def bin_design(d, pooled):
    """날짜(또는 지역×날짜) 고정효과 + 시간대×요일 + 시간대×강수일 + 특보 비율 A 설계행렬."""
    d = d.reset_index(drop=True)
    g = d.region + "|" + d.date.dt.strftime("%Y%m%d") if pooled else d.date.dt.strftime("%Y%m%d")
    cols = {f"day_{k}": (g == k).astype(float) for k in sorted(g.unique())}
    regions = sorted(d.region.unique()) if pooled else [None]
    for r in regions:
        rm = (d.region == r) if r else pd.Series(True, index=d.index)
        for b in BINS:
            if b == "12_17":            # 기준 시간대
                continue
            bm = (d.TIME_GB == b) & rm
            for w in range(7):
                cols[f"bin{b}_dow{w}_{r}"] = (bm & (d.dow == w)).astype(float)
            cols[f"bin{b}_rain_{r}"] = (bm & (d.R == 1)).astype(float)
    cols["A"] = d.A.astype(float)
    X = pd.DataFrame(cols)
    return X.loc[:, X.abs().sum() > 0]


def bins_stage():
    """같은 날 안에서 특보가 걸린 시간대의 추가 감소를 추정한다(날짜 군집 강건 SE)."""
    tbs = load("series_bin.csv", parse_dates=["date"])
    tbs = tbs[~tbs.excluded]
    rows = []
    jobs = [(u, r, tbs[(tbs.unit == u) & (tbs.region == r)], False) for u in tbs.unit.unique() for r in REGIONS]
    jobs += [(u, "두 지역 통합", tbs[tbs.unit == u], True) for u in tbs.unit.unique()]
    for unit, region, d, pooled in jobs:
        d = d.sort_values(["region", "date", "TIME_GB"]).reset_index(drop=True)
        X = bin_design(d, pooled)
        assert np.linalg.matrix_rank(X.to_numpy()) == X.shape[1]
        groups = pd.factorize(d.region + d.date.dt.strftime("%Y%m%d"))[0]
        res = sm.GLM(d["count"].to_numpy(float), X, family=sm.families.Poisson()).fit(
            scale="X2", cov_type="cluster", cov_kwds={"groups": groups}, maxiter=300, tol=1e-10)
        assert res.converged
        th, se = float(res.params["A"]), float(res.bse["A"])
        rows.append({"unit": unit, "region": region, "theta": th, "se": se, "pct": 100 * np.expm1(th),
                     "lo": 100 * np.expm1(th - Z * se), "hi": 100 * np.expm1(th + Z * se), "p": float(2 * stats.norm.sf(abs(th / se))),
                     "bins_with_advisory": int((d.A > 0).sum()), "advisory_bin_equiv": float(d.A.sum()),
                     "advisory_days": int(d[d.A > 0].date.nunique()), "n": len(d), "clusters": int(groups.max() + 1),
                     "dispersion": float(res.scale)})
    out = pd.DataFrame(rows)
    save("bin_effects.csv", out)
    print(out.round(3).to_string(), flush=True)


# ---------------------------------------------------------------- damage + algorithm
def damage():
    """호우특보일 1회당 손실(지역·묶음·업종·점포당)과 2단계 트리거 우선지원 목록."""
    de = load("day_effects.csv")
    m = de[de.spec.eq("main") & de.outcome.eq("amount")].copy()
    m["adv_pct"] = 100 * np.expm1(m.beta_adv)
    m["loss_adv"] = -np.expm1(m.beta_adv) * m.baseline_advday
    m["loss_adv_lo"] = -np.expm1(m.beta_adv + Z * m.se_adv) * m.baseline_advday
    m["loss_adv_hi"] = -np.expm1(m.beta_adv - Z * m.se_adv) * m.baseline_advday
    m["loss_ordday_equiv"] = -np.expm1(m.beta_ref) * m.baseline_advday
    m["loss_increment"] = (np.exp(m.beta_ref) - np.exp(m.beta_adv)) * m.baseline_advday
    m["total_2025"] = m.loss_adv * m.adv_days
    save("damage_advisory.csv", m)

    ind = load("industry_day_effects.csv")
    ia = ind[ind.outcome.eq("amount")].copy()
    ia["adv_pct_eb"] = 100 * np.expm1(ia.adv_post)
    ia["inc_pct_eb"] = 100 * np.expm1(ia.inc_post)
    ia["loss_adv"] = -np.expm1(ia.adv_post) * ia.baseline_advday
    vd = pd.read_csv(VUDIR / "outputs" / "damage.csv")[["region", "industry", "stores", "map_quality", "day0_pct_eb", "amt_post"]]
    ia = ia.merge(vd, on=["region", "industry"], validate="one_to_one")
    ok = ia.map_quality.isin(["정확", "근사"]) & ia.stores.gt(0)
    ia["loss_adv_per_store"] = np.where(ok, ia.loss_adv / ia.stores, np.nan)
    ic = ind[ind.outcome.eq("count")][["region", "industry", "adv_post", "adv_psd", "inc_post", "inc_psd", "inc_tau2"]].rename(
        columns={"adv_post": "cnt_adv_post", "adv_psd": "cnt_adv_psd", "inc_post": "cnt_inc_post", "inc_psd": "cnt_inc_psd", "inc_tau2": "cnt_inc_tau2"})
    ia = ia.merge(ic, on=["region", "industry"])
    # 업종별 '추가 감소' 확률은 내지 않는다: τ²≈0이면 모든 업종이 공통 평균으로 축소되고,
    # 같은 날짜를 공유하는 업종 오차의 상관을 EB가 반영하지 못해 확률이 과신된다.
    save("industry_advisory_damage.csv", ia)

    # 2단계 트리거: 기존 고·중취약 후보 안에서 EB 호우특보일 매출 감소율 순
    cand = ia[ia.tier.isin(["고취약", "중취약"])].sort_values(["region", "adv_pct_eb"]).copy()
    cand["priority_rank_advisory"] = cand.groupby("region").cumcount() + 1
    pr = pd.read_csv(VUDIR / "outputs" / "priority_list.csv")[["region", "industry", "priority_rank"]]
    cand = cand.merge(pr, on=["region", "industry"], how="left")
    save("priority_list_advisory.csv", cand[["region", "priority_rank_advisory", "priority_rank", "industry", "tier", "data_tier",
                                              "adv_pct_eb", "inc_pct_eb", "day0_pct_eb", "loss_adv",
                                              "loss_adv_per_store", "stores", "map_quality"]])
    comp = []
    for region, g in cand.groupby("region"):
        top_a = set(g.nsmallest(10, "priority_rank_advisory").industry)
        top_o = set(g.nsmallest(10, "priority_rank").industry)
        comp.append({"region": region, "n": len(g), "spearman_rank": float(stats.spearmanr(g.adv_pct_eb, g.day0_pct_eb).statistic),
                     "top10_overlap": len(top_a & top_o), "only_advisory_top10": ";".join(sorted(top_a - top_o)),
                     "only_ordinary_top10": ";".join(sorted(top_o - top_a))})
    save("priority_comparison.csv", pd.DataFrame(comp))

    dd = pd.read_csv(VUDIR / "outputs" / "dong_industry_allocation.csv", dtype={"행정동코드": str})
    dd = dd.merge(ia[["region", "industry", "adv_pct_eb", "loss_adv_per_store"]], on=["region", "industry"], validate="many_to_one")
    dd["weighted_adv"] = dd.stores * (-dd.adv_pct_eb / 100)
    dd["loss_adv"] = dd.stores * dd.loss_adv_per_store
    ag = dd.groupby(["region", "행정동코드", "행정동명"], as_index=False).agg(weighted_adv=("weighted_adv", "sum"),
                                                                     loss_adv=("loss_adv", "sum"), stores=("stores", "sum"))
    ag = ag.sort_values(["region", "weighted_adv"], ascending=[True, False])
    ag["dong_rank_advisory"] = ag.groupby("region").cumcount() + 1
    old = pd.read_csv(VUDIR / "outputs" / "dong_priority.csv", dtype={"행정동코드": str})[["region", "행정동코드", "dong_rank"]]
    ag = ag.merge(old, on=["region", "행정동코드"], how="left")
    save("dong_priority_advisory.csv", ag)
    print(m[["unit", "region", "adv_days", "adv_pct", "loss_adv", "loss_increment", "total_2025"]].round(1).to_string(), flush=True)
    print(pd.DataFrame(comp).to_string(), flush=True)


# ---------------------------------------------------------------- EB 평균 불확실성 점검
def ebcheck():
    """업종 EB가 가정하는 '업종 오차 독립'의 영향: 지역 합계 모형 SE와 EB 평균의 SD를 비교한다(전 기간 10mm 강수)."""
    p = pd.read_csv(VUDIR / "outputs" / "panel.csv", parse_dates=["date"])
    c = pd.read_csv(VUDIR / "outputs" / "rain_eb_count.csv")
    wcols = [k for k in p.columns if k not in ("region", "industry", "date", "count", "amount", "data_tier")]
    rows = []
    for region, g in p.groupby("region"):
        t = g.groupby("date")[["count", "amount"]].sum().join(g.groupby("date")[wcols].first()).reset_index()
        d, X, res, cov, unit, diag = v1.fit_description(t, "count", "main")
        i = X.columns.get_loc("lag0")
        cc = c[c.region.eq(region)]
        sd_indep = float(np.sqrt(1 / np.sum(1 / (cc.se0 ** 2 + cc.eb_indep_tau2))))
        se_tot = float(np.sqrt(cov[i, i]))
        rows.append({"region": region, "region_total_beta0": float(res.params[i]), "region_total_se": se_tot,
                     "eb_mu": float(cc.eb_mu.iloc[0]), "eb_sd_mu_independent": sd_indep, "ratio": se_tot / sd_indep,
                     "eb_sd_mu_correlated": float(cc.eb_sd_mu.iloc[0]), "ratio_correlated": se_tot / float(cc.eb_sd_mu.iloc[0])})
    save("eb_mean_uncertainty_check.csv", pd.DataFrame(rows))
    print(pd.DataFrame(rows).round(4).to_string(), flush=True)


# ---------------------------------------------------------------- figures
def figures():
    """강도 3단계 비교, 업종 EB 비교, 일별 흐름 그림."""
    plt.rcParams["font.family"] = "NanumGothic"; plt.rcParams["axes.unicode_minus"] = False
    de = load("day_effects.csv")
    d = de[de.outcome.eq("count") & de.spec.isin(["main", "heavy_ord"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, region in zip(axes, REGIONS):
        g = d[d.region.eq(region)]
        labels, est, lo, hi, col = [], [], [], [], []
        for unit in ["지역 전체", "고취약 묶음", "중취약 묶음"]:
            r = g[g.unit.eq(unit) & g.spec.eq("main")].iloc[0]
            h = g[g.unit.eq(unit) & g.spec.eq("heavy_ord")].iloc[0]
            for name, b, s, c in [("일반 강수일", r.beta_ref, r.se_ref, "#e67e22"), ("특보 없는 30mm+", h.beta_ref, h.se_ref, "#8e44ad"),
                                  ("호우특보일", r.beta_adv, r.se_adv, "#c0392b")]:
                labels.append(f"{unit}\n{name}"); est.append(b); lo.append(b - Z * s); hi.append(b + Z * s); col.append(c)
        y = np.arange(len(labels))[::-1]
        ax.hlines(y, 100 * np.expm1(lo), 100 * np.expm1(hi), color=col, lw=2)
        ax.scatter(100 * np.expm1(est), y, color=col, zorder=3)
        ax.set_yticks(y, labels, fontsize=7); ax.axvline(0, color="k", lw=0.6)
        ax.set_title(f"{region}: 7~9월 당일 결제건수 변화 %(10mm 미만 날 대비)"); ax.set_xlabel("%")
    fig.tight_layout(); fig.savefig(OUT / "fig1_intensity.png", dpi=170); plt.close(fig)

    ind = load("industry_day_effects.csv")
    vu = pd.read_csv(VUDIR / "outputs" / "rain_eb_count.csv")[["region", "industry", "eb_post"]]
    ic = ind[ind.outcome.eq("count")].merge(vu, on=["region", "industry"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, region in zip(axes, REGIONS):
        g = ic[ic.region.eq(region)]
        ax.scatter(100 * np.expm1(g.eb_post), 100 * np.expm1(g.adv_post), s=14)
        for x, yv, t in zip(100 * np.expm1(g.eb_post), 100 * np.expm1(g.adv_post), g.industry):
            ax.annotate(t, (x, yv), fontsize=6, alpha=0.7)
        lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), 2]
        ax.plot(lim, lim, "k--", lw=0.6)
        ax.set_xlabel("전 기간 10mm 강수일 EB %"); ax.set_ylabel("7~9월 호우특보일 EB %"); ax.set_title(region)
    fig.tight_layout(); fig.savefig(OUT / "fig2_industry_advisory_vs_rain.png", dpi=170); plt.close(fig)

    ser = load("series_day.csv", parse_dates=["date"])
    s = ser[ser.unit.eq("지역 전체")].copy()
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    full = pd.read_csv(VUDIR / "outputs" / "panel.csv", parse_dates=["date"]).groupby(["region", "date"])["count"].sum().reset_index()
    for ax, region in zip(axes, REGIONS):
        f = full[full.region.eq(region)].sort_values("date").set_index("date")["count"]
        base = sum(f.shift(7 * k) for k in range(1, 5)) / 4
        ratio = (f / base).loc[CFG["window"][0]:CFG["window"][1]]
        g = s[s.region.eq(region)].set_index("date")
        ax.plot(ratio.index, 100 * (ratio - 1), color="k", lw=0.8)
        ax.scatter(g.index[g.ord0.eq(1)], 100 * (ratio[g.index[g.ord0.eq(1)]] - 1), color="#e67e22", s=18, label="일반 강수일", zorder=3)
        ax.scatter(g.index[g.adv0.eq(1)], 100 * (ratio[g.index[g.adv0.eq(1)]] - 1), color="#c0392b", s=30, marker="D", label="호우특보일", zorder=4)
        ax.axhline(0, color="k", lw=0.5); ax.set_ylabel("직전 4주 같은 요일 대비 %"); ax.set_title(f"{region}: 일별 결제건수(분석 업종 합계)")
        ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "fig3_daily_series.png", dpi=170); plt.close(fig)
    print("FIGURES SAVED", flush=True)


STAGES = {"prepare": prepare, "day": day_stage, "bins": bins_stage, "damage": damage, "ebcheck": ebcheck, "figures": figures}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=list(STAGES) + ["all"])
    s = ap.parse_args().stage
    for name in (STAGES if s == "all" else [s]):
        STAGES[name]()
