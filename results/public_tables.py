# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas==3.0.6"]
# ///
"""공개용 요약표를 만들고(export) README에 적은 수치를 표에서 다시 센다(check).

export는 분석 산출물(outputs/)이 있어야 하고, check는 이 폴더의 CSV만 읽는다.
결제건수·금액의 절대값과 이를 되살릴 수 있는 열(기준선, 손실액, MAE, RMSE)은 내보내지 않는다.
"""
import argparse
import math
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CHUNCHEON, GANGNAM = "강원 춘천시", "서울 강남구"
Z = 1.959963984540054


def pct(log_effect):
    """로그 척도 효과를 변화율(%)로 바꾼다."""
    return log_effect.map(lambda x: 100 * math.expm1(x))


def save(name, frame, digits=2):
    frame.round(digits).to_csv(HERE / name, index=False, encoding="utf-8")


def export(analysis):
    vu, hr, fu = (analysis / d / "outputs" for d in ["03_vulnerability", "04_heavy_rain", "02_rain_followup"])

    c = pd.read_csv(vu / "rain_eb_count.csv")
    save("rain_effect_by_industry.csv", pd.DataFrame({
        "region": c.region, "industry": c.industry, "data_tier": c.data_tier,
        "raw_pct": c.d0_pct, "raw_lo": c.d0_pct_lo, "raw_hi": c.d0_pct_hi,
        "eb_pct": pct(c.eb_post), "eb_lo": pct(c.eb_post - Z * c.eb_psd), "eb_hi": pct(c.eb_post + Z * c.eb_psd),
        "p_decline_over_5pct": c.p_decline5, "p_decline": c.p_decline0, "tier": c.tier,
    }).sort_values(["region", "eb_pct"]), 3)

    r = pd.read_csv(fu / "replenishment_main.csv")
    save("recovery_ratio.csv", r[["region", "group", "replenishment_pct", "replenishment_lo", "replenishment_hi", "judgment"]])

    b = pd.read_csv(vu / "timebin_eb.csv").groupby(["region", "time_bin"], as_index=False).agg(
        industries=("industry", "size"), mean_effect=("eb_mu", "first"))
    b["mean_pct"] = pct(b.pop("mean_effect"))
    save("effect_by_time_of_day.csv", b)

    v = pd.read_csv(vu / "cv_metrics.csv")
    v["test_period"] = v.fold.map({"fold1": "10~12월", "fold2": "7~9월", "all": "전체"})
    v["region"] = v.region.replace("all", "전체")
    save("seasonal_cross_validation.csv", v[["test_period", "region", "n_industries", "mse_eb", "mse_mle", "mse_common",
                                             "mse_zero", "spearman_eb", "high_tier_n", "high_tier_precision_obs_decline5"]], 4)

    w = pd.read_csv(fu / "wape_four_models.csv")
    save("forecast_wape.csv", w[["region", "subset", "model", "n", "WAPE_pct"]].sort_values(["region", "subset", "model"]))

    d = pd.read_csv(hr / "day_effects.csv")
    d = d[d.unit.eq("지역 전체") & d.outcome.eq("count")]
    save("heavy_rain_day_effect.csv", pd.DataFrame({
        "region": d.region, "spec": d.spec, "advisory_days": d.adv_days, "reference_days": d.ref_days,
        "advisory_pct": pct(d.beta_adv), "reference_pct": pct(d.beta_ref), "increment_pct": pct(d.beta_inc),
        "increment_lo": pct(d.beta_inc - Z * d.se_inc), "increment_hi": pct(d.beta_inc + Z * d.se_inc)}))

    p = pd.read_csv(vu / "priority_list.csv")
    save("priority_top10.csv", p[p.priority_rank.le(10)][["region", "priority_rank", "industry", "tier", "data_tier",
                                                          "day0_pct_eb", "support_level"]])


def check():
    e = pd.read_csv(HERE / "rain_effect_by_industry.csv")
    wide = e.pivot(index="industry", columns="region", values="eb_pct").dropna()
    larger = int((wide[CHUNCHEON] < wide[GANGNAM]).sum())
    print(f"공통 업종 {len(wide)}개 중 {larger}개에서 춘천시의 감소율 추정치가 더 크다")
    assert (len(wide), larger) == (27, 24)

    high = e[e.tier.eq("고취약")].groupby("region").size()
    print(f"고취약 업종: 춘천시 {high[CHUNCHEON]}개, 강남구 {high[GANGNAM]}개")
    assert (high[CHUNCHEON], high[GANGNAM]) == (22, 10)
    assert (e.tier.eq("고취약") == e.p_decline_over_5pct.ge(0.8)).all()

    v = pd.read_csv(HERE / "seasonal_cross_validation.csv").set_index("test_period").loc["전체"]
    print(f"교차검증 MSE: 개별 추정 {v.mse_mle}, EB {v.mse_eb}, 지역 공통값 {v.mse_common}")
    assert (v.mse_mle, v.mse_eb, v.mse_common) == (0.0338, 0.0153, 0.0150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["export", "check"])
    ap.add_argument("--analysis", type=Path, default=HERE.parent / "analysis", help="outputs/가 들어 있는 분석 폴더")
    args = ap.parse_args()
    export(args.analysis) if args.stage == "export" else check()
