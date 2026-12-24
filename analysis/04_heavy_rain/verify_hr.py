# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.4.6", "pandas==3.0.6", "openpyxl==3.1.5"]
# ///
"""heavyrain.py 산출물을 독립 재계산으로 대조한다 → outputs/verification.json"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
VU = ROOT.parent / "03_vulnerability" / "outputs"
XLSX = ROOT / "sources" / "호우특보일_강남_춘천_원자료포함_최종.xlsx"
checks = {}


def check(name, ok, detail=None):
    checks[name] = {"pass": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name, "" if detail is None else detail, flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


man = json.loads((OUT / "prepare_manifest.json").read_text())
check("config_unchanged", sha(ROOT / "hr_config.json") == man["config_sha256"])
check("xlsx_unchanged", sha(XLSX) == man["xlsx_sha256"])

# 1. 엑셀 5_일자별의 특보일 수와 날짜
day = pd.read_excel(XLSX, sheet_name="5_일자별")
day.columns = ["date", "서울 강남구", "강원 춘천시"]
check("advisory_day_counts", int(day["서울 강남구"].sum()) == 9 and int(day["강원 춘천시"].sum()) == 9)

# 2. 특보일 ⊂ 10mm 이상 강수일
p = pd.read_csv(OUT / "panel_jul_sep.csv", parse_dates=["date"])
check("advisory_subset_of_rain", bool((p.R[p.adv0.eq(1)] == 1).all()))

# 3. 영업시간 민감도에서 빠지는 날짜(발효 구간을 손으로 읽은 값)
bh = p[p.adv0.eq(1) & p.adv_bh.eq(0)].groupby("region").date.unique()
exp = {"서울 강남구": {"2025-07-19", "2025-09-01", "2025-09-13"}, "강원 춘천시": {"2025-07-18", "2025-07-20", "2025-09-13"}}
got = {r: {str(pd.Timestamp(x).date()) for x in v} for r, v in bh.items()}
check("business_hours_dropped_days", got == exp, got)

# 4. 시간대 특보 비율: 손으로 계산한 값과 대조
b = pd.read_csv(OUT / "series_bin.csv", parse_dates=["date"])
b = b[b.unit.eq("지역 전체")].set_index(["region", "date", "TIME_GB"]).A
hand = {("서울 강남구", "2025-07-16", "12_17"): 1 / 6, ("서울 강남구", "2025-07-16", "18_23"): 1.0,
        ("서울 강남구", "2025-09-13", "00_05"): (4 + 20 / 60 - 0.5) / 6, ("서울 강남구", "2025-09-17", "06_11"): (70 / 60) / 6,
        ("강원 춘천시", "2025-08-06", "06_11"): (2 + 40 / 60) / 6, ("강원 춘천시", "2025-08-06", "12_17"): (4 + 10 / 60) / 6,
        ("강원 춘천시", "2025-09-17", "06_11"): 0.5 / 6, ("강원 춘천시", "2025-09-17", "12_17"): 1 / 6}
diff = max(abs(b.loc[(r, pd.Timestamp(d), t)] - v) for (r, d, t), v in hand.items())
check("bin_fraction_hand_check", diff < 1e-9, {"max_abs_diff": diff})

# 5. 지역 합계 시계열 = 업종 패널 합
s = pd.read_csv(OUT / "series_day.csv", parse_dates=["date"])
tot = p.groupby(["region", "date"])[["count", "amount"]].sum()
st = s[s.unit.eq("지역 전체")].set_index(["region", "date"])[["count", "amount"]]
check("region_total_sums", bool((tot.sort_index() == st.sort_index()).all().all()))

# 6. 추가 효과 = 특보 − 일반 강수 (점추정)
de = pd.read_csv(OUT / "day_effects.csv")
check("increment_point", np.allclose(de.beta_inc, de.beta_adv - de.beta_ref, atol=1e-12))

# 7. 피해 산술
dm = pd.read_csv(OUT / "damage_advisory.csv")
check("loss_adv_recomputed", np.allclose(dm.loss_adv, -np.expm1(dm.beta_adv) * dm.baseline_advday, rtol=1e-10))
check("increment_loss_recomputed", np.allclose(dm.loss_increment, (np.exp(dm.beta_ref) - np.exp(dm.beta_adv)) * dm.baseline_advday, rtol=1e-10))

# 8. 2단계 우선순위 정렬
pa = pd.read_csv(OUT / "priority_list_advisory.csv")
ok = all((np.diff(g.sort_values("priority_rank_advisory").adv_pct_eb.to_numpy()) >= -1e-12).all() for _, g in pa.groupby("region"))
check("advisory_priority_order", ok)

# 9. EB 사후평균이 원추정치와 지역평균 사이
i = pd.read_csv(OUT / "industry_day_effects.csv")
lo, hi = np.minimum(i.beta_adv, i.adv_mu), np.maximum(i.beta_adv, i.adv_mu)
check("eb_between", bool(((i.adv_post >= lo - 1e-12) & (i.adv_post <= hi + 1e-12)).all()))

# 10. 입력 패널이 어제 산출물과 같은 행·합계
vu = pd.read_csv(VU / "panel.csv", parse_dates=["date"])
vu = vu[vu.date.between("2025-07-01", "2025-09-30")]
check("panel_matches_vulnerability", len(vu) == len(p) and int(vu["count"].sum()) == int(p["count"].sum()))

(OUT / "verification.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2, default=str))
print("ALL PASS" if all(v["pass"] for v in checks.values()) else "SOME FAILED")
