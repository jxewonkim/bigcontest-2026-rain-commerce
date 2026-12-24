# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.4.6", "pandas==3.0.6", "scipy==1.17.1", "statsmodels==0.15.0", "matplotlib==3.11.2", "patsy==1.0.3"]
# ///
"""추출 파일, 원자료 날짜, 기존 예측값을 대조하여 후속 분석 산출물을 검증한다."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import re
from urllib.parse import unquote
import numpy as np
import pandas as pd
import followup as f

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
# 보고서가 가리키는 검증 파일을 먼저 만들되 성공 전에는 통과로 기록하지 않는다.
(OUT/'verification.json').write_text(json.dumps({'status': 'running', 'passed': False})+'\n')
checks = []
f.verify_original()
checks.append('original_script_and_config_hashes_unchanged')

main = pd.read_csv(OUT/'replenishment_main.csv')
closure = pd.read_csv(OUT/'closure_comparison.csv')
assert len(main) == 12 and len(closure) == 2
for _, row in pd.concat([main, closure]).iterrows():
    z = np.load(ROOT/row.draws_file)
    assert z['daily_delta'].shape == (4000, 8)
    assert z['coefficients'].shape[0] == 4000
    ratio = 100*z['daily_delta'][:, 1:].sum(axis=1)/abs(z['daily_delta'][:, 0])
    np.testing.assert_allclose(ratio, z['replenishment_pct'], rtol=1e-11)
    np.testing.assert_allclose(np.quantile(ratio, [.025, .975]), [row.replenishment_lo, row.replenishment_hi])
    assert int((ratio >= 100).sum()) == row.draws_ge_100
    assert int((z['daily_delta'][:, 0] >= 0).sum()) == row.day0_nonnegative_draws
    point = z['point_daily_delta']
    assert point[0] < 0
    np.testing.assert_allclose(100*point[1:].sum()/abs(point[0]), row.replenishment_pct)
    replay = np.random.default_rng(int(z['seed'])).multivariate_normal(z['parameters'], z['covariance'], size=4000)
    np.testing.assert_allclose(replay, z['coefficients'], rtol=1e-12, atol=1e-12)
checks.append('all_56000_saved_draws_ratios_quantiles_and_seed_replay_agree')
assert pd.read_csv(OUT/'replay_checks.csv').max_abs_error_from_previous.max() < 1e-9
checks.append('12_original_count_model_effect_intervals_reproduced')

# 두 판정이 동시에 성립하거나 후속 변화가 음수인 사례를 확인한다.
for later, partial, not_full in [(5, True, True), (-5, False, True), (15, True, False)]:
    summary, _ = f.ratio_summary(np.full(4001, -10.), np.full(4001, float(later)))
    assert summary['some_rebound'] == partial
    assert summary['not_full_replenishment'] == not_full
try:
    with np.errstate(divide='ignore', invalid='ignore'):
        f.ratio_summary(np.zeros(4001), np.ones(4001))
except AssertionError:
    pass
else:
    raise AssertionError('Zero denominators must not be silently excluded')
checks.append('ratio_rules_overlap_signed_numerator_and_zero_denominator_handled')

pred = pd.read_csv(OUT/'predictions_four_models.csv', parse_dates=['date', 'train_end'])
old = pd.read_csv(f.OLD/'outputs/forecast_predictions.csv', parse_dates=['date', 'train_end'])
keys = ['region', 'group', 'date', 'model']
retained = pred[pred.model.isin(old.model.unique())]
assert len(retained) == len(old) == 4608
a = retained.sort_values(keys).reset_index(drop=True)
b = old.sort_values(keys).reset_index(drop=True)
pd.testing.assert_frame_equal(a[old.columns], b, check_dtype=False)
assert len(pred) == 6144 and not pred.duplicated(keys).any()
assert (pred.train_end < pred.date).all()
assert str(pred.date.min().date()) == '2025-08-26'
assert str(pred.date.max().date()) == '2025-12-31'
checks.append('all_4608_original_predictions_preserved_6144_rows_no_duplicates_or_future_training')

panel = pd.read_csv(f.OLD/'outputs/daily_panel.csv', parse_dates=['date'])
fits = pd.read_csv(OUT/'onecoef_fit_audit.csv', parse_dates=['train_end', 'test_start'])
assert len(fits) == 228
for (region, group), d in panel[panel.scope.eq('personal')].groupby(['region', 'group']):
    # 기존 helper에 의존하지 않고 날짜 인덱스로 네 주 전까지의 실제 건수를 조회한다.
    y = d.set_index('date')['count'].sort_index()
    base = pd.Series({t: np.mean([y.get(t-pd.Timedelta(days=k), np.nan) for k in (7,14,21,28)]) for t in y.index})
    base = base.dropna()
    rain = d.set_index('date')['R']
    subset = fits[(fits.region == region) & (fits.group == group)]
    assert subset.train_n.iloc[0] == 28
    assert subset.test_start.diff().dropna().eq(pd.Timedelta(days=7)).all()
    for _, row in subset.iterrows():
        train = base[base.index < row.test_start]
        wet_dates = train.index[rain.loc[train.index].eq(1)]
        expected_beta = np.log(y.loc[wet_dates].sum()/base.loc[wet_dates].sum())
        np.testing.assert_allclose(expected_beta, row.beta, atol=1e-12)
        z = pred[(pred.region == region) & (pred.group == group) & pred.model.eq('onecoef_perfect_rain') & pred.date.between(row.test_start, row.test_start+pd.Timedelta(days=6))]
        expected = base.loc[z.date].to_numpy()*np.exp(row.beta*rain.loc[z.date].to_numpy())
        np.testing.assert_allclose(expected, z.prediction, rtol=1e-12)
checks.append('228_onecoef_fits_and_1536_predictions_match_independent_full_four_week_calculation')

regional = pd.read_csv(OUT/'regional_classification.csv')
industry = pd.read_csv(OUT/'industry_metrics_appendix.csv')
assert len(regional) == 16 and len(industry) == 96
for _, row in regional.iterrows():
    z = industry[(industry.region == row.region) & (industry.model == row.model) & (industry.subset == row.subset)]
    assert len(z) == 6
    for field in ['n', 'TP', 'FP', 'FN', 'TN', 'actual_positive']:
        assert int(z[field].sum()) == row[field]
    assert row.n == row.TP + row.FP + row.FN + row.TN
    assert row.actual_positive == row.TP + row.FN
    np.testing.assert_allclose(row.F1, 2*row.TP/(2*row.TP+row.FP+row.FN))
    expected_n = 768 if row.subset == 'all' else 96 if row.region == '강원 춘천시' else 132
    assert row.n == expected_n
checks.append('regional_micro_confusion_counts_reconcile_with_six_industries_and_expected_dates')

cal = pd.read_csv(ROOT/'sources/closure_calendar.csv', parse_dates=['date'])
assert len(cal) == 368 and not cal.duplicated(['region', 'date']).any()
assert not cal.official_2025_confirmed.any()
assert cal.groupby('region').closure_day.sum().eq(12).all()
overlap = pd.read_csv(OUT/'closure_rain_overlap.csv')
assert overlap.groupby('region').rain_ge10.sum().eq(1).all()
assert set(overlap[overlap.rain_ge10.eq(1)].date) == {'2025-09-28'}
checks.append('closure_sensitivity_explicitly_provisional_and_overlaps_reconciled')

for file in ROOT.glob('*.md'):
    for target in re.findall(r'\]\(([^)]+)\)', file.read_text()):
        if not target.startswith(('https://', 'http://', '#')):
            assert (ROOT/unquote(target)).exists(), (file.name, target)
checks.append('markdown_local_links_resolve')

result = {'verified_at': datetime.now().astimezone().isoformat(), 'checks': checks,
          'passed': True, 'closure_official_2025_verified': False,
          'unverified': ['2025 official closure dates and exceptions', 'real archived weather forecast accuracy', 'KMA raw CSV dash convention'],
          'files_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.rglob('*') if p.is_file() and p.suffix in ('.py', '.json', '.csv', '.npz') and p.name != 'verification.json'}}
(OUT/'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
print(json.dumps({'passed': True, 'checks': len(checks), 'official_closure_dates_verified': False}, ensure_ascii=False))
