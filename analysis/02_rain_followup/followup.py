# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.4.6", "pandas==3.0.6", "scipy==1.17.1", "statsmodels==0.15.0", "matplotlib==3.11.2", "patsy==1.0.3"]
# ///
"""첫 결과를 보존하면서 요청된 보충비율·휴업일·간단 예측·지역 분류를 계산한다."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import datetime
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import acf

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / '01_rain_baseline'
OUT = ROOT / 'outputs'
CFG = json.loads((ROOT / 'followup_config.json').read_text())
spec = importlib.util.spec_from_file_location('original_analysis', OLD / 'analysis.py')
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


def save(name, frame):
    """새 폴더에만 결과를 저장하여 첫 실행의 산출물을 보존한다."""
    frame.to_csv(OUT / name, index=False, encoding='utf-8-sig')


def verify_original():
    """이전 분석의 코드와 설정이 바뀌지 않았는지 확인한다."""
    source = (OLD/'analysis.py').read_text()
    # Restore only documented path-name substitutions before checking the frozen original hash.
    source = source.replace('00_input_checks', '_rain_review_20261019')
    assert hashlib.sha256(source.encode()).hexdigest() == CFG['original_script_sha256']
    assert original.sha(OLD/'analysis_config.json') == CFG['original_config_sha256']


def seed_for(region, group, variant='main'):
    """이전 실행의 키 순서까지 유지하여 동일한 4,000개 난수를 재생한다."""
    key = {'region': region, 'group': group, 'outcome': 'count', 'variant': variant}
    return original.CFG['seed'] + int(hashlib.sha256(str(key).encode()).hexdigest()[:6], 16)


def ratio_summary(day0, later):
    """음의 후속 변화도 그대로 두고 추출별 비율과 두 독립 판정 조건을 계산한다."""
    # 첫 원소는 점추정이고 나머지 4,000개는 공동 계수 추출에서 나온 값이다.
    ratio = 100 * later / np.abs(day0)
    assert np.isfinite(ratio).all(), '영 분모 또는 비유한 보충비율: 제외하지 말고 별도 검토'
    lo, hi = np.quantile(ratio[1:], [.025, .975])
    partial = bool(lo > 0)
    not_full = bool(hi < 100)
    phrases = []
    if not_full:
        phrases.append('7일 내 완전 보충은 아님')
    if partial:
        phrases.append('일부 반등')
    return {
        'replenishment_pct': float(ratio[0]), 'replenishment_lo': float(lo),
        'replenishment_hi': float(hi), 'prob_ge_100_pct': float(100*np.mean(ratio[1:] >= 100)),
        'draws_ge_100': int(np.sum(ratio[1:] >= 100)), 'draw_count': len(ratio)-1,
        'day0_nonnegative_draws': int(np.sum(day0[1:] >= 0)),
        'near_zero_day0_draws': int(np.sum(np.abs(day0[1:]) < .01*np.abs(day0[0]))),
        'some_rebound': partial, 'not_full_replenishment': not_full,
        'judgment': ' / '.join(phrases) if phrases else '판단 불가'
    }, ratio


def scenario_draws(d, design, fit, covariance, seed, label):
    """같은 계수 추출마다 8일 원척도 차이를 계산하고 원 추출을 NPZ로 보존한다."""
    positions = {date: i for i, date in enumerate(d.date)}
    rows, columns, anchors = [], [], []
    for date in d.loc[d.R.eq(1), 'date']:
        dates = [date+pd.Timedelta(days=k) for k in range(8)]
        if not all(value in positions for value in dates):
            continue
        anchors.append(str(date.date()))
        rows.extend(positions[value] for value in dates)
        columns.extend(design.columns.get_loc('lag0' if k == 0 else 'lag12' if k <= 2 else 'lag37') for k in range(8))
    on = design.to_numpy()[rows].copy()
    off = on.copy()
    off[np.arange(len(rows)), columns] -= 1
    simulated = np.random.default_rng(seed).multivariate_normal(fit.params, covariance, size=CFG['draws']).T
    # 0번 열은 점추정; 나머지 열은 추출 번호1~4000에 대응한다.
    coefficients = np.column_stack([fit.params, simulated])
    mu_on = np.exp(on@coefficients).reshape(len(anchors),8,-1).mean(axis=0)
    mu_off = np.exp(off@coefficients).reshape(len(anchors),8,-1).mean(axis=0)
    delta = mu_on-mu_off
    later = delta[1:].sum(axis=0)
    summary, ratio = ratio_summary(delta[0], later)
    d0pct = 100*delta[0]/mu_off[0]
    cpct = 100*delta.sum(axis=0)/mu_off.sum(axis=0)
    summary.update(day0_pct=float(d0pct[0]), day0_lo=float(np.quantile(d0pct[1:],.025)),
                   day0_hi=float(np.quantile(d0pct[1:],.975)), day0_units=float(delta[0,0]),
                   later_units=float(later[0]), cumulative_pct=float(cpct[0]), seed=seed,
                   scenario_rain_days=len(anchors), draws_file=f'draws/{label}.npz')
    np.savez_compressed(ROOT/'draws'/f'{label}.npz', coefficients=simulated.T,
                        coefficient_names=np.asarray(design.columns), parameters=np.asarray(fit.params),
                        covariance=covariance, daily_delta=delta[:,1:].T, daily_baseline=mu_off[:,1:].T,
                        day0_units=delta[0,1:], later_units=later[1:], replenishment_pct=ratio[1:],
                        point_daily_delta=delta[:,0], point_daily_baseline=mu_off[:,0],
                        scenario_dates=np.asarray(anchors), seed=seed)
    return summary, delta, d0pct, cpct


def recovery():
    """저장된 추출·적합 객체가 없어 12개 건수 주 모형만 같은 사양·시드로 재생한다."""
    verify_original()
    panel = pd.read_csv(OLD/'outputs/daily_panel.csv', parse_dates=['date'])
    previous = pd.read_csv(OLD/'outputs/effects_all.csv')
    records, checks = [], []
    for i, ((region, group), frame) in enumerate(panel[panel.scope.eq('personal')].groupby(['region','group'])):
        d, design, fit, cov, unit, diag = original.fit_description(frame, 'count', 'main')
        summary, delta, d0, c = scenario_draws(d,design,fit,cov,seed_for(region,group),f'main_{i:02d}')
        old = previous[(previous.region==region)&(previous.group==group)&(previous.outcome=='count')&(previous.variant=='main')].iloc[0]
        # 이전 결과의 점추정과 구간을 대조해 같은 난수를 재생했는지 검증한다.
        current = [d0[0],*np.quantile(d0[1:],[.025,.975]),c[0],*np.quantile(c[1:],[.025,.975])]
        expected = old[['d0_pct','d0_pct_lo','d0_pct_hi','c_pct','c_pct_lo','c_pct_hi']].to_numpy(float)
        assert np.allclose(current,expected,rtol=1e-10,atol=1e-10)
        records.append({'region':region,'group':group,**summary,'residual_acf7':diag['residual_acf7']})
        checks.append({'region':region,'group':group,'max_abs_error_from_previous':float(np.max(np.abs(current-expected)))})
    save('replenishment_main.csv',pd.DataFrame(records))
    save('replay_checks.csv',pd.DataFrame(checks))
    print('RECOVERY: 12 main count models replayed; 48,000 draws saved; original estimates matched',flush=True)


def performance(frame):
    """혼동행렬을 먼저 합산하고 지역별 micro 정밀도·재현율·F1을 계산한다."""
    actual = frame.actual.to_numpy(float)
    predicted = frame.prediction.to_numpy(float)
    baseline = frame.baseline.to_numpy(float)
    truth = actual <= (1-CFG['decline_threshold'])*baseline
    guess = predicted <= (1-CFG['decline_threshold'])*baseline
    tp,fp,fn,tn = [int(x.sum()) for x in [truth&guess,~truth&guess,truth&~guess,~truth&~guess]]
    return {'n':len(frame),'distinct_dates':int(frame.date.nunique()),'actual_positive':int(truth.sum()),
            'positive_rate':float(truth.mean()),'TP':tp,'FP':fp,'FN':fn,'TN':tn,
            'precision':tp/(tp+fp) if tp+fp else np.nan,'recall':tp/(tp+fn) if tp+fn else np.nan,
            'F1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan,
            'WAPE_pct':100*abs(actual-predicted).sum()/actual.sum(),
            'MAE':float(abs(actual-predicted).mean()),'RMSE':float(np.sqrt(((actual-predicted)**2).mean()))}


def predict():
    """절편 없는 강수계수 하나만 과거자료로 추정하고 기존 세 모형과 결합한다."""
    verify_original()
    panel = pd.read_csv(OLD/'outputs/daily_panel.csv',parse_dates=['date'])
    rows, fits = [], []
    for (region,group), part in panel[panel.scope.eq('personal')].groupby(['region','group']):
        d = original.forecast_frame(part)
        d = d[d.baseline_weeks.ge(CFG['training_baseline_min_weeks'])].copy()
        for start in pd.date_range(CFG['forecast_start'],CFG['forecast_end'],freq=f"{CFG['refit_days']}D"):
            train = d[d.date<start]
            test = d[d.date.between(start,start+pd.Timedelta(days=CFG['refit_days']-1))]
            wet = train[train.R.eq(1)]
            assert len(wet)>0 and test.baseline_weeks.eq(CFG['evaluation_baseline_weeks']).all()
            # 준포아송 점수식의 닫힌 해. 비가 없는 날은 강수계수의 점수에 기여하지 않는다.
            beta = np.log(wet['count'].sum()/wet.baseline.sum())
            reference = sm.GLM(train['count'],train[['R']],offset=np.log(train.baseline),family=sm.families.Poisson()).fit(scale='X2')
            assert np.isclose(beta,reference.params.iloc[0],rtol=1e-7,atol=1e-8)
            predicted = test.baseline*np.exp(beta*test.R)
            assert np.array_equal(predicted[test.R.eq(0)],test.loc[test.R.eq(0),'baseline'])
            fits.append({'region':region,'group':group,'train_end':train.date.max(),'test_start':start,
                         'train_n':len(train),'train_wet_days':len(wet),'beta':beta,'multiplier':np.exp(beta)})
            for (_,row),value in zip(test.iterrows(),predicted):
                rows.append({'region':region,'group':group,'date':row.date,'model':'onecoef_perfect_rain',
                             'actual':row['count'],'prediction':value,'baseline':row.baseline,'rain':int(row.R),
                             'train_end':train.date.max(),'card_feature_latest':row.date-pd.Timedelta(days=7),
                             'weather_feature_latest':row.date,'uses_perfect_current_rain':True})
    new = pd.DataFrame(rows)
    old = pd.read_csv(OLD/'outputs/forecast_predictions.csv',parse_dates=['date','train_end','card_feature_latest','weather_feature_latest'])
    combined = pd.concat([old,new],ignore_index=True)
    assert len(new)==12*128 and len(fits)==12*19
    assert not combined.duplicated(['region','group','date','model']).any()
    assert (combined.train_end<combined.date).all()
    assert combined.prediction.notna().all()
    region_metrics, industry_metrics = [], []
    for (region,model), part in combined.groupby(['region','model']):
        for subset in ['all','rain']:
            z=part if subset=='all' else part[part.rain.eq(1)]
            region_metrics.append({'region':region,'model':model,'subset':subset,**performance(z)})
    for (region,group,model), part in combined.groupby(['region','group','model']):
        for subset in ['all','rain']:
            z=part if subset=='all' else part[part.rain.eq(1)]
            industry_metrics.append({'region':region,'group':group,'model':model,'subset':subset,**performance(z)})
    pooled=[]
    for model,part in combined.groupby('model'):
        for subset in ['all','rain']:
            z=part if subset=='all' else part[part.rain.eq(1)]
            pooled.append({'region':'전체','model':model,'subset':subset,**performance(z)})
    regional=pd.DataFrame(region_metrics)
    industry=pd.DataFrame(industry_metrics)
    # 업종 혼동행렬의 합과 지역 혼동행렬이 동일한지 독립적으로 대조한다.
    for _,r in regional.iterrows():
        z=industry[(industry.region==r.region)&(industry.model==r.model)&(industry.subset==r.subset)]
        for key in ['n','TP','FP','FN','TN','actual_positive']:
            assert int(z[key].sum())==int(r[key])
    save('predictions_four_models.csv',combined)
    save('onecoef_fit_audit.csv',pd.DataFrame(fits))
    save('regional_classification.csv',regional)
    save('industry_metrics_appendix.csv',industry)
    save('wape_four_models.csv',pd.concat([regional,pd.DataFrame(pooled)],ignore_index=True))
    print('PREDICTION: 228 one-coefficient fits; 4 models; regional confusion counts reconciled',flush=True)


def closure():
    """근거를 기록한 휴업 달력의 표시만 추가하여 두 할인점 모형을 다시 적합한다."""
    verify_original()
    calendar_path=ROOT/'sources/closure_calendar.csv'
    cal=pd.read_csv(calendar_path,parse_dates=['date'])
    panel=pd.read_csv(OLD/'outputs/daily_panel.csv',parse_dates=['date'])
    assert set(cal.region)==set(panel.region), '휴업 달력과 원자료의 지역 식별자가 다름'
    assert not cal.duplicated(['region','date']).any(), '휴업 달력에 중복 날짜가 있음'
    baseline=pd.read_csv(OUT/'replenishment_main.csv')
    results, overlaps, diagnostics=[],[],[]
    for index,(region,frame) in enumerate(panel[(panel.scope=='personal')&(panel.group=='할인점·슈퍼마켓·양판점')].groupby('region')):
        d,design,old_fit,old_cov,unit,old_diag=original.fit_description(frame,'count','main')
        c=cal[cal.region.eq(region)].set_index('date').reindex(d.date)
        assert len(c)==184 and c.closure_day.notna().all(), f'{region}: 휴업 달력 날짜 누락'
        design['closure_day']=c.closure_day.to_numpy(float)
        X=design.to_numpy();y=d['count'].to_numpy(float)
        assert np.linalg.matrix_rank(X)==X.shape[1]
        fit=sm.GLM(y,X,family=sm.families.Poisson()).fit(scale='X2',maxiter=200,tol=1e-10)
        assert fit.converged
        cov=original.calendar_hac(X,y,fit.mu,d.date,original.CFG['hac_lags'])
        vals,vecs=np.linalg.eigh(cov)
        assert vals.min()>=-1e-8*max(1,vals.max())
        cov=(vecs*np.maximum(vals,0))@vecs.T
        group='할인점·슈퍼마켓·양판점'
        summary,_,_,_=scenario_draws(d,design,fit,cov,seed_for(region,group,'closure_adjusted'),f'closure_{index:02d}')
        residual=(y-fit.mu)/np.sqrt(fit.mu)
        a7=float(acf(residual,nlags=7,fft=False)[7])
        before=baseline[(baseline.region==region)&(baseline.group==group)].iloc[0]
        overlap=d.R.eq(1).to_numpy()&c.closure_day.eq(1).to_numpy()
        results.append({'region':region,'group':group,**summary,'day0_before_pct':before.day0_pct,
                        'day0_change_pp':summary['day0_pct']-before.day0_pct,
                        'replenishment_before_pct':before.replenishment_pct,
                        'replenishment_change_pp':summary['replenishment_pct']-before.replenishment_pct,
                        'closure_days':int(c.closure_day.sum()),'overlap_days':int(overlap.sum()),
                        'acf7_before':old_diag['residual_acf7'],'acf7_after':a7,
                        'abs_acf7_change':abs(a7)-abs(old_diag['residual_acf7']),
                        'closure_coefficient':float(fit.params[-1]),'source_status':c.source_status.iloc[0]})
        for date,rain,closed in zip(d.date,d.R,c.closure_day):
            if closed:
                overlaps.append({'region':region,'date':date,'rain_ge10':int(rain),'rain_mm':float(d.loc[d.date.eq(date),'rain_mm'].iloc[0])})
        diagnostics.append({'region':region,'n':len(d),'parameters':len(fit.params),'converged':bool(fit.converged),
                            'condition_number':float(np.linalg.cond(X)),'pearson_dispersion':float(fit.scale),
                            'acf7_before':old_diag['residual_acf7'],'acf7_after':a7})
    save('closure_comparison.csv',pd.DataFrame(results))
    save('closure_rain_overlap.csv',pd.DataFrame(overlaps))
    save('closure_diagnostics.csv',pd.DataFrame(diagnostics))
    print('CLOSURE: two PROVISIONAL-calendar supermarket sensitivity models completed; official 2025 dates unverified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['recovery','predict','closure'])
    {'recovery':recovery,'predict':predict,'closure':closure}[parser.parse_args().stage]()
