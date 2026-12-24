# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.4.6", "pandas==3.0.6", "scipy==1.17.1", "statsmodels==0.15.0", "matplotlib==3.11.2", "patsy==1.0.3"]
# ///
"""고정 설정으로 강수·소비 자료를 집계하고 첫 설명·예측 결과를 재현한다."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
from pathlib import Path
from datetime import datetime
import argparse
import calendar
import hashlib
import html
import json
import re
import sys
import unicodedata
import numpy as np
import pandas as pd
import patsy
import scipy
import statsmodels.api as sm
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox
import matplotlib
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent.parent
PRE = ROOT.parent / "00_input_checks"
CFG_PATH = ROOT / "analysis_config.json"
CFG = json.loads(CFG_PATH.read_text())
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
GROUP_EN = dict(zip(CFG['industry_groups'], ['Dining','Coffee/bakery','Convenience','Supermarket/mixed retail','Pharmacy','Fuel']))
REG_EN = {'서울 강남구':'Gangnam (Seoul 108 proxy)', '강원 춘천시':'Chuncheon (101)'}


def dump_json(path, data):
    """넘파이 자료형도 일반 JSON으로 바꿔 근거 파일을 보존한다."""
    def fallback(obj):
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, (pd.Timestamp, Path)):
            return str(obj)
        raise TypeError(type(obj).__name__)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=fallback))


def save_csv(name, frame):
    """한글 열과 값이 Excel에서도 열리도록 BOM을 붙여 저장한다."""
    frame.to_csv(OUT/name, index=False, encoding='utf-8-sig')


def sha(path):
    """원자료와 실행 설정의 변경 여부를 SHA-256으로 확인한다."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_month(path, station, month):
    """공개 달력에서 날짜 행과 값 행을 짝지어 읽고 월 완결성을 검사한다."""
    source = path.read_text()
    pos = source.index('날씨달력')
    table = source[pos:source.index('</table>', pos)+8]
    assert f'2025년 {month}월' in table
    records, days = [], None
    # 날짜가 있는 행 다음에 관측값 행이 온다는 공개 표의 구조를 사용한다.
    for row in re.findall(r'<tr[^>]*>(.*?)</tr>', table, re.S):
        cells = [' '.join(html.unescape(re.sub('<[^>]+>', ' ', x)).split())
                 for x in re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>', row, re.S)]
        if any(re.fullmatch(r'\d+일', x) for x in cells):
            days = [int(x[:-1]) if re.fullmatch(r'\d+일', x) else None for x in cells]
        elif days and any('일강수량' in x for x in cells):
            assert len(days) == len(cells)
            for day, cell in zip(days, cells):
                if day is None:
                    continue
                rn = re.search(r'일강수량:\s*([-\d.]+)', cell).group(1)
                # 분석에 쓰이지 않는 6월 초 결측은 보간하지 않고 유지한다.
                temp_match = re.search(r'최고기온:\s*(-?\d+(?:\.\d+)?)', cell)
                tm = float(temp_match.group(1)) if temp_match else np.nan
                records.append(dict(station=station, date=f'2025-{month:02d}-{day:02d}',
                                    rain_raw=rn, rain_mm=0.0 if rn=='-' else float(rn),
                                    dash_assumed_zero=rn=='-', tmax_c=tm))
            days = None
    assert len(records) == calendar.monthrange(2025, month)[1]
    return records


def prepare():
    """날씨와 카드 집계를 만들되 원자료를 수정하거나 없는 셀을 0으로 만들지 않는다."""
    manifest = {'started_at':datetime.now().astimezone().isoformat(), 'config_sha256':sha(CFG_PATH),
                'sources':[], 'assumptions':{'dash_zero':True,'station108_proxy_for_gangnam':True}}
    # 이전에 확보한 12개 HTML과 7월 시차를 위한 6월 2개 HTML을 직접 재파싱한다.
    weather = []
    for station in CFG['regions'].values():
        for month in range(6,13):
            directory = ROOT/'sources' if month==6 else PRE/'weather_public_html'
            path = directory/f'kma_{station}_2025{month:02d}.html'
            weather.extend(parse_month(path, station, month))
            manifest['sources'].append({'path':str(path),'sha256':sha(path)})
    weather = pd.DataFrame(weather).sort_values(['station','date'])
    weather['date'] = pd.to_datetime(weather['date'])
    assert not weather.duplicated(['station','date']).any()
    # 각 지점별로 먼저 시차를 계산하여 지역 경계를 넘는 shift를 방지한다.
    parts = []
    for station, d in weather.groupby('station'):
        d = d.copy().sort_values('date')
        d['R'] = (d.rain_mm >= CFG['rain_threshold_mm']).astype(float)
        for lag in range(0,9):
            d[f'rain_lag{lag}'] = d.R.shift(lag)
        d['rain_lead1'] = d.R.shift(-1)
        d['temp_previous'] = pd.concat([d.tmax_c.shift(k) for k in CFG['temperature_lags']],axis=1).mean(axis=1,skipna=False)
        d['temp_forecast'] = pd.concat([d.tmax_c.shift(k) for k in CFG['forecast_temperature_lags']],axis=1).mean(axis=1,skipna=False)
        d['lag0'] = d.rain_lag0
        d['lag12'] = d.rain_lag1+d.rain_lag2
        d['lag37'] = sum(d[f'rain_lag{k}'] for k in range(3,8))
        d['rainpast23'] = d.rain_lag2+d.rain_lag3
        d['rainpast48'] = sum(d[f'rain_lag{k}'] for k in range(4,9))
        parts.append(d)
    weather = pd.concat(parts)
    # 분석 날짜 184일은 유지하며, 사전 시차만 6월 값에서 가져온다.
    weather = weather[weather.date.between(*CFG['analysis_dates'])].copy()
    assert len(weather)==368 and not weather[['tmax_c','temp_previous','temp_forecast','rain_lag7','rain_lag8']].isna().any().any()
    save_csv('weather_analysis.csv',weather)
    event_rows=[]
    for station,d in weather.groupby('station'):
        starts=d.R.eq(1)&d.R.shift(fill_value=0).eq(0)
        event_rows.append({'station':station,'days':len(d),'wet_days':int(d.R.sum()),
                           'episodes_assuming_dash_zero':int(starts.sum()),'dash_zero_days':int(d.dash_assumed_zero.sum()),
                           'explicit_zero_days':int(d.rain_raw.eq('0.0').sum())})
    save_csv('weather_events.csv',pd.DataFrame(event_rows))
    source=next(p for p in BASE.rglob('*.txt') if unicodedata.normalize('NFC',p.name)=='신한카드_빅콘테스트2026_데이터1.txt')
    source_hash=sha(source)
    mapping={ind:group for group,inds in CFG['industry_groups'].items() for ind in inds}
    daily_parts=[]; hourly_parts=[]; total_rows=0; corp_rows=0
    sums={'count_personal':0,'amount_personal':0,'count_all':0,'amount_all':0}
    # 20만 행씩 읽어 메모리를 제한하고 선택 범위의 합계를 독립적으로 기록한다.
    for chunk in pd.read_csv(source,sep='\t',encoding='cp949',dtype=str,chunksize=200000):
        total_rows+=len(chunk);corp_rows+=int(chunk.SEX_CCD.eq('법인').sum())
        d=chunk[chunk.MCT_RY_CD.isin(mapping)].copy()
        d['group']=d.MCT_RY_CD.map(mapping);d['region']=d.MCT_SGG_CD
        d['date']=pd.to_datetime(d.TA_YMD,format='%Y%m%d')
        d['count']=pd.to_numeric(d.USE_CNT,errors='raise').astype('int64')
        d['amount']=pd.to_numeric(d.TS_AT,errors='raise').astype('int64')
        for scope in ['personal','all']:
            a=d[d.SEX_CCD.ne('법인')] if scope=='personal' else d
            sums['count_'+scope]+=int(a['count'].sum());sums['amount_'+scope]+=int(a.amount.sum())
            z=a.groupby(['region','group','date'],as_index=False)[['count','amount']].sum()
            z['scope']=scope;daily_parts.append(z)
        a=d[d.SEX_CCD.ne('법인')]
        hourly_parts.append(a.groupby(['region','group','date','TIME_GB'],as_index=False)[['count','amount']].sum())
    daily=pd.concat(daily_parts).groupby(['region','group','date','scope'],as_index=False)[['count','amount']].sum()
    hourly=pd.concat(hourly_parts).groupby(['region','group','date','TIME_GB'],as_index=False)[['count','amount']].sum()
    assert total_rows==1044710 and corp_rows==61297 and sha(source)==source_hash
    for scope in ['personal','all']:
        d=daily[daily.scope.eq(scope)]
        assert len(d)==2*6*184
        assert int(d['count'].sum())==sums['count_'+scope]
        assert int(d.amount.sum())==sums['amount_'+scope]
    # 일별 키를 검증하고 many-to-one 결합으로 거래 합계의 증식을 막는다.
    daily['station']=daily.region.map(CFG['regions'])
    panel=daily.merge(weather,on=['station','date'],how='left',validate='many_to_one')
    panel['time']=(panel.date-pd.Timestamp(CFG['analysis_dates'][0])).dt.days
    panel['dow']=panel.date.dt.dayofweek
    panel['holiday']=panel.date.isin(pd.to_datetime(CFG['holiday_dates'])).astype(int)
    panel['chuseok']=panel.date.between(*CFG['chuseok_block']).astype(int)
    save_csv('daily_panel.csv',panel);save_csv('card_time_bins.csv',hourly)
    manifest.update(card_source=str(source),card_sha256=source_hash,card_rows=total_rows,corporate_rows=corp_rows,
                    selected_sums=sums,panel_rows=len(panel),weather_rows=len(weather),source_unchanged=True)
    manifest['sources'].append({'path':str(source),'sha256':source_hash})
    dump_json(OUT/'input_manifest.json',manifest)
    print('PREPARED',len(panel),'panel rows; 368 weather days; raw sums and hashes match',flush=True)


def calendar_hac(X,y,mu,dates,maxlag):
    """GLM 점수로 HAC 공분산을 계산한다. 제외된 날짜를 붙여서 시차를 줄이지 않는다."""
    score=X*(y-mu)[:,None]
    meat=score.T@score
    day=pd.DatetimeIndex(dates).to_numpy(dtype='datetime64[D]').astype(int)
    positions={value:i for i,value in enumerate(day)}
    # Bartlett 가중치로 실제 달력상 1~7일 떨어진 점수만 곱한다.
    for lag in range(1,maxlag+1):
        pairs=[(i,positions[value-lag]) for i,value in enumerate(day) if value-lag in positions]
        if not pairs:
            continue
        left,right=np.asarray(pairs).T
        cross=score[left].T@score[right]
        meat+=(1-lag/(maxlag+1))*(cross+cross.T)
    bread=np.linalg.inv(X.T@(mu[:,None]*X))
    n,p=X.shape
    cov=bread@meat@bread*(n/(n-p))
    return (cov+cov.T)/2


def fit_description(frame,outcome,variant):
    """고정한 시차·달력·온도 사양으로 준포아송 평균과 HAC 불확실성을 적합한다."""
    d=frame.copy().sort_values('date').reset_index(drop=True)
    lagcols=[f'rain_lag{k}' for k in range(8)] if variant=='unconstrained_lags' else ['lag0','lag12','lag37']
    temp='tmax_c' if variant=='current_temperature' else 'temp_previous'
    formula='1 + '+' + '.join(lagcols)+f" + C(dow) + holiday + chuseok + cr(time, df={CFG['time_spline_df']}, constraints='center') + cr({temp}, df={CFG['temperature_spline_df']}, constraints='center')"
    design=patsy.dmatrix(formula,d,return_type='dataframe')
    # 추석 제외 민감도는 원래 날짜와 스플라인을 유지한 상태에서 행만 제외한다.
    keep=d.chuseok.eq(0).to_numpy() if variant=='exclude_chuseok' else np.ones(len(d),dtype=bool)
    d=d.loc[keep].reset_index(drop=True);design=design.loc[keep].reset_index(drop=True)
    zero_cols=[c for c in design if c!='Intercept' and np.allclose(design[c],0)]
    design=design.drop(columns=zero_cols)
    X=design.to_numpy();rank=np.linalg.matrix_rank(X)
    assert rank==X.shape[1],('rank_deficient',variant,rank,X.shape)
    # 금액은 수치 안정화를 위해 100만 원자료 단위로만 나눈다. 통화 단위 가정이 아니다.
    unit=1.0 if outcome=='count' else 1_000_000.0
    y=d[outcome].to_numpy(float)/unit
    assert (y>0).all()
    model=sm.GLM(y,X,family=sm.families.Poisson())
    result=model.fit(scale='X2',maxiter=200,tol=1e-10)
    assert result.converged and np.isfinite(result.params).all()
    cov=calendar_hac(X,y,result.mu,d.date,CFG['hac_lags'])
    eigen,vectors=np.linalg.eigh(cov)
    assert eigen.min() >= -1e-8*max(1,eigen.max())
    cov=(vectors*np.maximum(eigen,0))@vectors.T
    residual=(y-result.mu)/np.sqrt(result.mu)
    ac=acf(residual,nlags=14,fft=False)
    lb=acorr_ljungbox(residual,lags=[7,14],return_df=True)
    diagnostic={'n':len(d),'parameters':X.shape[1],'rank':rank,'condition_number':float(np.linalg.cond(X)),
                'converged':bool(result.converged),'pearson_dispersion_scaled_outcome':float(result.scale),
                'outcome_scale':unit,'residual_acf1':float(ac[1]),'residual_acf7':float(ac[7]),'residual_acf14':float(ac[14]),
                'ljung_box_p7':float(lb.loc[7,'lb_pvalue']),'ljung_box_p14':float(lb.loc[14,'lb_pvalue']),
                'dropped_zero_columns':','.join(zero_cols)}
    return d,design,result,cov,unit,diagnostic


def contrasts(d,design,result,cov,unit,seed):
    """실제 기준 이상 강수일 하나만 끈 원척도 시나리오로 당일·이후·8일 차이를 만든다."""
    dates={date:i for i,date in enumerate(d.date)}
    rowids=[];lag_columns=[];anchor_dates=[]
    # 8일 모두 관찰되는 강수일만 시나리오 시작점으로 쓴다. 중첩은 독립 사건으로 세지 않는다.
    for _,r in d[d.R.eq(1)].iterrows():
        trajectory=[r.date+pd.Timedelta(days=k) for k in range(8)]
        if not all(date in dates for date in trajectory):
            continue
        rowids.extend(dates[date] for date in trajectory);anchor_dates.append(str(r.date.date()))
        for k in range(8):
            col=f'rain_lag{k}' if 'rain_lag0' in design else ('lag0' if k==0 else 'lag12' if k<=2 else 'lag37')
            lag_columns.append(design.columns.get_loc(col))
    assert len(anchor_dates)>=10
    Xon=design.to_numpy()[rowids].copy();Xoff=Xon.copy()
    Xoff[np.arange(len(rowids)),lag_columns]-=1
    n=len(anchor_dates)
    def summarize(beta):
        """동일 계수 벡터로 두 시나리오를 계산하여 대비의 공분산을 보존한다."""
        on=np.exp(Xon@beta)*unit;off=np.exp(Xoff@beta)*unit
        on=on.reshape(n,8,-1).mean(axis=0);off=off.reshape(n,8,-1).mean(axis=0)
        diff=on-off
        return np.vstack([100*diff[0]/off[0],100*diff[1:].sum(axis=0)/off[1:].sum(axis=0),
                          100*diff.sum(axis=0)/off.sum(axis=0),diff[0],diff[1:].sum(axis=0),diff.sum(axis=0)])
    point=summarize(result.params[:,None])[:,0]
    draws=np.random.default_rng(seed).multivariate_normal(result.params,cov,size=CFG['simulation_draws']).T
    simulated=summarize(draws)
    assert np.isfinite(simulated).all()
    bounds=np.quantile(simulated,[.025,.975],axis=1)
    out={'scenario_rain_days':n,'scenario_first':anchor_dates[0],'scenario_last':anchor_dates[-1]}
    for i,name in enumerate(['d0_pct','a_pct','c_pct','d0_units','a_units','c_units']):
        out[name]=float(point[i]);out[name+'_lo']=float(bounds[0,i]);out[name+'_hi']=float(bounds[1,i])
    # 보충률은 분모가 당일 감소량일 때만 점추정 보조치로 산출한다.
    out['offset_fraction_point']=float(point[4]/(-point[3])) if point[3]<0 else None
    out['c_interval_halfwidth_pct']=float((bounds[1,2]-bounds[0,2])/2)
    eps=CFG['equivalence_margin_pct']
    if out['d0_pct_hi'] < -eps and out['a_pct_lo']>0 and out['c_pct_lo']>-eps:
        out['classification']='1_반등_허용범위내'
    elif out['d0_pct_hi'] < -eps and out['c_pct_hi'] < -eps:
        out['classification']='2_누적감소남음'
    elif out['d0_pct_lo'] > -eps and out['c_pct_lo'] > -eps:
        out['classification']='3_5pct감소근거없음'
    else:
        out['classification']='4_판정유보'
    return out


def explain():
    """12개 지역·업종군과 금액 보조, 4개 민감도를 실행하고 정밀도만 먼저 출력한다."""
    panel=pd.read_csv(OUT/'daily_panel.csv',parse_dates=['date'])
    records=[];diagnostics=[];curves=[];fits=[];errors=[]
    variants=['main']+CFG['sensitivity']
    for (region,group),allrows in panel.groupby(['region','group']):
        for outcome in ['count','amount']:
            for variant in variants:
                key={'region':region,'group':group,'outcome':outcome,'variant':variant}
                scope='all' if variant=='include_corporate' else 'personal'
                frame=allrows[allrows.scope.eq(scope)]
                # 수치 실패를 숨기지 않고 별도 파일에 보존한다. 실패한 모형은 판정하지 않는다.
                try:
                    d,design,result,cov,unit,diag=fit_description(frame,outcome,variant)
                    seed=CFG['seed']+int(hashlib.sha256(str(key).encode()).hexdigest()[:6],16)
                    record=contrasts(d,design,result,cov,unit,seed)
                    diagnostics.append(key|diag);records.append(key|record)
                    if variant=='main':
                        fits.extend({'region':region,'group':group,'outcome':outcome,'date':date,'observed':obs,'fitted':float(mu*unit)}
                                    for date,obs,mu in zip(d.date,d[outcome],result.mu))
                        for lag in range(8):
                            col='lag0' if lag==0 else 'lag12' if lag<=2 else 'lag37'
                            i=design.columns.get_loc(col);beta=result.params[i];se=np.sqrt(cov[i,i])
                            curves.append(key|{'lag':lag,'relative_pct':100*np.expm1(beta),'lo':100*np.expm1(beta-1.96*se),'hi':100*np.expm1(beta+1.96*se)})
                except (AssertionError,ValueError,np.linalg.LinAlgError) as exc:
                    errors.append(key|{'error':repr(exc)})
        print('MODEL FINISHED',region,group,'(estimates hidden)',flush=True)
    result=pd.DataFrame(records)
    save_csv('effects_all.csv',result);save_csv('model_diagnostics.csv',pd.DataFrame(diagnostics))
    save_csv('lag_curves.csv',pd.DataFrame(curves));save_csv('fitted_series.csv',pd.DataFrame(fits))
    dump_json(OUT/'model_errors.json',errors)
    precision=result[result.variant.eq('main')][['region','group','outcome','c_interval_halfwidth_pct']]
    save_csv('precision_blind.csv',precision)
    count=precision[precision.outcome.eq('count')]
    nwide=int((count.c_interval_halfwidth_pct>CFG['equivalence_margin_pct']).sum())
    note=f"정밀도 선확인: 점추정치와 분류를 열기 전, 주 결제건수 {len(count)}개 중 {nwide}개의 누적 구간 반폭이 5%p를 초과함. 설정을 변경하지 않음. 불확실한 결과는 유보하며, 이 점검은 설계의 독립적 사전등록이 아님.\n"
    (OUT/'precision_before_estimates.md').write_text(note)
    print(note,flush=True);print('MODEL_ERRORS',len(errors),flush=True)


def forecast_frame(d):
    """모든 카드 예측변수를 과거 shift만으로 생성해 미래 결제 누출을 방지한다."""
    d=d.copy().sort_values('date').reset_index(drop=True)
    hist=pd.concat([d['count'].shift(7*k) for k in range(1,5)],axis=1)
    d['baseline']=hist.mean(axis=1);d['baseline_weeks']=hist.notna().sum(axis=1)
    d['lag7ratio']=np.log(d['count'].shift(7)/d.baseline)
    d['trend']=d.time/184
    d['temp_scaled']=d.temp_forecast/30
    return d


def forecast_design(d,oracle):
    """조건부 모형만 당일 실제 강수 입력을 허용하고 두 모형의 나머지 입력은 같게 둔다."""
    columns={'Intercept':np.ones(len(d)), 'trend':d.trend.to_numpy(), 'lag7ratio':d.lag7ratio.to_numpy(),
             'holiday':d.holiday.to_numpy(),'chuseok':d.chuseok.to_numpy(),
             'temp_scaled':d.temp_scaled.to_numpy(),'rainpast23':d.rainpast23.to_numpy(),'rainpast48':d.rainpast48.to_numpy()}
    for dow in range(1,7):
        columns[f'dow{dow}']=d.dow.eq(dow).to_numpy(float)
    if oracle:
        columns['perfect_current_rain']=d.R.to_numpy()
    return pd.DataFrame(columns,index=d.index)


def forecast():
    """7일마다 과거 자료로 재학습하여 매일 1일 앞 조건부·엄격 기준 성능을 산출한다."""
    panel=pd.read_csv(OUT/'daily_panel.csv',parse_dates=['date'])
    predictions=[];audits=[];failures=[]
    for (region,group),frame in panel[panel.scope.eq('personal')].groupby(['region','group']):
        d=forecast_frame(frame)
        valid=d.baseline_weeks.ge(CFG['forecast_training_min_baseline_weeks'])
        d=d.loc[valid].copy()
        first=pd.Timestamp(CFG['forecast_start']);last=d.date.max()
        for start in pd.date_range(first,last,freq=f"{CFG['forecast_refit_days']}D"):
            end=min(start+pd.Timedelta(days=CFG['forecast_refit_days']-1),last)
            train=d[d.date<start];test=d[d.date.between(start,end)]
            assert train.date.max()<test.date.min() and test.baseline_weeks.eq(4).all()
            for model_name,oracle in [('strict_past',False),('perfect_rain_conditional',True)]:
                X=forecast_design(train,oracle);Xt=forecast_design(test,oracle)
                # 학습 때 전부 0인 추석 표시 등은 계수를 추정할 수 없어 제외하고 기록한다.
                kept=[c for c in X if c=='Intercept' or X[c].std()>1e-12]
                X=X[kept];Xt=Xt[kept]
                try:
                    assert np.linalg.matrix_rank(X.to_numpy())==len(kept)
                    fit=sm.GLM(train['count'].to_numpy(float),X.to_numpy(),offset=np.log(train.baseline),family=sm.families.Poisson()).fit(scale='X2',maxiter=200,tol=1e-9)
                    assert fit.converged
                    pred=fit.predict(Xt.to_numpy(),offset=np.log(test.baseline))
                    assert np.isfinite(pred).all() and (pred>0).all()
                except (AssertionError,ValueError,np.linalg.LinAlgError) as exc:
                    failures.append({'region':region,'group':group,'model':model_name,'train_end':str(train.date.max()),'error':repr(exc)})
                    pred=np.full(len(test),np.nan)
                for (_,row),value in zip(test.iterrows(),pred):
                    predictions.append({'region':region,'group':group,'date':row.date,'model':model_name,'actual':row['count'],'prediction':float(value),'baseline':row.baseline,'rain':int(row.R),'train_end':train.date.max(),
                                        'card_feature_latest':row.date-pd.Timedelta(days=7),'weather_feature_latest':row.date if oracle else row.date-pd.Timedelta(days=2), 'uses_perfect_current_rain':oracle})
                audits.append({'region':region,'group':group,'model':model_name,'train_n':len(train),'train_end':str(train.date.max().date()),'test_start':str(test.date.min().date()),'test_end':str(test.date.max().date()),'columns':','.join(kept),'dropped':','.join(c for c in forecast_design(train,oracle) if c not in kept)})
        print('FORECAST FINISHED',region,group,flush=True)
    pred=pd.DataFrame(predictions)
    # 같은 날짜의 기준 모형을 한 번만 추가한다.
    baseline=pred[pred.model.eq('strict_past')].copy();baseline['model']='weekday4_baseline';baseline['prediction']=baseline.baseline
    baseline['uses_perfect_current_rain']=False;baseline['weather_feature_latest']=pd.NaT
    pred=pd.concat([pred,baseline],ignore_index=True)
    save_csv('forecast_predictions.csv',pred);save_csv('forecast_fit_audit.csv',pd.DataFrame(audits));dump_json(OUT/'forecast_errors.json',failures)
    metrics=[]
    for (region,group,model),part in pred.groupby(['region','group','model']):
        for subset in ['all','rain']:
            z=part if subset=='all' else part[part.rain.eq(1)]
            valid=z.prediction.notna();a=z.loc[valid,'actual'].to_numpy();p=z.loc[valid,'prediction'].to_numpy();base=z.loc[valid,'baseline'].to_numpy()
            threshold=1-CFG['decline_threshold'];truth=a<=threshold*base;guess=p<=threshold*base
            tp=int((truth&guess).sum());fp=int((~truth&guess).sum());fn=int((truth&~guess).sum());tn=int((~truth&~guess).sum())
            precision=tp/(tp+fp) if tp+fp else np.nan;recall=tp/(tp+fn) if tp+fn else np.nan
            f1=2*tp/(2*tp+fp+fn) if truth.sum()>0 else np.nan
            metrics.append({'region':region,'group':group,'model':model,'subset':subset,'n':len(a),'failed_n':int((~valid).sum()),'MAE':np.mean(abs(a-p)),'RMSE':np.sqrt(np.mean((a-p)**2)),'WAPE_pct':100*np.sum(abs(a-p))/np.sum(a),'positive_rate':float(truth.mean()),'precision':precision,'recall':recall,'F1':f1,'TP':tp,'FP':fp,'FN':fn,'TN':tn})
    save_csv('forecast_metrics.csv',pd.DataFrame(metrics))
    # 실제 t일 강수를 바꿔도 strict 모형 입력은 변하지 않는지 확인한다.
    probe=d.copy();altered=d.copy();altered['R']=1-altered.R
    assert np.array_equal(forecast_design(probe,False),forecast_design(altered,False))
    assert not np.array_equal(forecast_design(probe,True),forecast_design(altered,True))
    assert (pd.to_datetime(pred.train_end)<pd.to_datetime(pred.date)).all()
    assert (pd.to_datetime(pred.card_feature_latest)<pd.to_datetime(pred.date)).all()
    print('FORECAST_ERRORS',len(failures),flush=True)


def telecom():
    """월별 시간대 표만 코드 접두부 기준으로 요약한다. 경계 검증 완료로 표현하지 않는다."""
    rows=[];quality=[];hashes=[]
    for month in range(7,13):
        path=next(BASE.rglob(f'flow_time_pop_2025{month:02d}.csv'))
        before=sha(path);d=pd.read_csv(path,sep='|',dtype={'BLOCK_CD':str,'STD_YM':str})
        original=len(d);d=d.drop_duplicates();d['prefix']=d.BLOCK_CD.str[:5]
        other=~d.prefix.isin(CFG['telecom_prefixes'])
        vals=[f'TMST_{h:02d}' for h in range(24)]
        quality.append({'month':f'2025{month:02d}','raw_rows':original,'unique_rows':len(d),'duplicate_removed':original-len(d),'excluded_other_prefix_rows':int(other.sum()),'excluded_population_share_pct':100*d.loc[other,vals].to_numpy().sum()/d[vals].to_numpy().sum()})
        for prefix,region in CFG['telecom_prefixes'].items():
            z=d[d.prefix.eq(prefix)];sums=z[vals].sum();den=sums.sum()
            for hour in range(24):
                rows.append({'month':f'2025{month:02d}','prefix':prefix,'region':region,'hour':hour,'population_indicator':float(sums.iloc[hour]),'within_month_hour_share':float(sums.iloc[hour]/den),
                             'grids':len(z),'x_min':float(z.X_COORD.min()),'x_max':float(z.X_COORD.max()),'y_min':float(z.Y_COORD.min()),'y_max':float(z.Y_COORD.max())})
        assert before==sha(path);hashes.append({'path':str(path),'sha256':before})
    save_csv('telecom_hour_context.csv',pd.DataFrame(rows));save_csv('telecom_quality.csv',pd.DataFrame(quality));dump_json(OUT/'telecom_sources.json',hashes)
    print('TELECOM SAVED: 6 months; actual off-prefix counts recorded; boundary mapping unverified',flush=True)


def figures():
    """추정·예측·통신의 역할을 구분하는 정적 그림을 만든다."""
    effects=pd.read_csv(OUT/'effects_all.csv');main=effects[(effects.variant=='main')&(effects.outcome=='count')].copy()
    fig,axes=plt.subplots(1,2,figsize=(12,7),sharey=True)
    main=main.sort_values(['region','group']).reset_index(drop=True)
    labels=[REG_EN[r].split(' (')[0]+' / '+GROUP_EN[g] for r,g in zip(main.region,main.group)]
    for ax,metric,title in zip(axes,['d0_pct','c_pct'],['Day 0: % of day-0 baseline','Days 0-7: % of 8-day baseline']):
        ax.errorbar(main[metric],np.arange(len(main)),xerr=[main[metric]-main[metric+'_lo'],main[metric+'_hi']-main[metric]],fmt='o',capsize=3,color='#274c77')
        ax.axvline(0,color='gray',lw=1);ax.axvspan(-5,5,alpha=.10,color='gray');ax.set_title(title);ax.grid(axis='x',alpha=.2)
    axes[0].set_yticks(np.arange(len(main)),labels,fontsize=8);axes[0].invert_yaxis()
    fig.suptitle('Rain >=10 mm: adjusted associations, not causal loss estimates')
    fig.text(.5,.01,'Quasi-Poisson; calendar HAC(7); nominal 95% intervals; public rain dash assumed zero',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.03,1,.95]);fig.savefig(OUT/'01_count_associations.png',dpi=170);plt.close(fig)
    met=pd.read_csv(OUT/'forecast_metrics.csv');rain=met[met.subset.eq('rain')]
    fig,ax=plt.subplots(figsize=(12,6));labels=[]
    for j,((region,group),part) in enumerate(rain.groupby(['region','group'])):
        labels.append(REG_EN[region].split(' (')[0]+'\n'+GROUP_EN[group])
        for i,(model,color) in enumerate([('weekday4_baseline','#b0b0b0'),('strict_past','#577590'),('perfect_rain_conditional','#d68645')]):
            value=part.loc[part.model.eq(model),'WAPE_pct'].iloc[0]
            ax.bar(j+(i-1)*.25,value,width=.25,color=color,label=model if j==0 else None)
    ax.set_xticks(range(len(labels)),labels,fontsize=7,rotation=30,ha='right');ax.set_ylabel('Rain-day WAPE (%)');ax.legend(fontsize=8)
    ax.set_title('Out-of-time predictions: perfect-rain input is NOT observed forecast skill');fig.tight_layout();fig.savefig(OUT/'02_rain_prediction_error.png',dpi=170);plt.close(fig)
    tel=pd.read_csv(OUT/'telecom_hour_context.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for ax,(region,part) in zip(axes,tel.groupby('region')):
        for month,z in part.groupby('month'):
            ax.plot(z.hour,100*z.within_month_hour_share,label=str(month))
        ax.set_title(REG_EN[region].split(' (')[0]);ax.set_xlabel('Hour');ax.set_xticks([0,6,12,18,23]);ax.grid(alpha=.2)
    axes[0].set_ylabel('Share of summed hourly indicator (%)');axes[1].legend(fontsize=7,ncol=2)
    fig.suptitle('Monthly mean activity profiles: NOT rain-day population changes')
    fig.tight_layout();fig.savefig(OUT/'03_telecom_context.png',dpi=170);plt.close(fig)


def self_check():
    """HAC의 구현과 원척도 변화율의 기간 분모를 작은 독립 예제로 검사한다."""
    rng=np.random.default_rng(431);n=120
    X=np.column_stack([np.ones(n),rng.normal(size=n)])
    y=rng.poisson(np.exp(X@np.array([3.0,.2])))
    fit=sm.GLM(y,X,family=sm.families.Poisson()).fit(cov_type='HAC',cov_kwds={'maxlags':7,'use_correction':True})
    ours=calendar_hac(X,y,fit.mu,pd.date_range('2025-01-01',periods=n),7)
    assert np.allclose(ours,fit.cov_params(),rtol=1e-6,atol=1e-10)
    # 하루 -10, 이후 +10이라면 원척도 누적은 0. 반등이 없으면 8일 기준 -1.25%이다.
    baseline=np.repeat(100.,8);difference=np.array([-10.,10.,0,0,0,0,0,0])
    assert np.isclose(100*difference.sum()/baseline.sum(),0)
    assert np.isclose(100*(-10)/baseline.sum(),-1.25)
    # 미래 카드값을 크게 바꿔도 그 이전 날짜의 예측 입력이 변하지 않아야 한다.
    panel=pd.read_csv(OUT/'daily_panel.csv',parse_dates=['date'])
    part=panel[panel.scope.eq('personal')].groupby(['region','group']).get_group(('강원 춘천시','외식')).sort_values('date').copy()
    altered=part.copy();cutoff=pd.Timestamp('2025-09-15')
    altered.loc[altered.date>cutoff,'count']*=10
    original_features=forecast_frame(part);altered_features=forecast_frame(altered)
    cols=['baseline','baseline_weeks','lag7ratio']
    assert np.allclose(original_features.loc[original_features.date<=cutoff,cols],
                       altered_features.loc[altered_features.date<=cutoff,cols],equal_nan=True)
    dump_json(OUT/'self_check.json',{'calendar_hac_matches_statsmodels':True,'period_denominator_fixture':True,
                                   'future_card_mutation_does_not_change_prior_features':True})
    print('SELF CHECK PASS',flush=True)


def finalize():
    """모든 산출물의 상태·버전·원본 보존을 다시 확인한다."""
    manifest=json.loads((OUT/'input_manifest.json').read_text())
    assert manifest['config_sha256']==sha(CFG_PATH)
    assert all(sha(Path(row['path']))==row['sha256'] for row in manifest['sources'])
    telecom_sources=json.loads((OUT/'telecom_sources.json').read_text())
    assert all(sha(Path(row['path']))==row['sha256'] for row in telecom_sources)
    assert json.loads((OUT/'model_errors.json').read_text())==[]
    assert json.loads((OUT/'forecast_errors.json').read_text())==[]
    assert all(json.loads((OUT/'self_check.json').read_text()).values())
    effects=pd.read_csv(OUT/'effects_all.csv');pred=pd.read_csv(OUT/'forecast_predictions.csv')
    assert len(effects[effects.variant.eq('main')])==24
    assert len(effects)==120
    assert not pred.duplicated(['region','group','date','model']).any()
    assert len(pred)==12*128*3
    assert pred.prediction.notna().all() and pred.prediction.gt(0).all()
    assert len(pd.read_csv(OUT/'forecast_metrics.csv'))==72
    assert len(pd.read_csv(OUT/'telecom_hour_context.csv'))==288
    dump_json(OUT/'run_validation.json',{'completed_at':datetime.now().astimezone().isoformat(),'config_sha256':sha(CFG_PATH),'script_sha256':sha(Path(__file__)),
              'source_hashes_unchanged':len(manifest['sources'])+len(telecom_sources),'main_models':24,'all_models':len(effects),'prediction_rows':len(pred),
              'effect_fit_failures':0,'forecast_fit_failures':0,'self_checks_passed':True,
              'versions':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'statsmodels':sm.__version__,'matplotlib':matplotlib.__version__,'patsy':patsy.__version__}})
    print('FINAL VALIDATION PASS',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','explain','forecast','telecom','figures','check','finalize'])
    stage=parser.parse_args().stage
    {'prepare':prepare,'explain':explain,'forecast':forecast,'telecom':telecom,'figures':figures,'check':self_check,'finalize':finalize}[stage]()
