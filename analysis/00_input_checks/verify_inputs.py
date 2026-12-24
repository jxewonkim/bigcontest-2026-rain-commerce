from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
import calendar, csv, hashlib, html, json, re, subprocess, unicodedata

WORK = Path(__file__).resolve().parent
BASE = WORK.parent.parent
RAW = WORK/'weather_public_html'
RAW.mkdir(exist_ok=True)
GROUPS = {
 '외식': ['한식','중식','일식','양식','패스트푸드'],
 '커피·제과': ['커피전문점','제과점'],
 '편의점': ['편의점'],
 '할인점·슈퍼마켓·양판점': ['할인점/슈퍼마켓/양판점'],
 '약국': ['약국'],
 '미용': ['미용실','미용서비스'],
 '주유소': ['주유소'],
 '영화·공연': ['영화/공연'],
}

def savecsv(path,rows):
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def text(cell):return ' '.join(html.unescape(re.sub('<[^>]+>',' ',cell)).split())

def fetch(task):
 stn,month=task
 url=f'https://www.weather.go.kr/w/weather/land/past-obs/obs-by-day.do?stn={stn}&yy=2025&mm={month}&obs=1'
 path=RAW/f'kma_{stn}_2025{month:02d}.html'
 if not path.exists():subprocess.run(['curl','-fsSL','--max-time','30',url,'-o',str(path)],check=True)
 s=path.read_text()
 pos=s.index('날씨달력');table=s[pos:s.index('</table>',pos)+8]
 assert f'2025년 {month}월' in table
 assert ('서울' if stn==108 else '춘천') in table
 rows=re.findall(r'<tr[^>]*>(.*?)</tr>',table,re.S)
 days=None;out=[]
 for row in rows:
  cells=[text(c) for c in re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>',row,re.S)]
  if any(re.fullmatch(r'\d+일',c) for c in cells):days=[int(c[:-1]) if re.fullmatch(r'\d+일',c) else None for c in cells];continue
  if days and any('일강수량' in c for c in cells):
   assert len(cells)==len(days)
   for d,c in zip(days,cells):
    if d is None:continue
    rain=re.search(r'일강수량:\s*([-\d.]+)(?:mm)?',c)
    temp=re.search(r'최고기온:\s*(-?\d+(?:\.\d+)?)℃',c)
    assert rain and temp,(stn,month,d,c)
    raw=rain.group(1);rn=None if raw=='-' else float(raw)
    out.append({'station':stn,'date':date(2025,month,d).isoformat(),'rain_mm_numeric':rn,'rain_raw':raw,'rain_marker_unresolved':int(raw=='-'),'tmax_c':float(temp.group(1)),'source_url':url})
   days=None
 assert len(out)==calendar.monthrange(2025,month)[1],(stn,month,len(out))
 return out,{'station':stn,'month':month,'url':url,'file':str(path.relative_to(WORK)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}

results=list(ThreadPoolExecutor(max_workers=2).map(fetch,[(s,m) for s in [108,101] for m in range(7,13)]))
weather=sorted([r for rows,_ in results for r in rows],key=lambda r:(r['station'],r['date']))
assert len(weather)==368 and len({(r['station'],r['date']) for r in weather})==368
savecsv(WORK/'weather_daily_public_preview.csv',weather)
weather_summary=[];events=[]
for stn in [108,101]:
 rows=[r for r in weather if r['station']==stn]
 for threshold in [10,30]:
  runs=[];current=[]
  for r in rows:
   if r['rain_mm_numeric'] is not None and r['rain_mm_numeric']>=threshold:current.append(r)
   elif current:runs.append(current);current=[]
  if current:runs.append(current)
  # Confirmed below-threshold numeric days separate events even if '-' is unknown.
  minimum_clusters=0;in_possible_cluster=False
  for r in rows:
   value=r['rain_mm_numeric']
   if value is not None and value>=threshold:
    if not in_possible_cluster:minimum_clusters+=1
    in_possible_cluster=True
   elif value is not None:in_possible_cluster=False
  for n,run in enumerate(runs,1):
   events.append({'station':stn,'threshold_mm':threshold,'numeric_run_id':n,'start':run[0]['date'],'end':run[-1]['date'],'days':len(run),'rain_total_mm':sum(r['rain_mm_numeric'] for r in run),'status':'numeric >= threshold run; dash markers unresolved, not final ASOS episode'})
  weather_summary.append({'station':stn,'threshold_mm':threshold,'confirmed_days':sum(len(r) for r in runs),'numeric_runs':len(runs),'confirmed_separated_clusters_min':minimum_clusters,'unresolved_dash_days':sum(r['rain_marker_unresolved'] for r in rows)})
savecsv(WORK/'rain_numeric_runs_preview.csv',events)

source=next(p for p in BASE.rglob('*.txt') if unicodedata.normalize('NFC',p.name)=='신한카드_빅콘테스트2026_데이터1.txt')
source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
stats=defaultdict(lambda: {'rows':0,'count':0,'small_count':0,'amount':0,'small_amount':0,'days':set()})
gstats=defaultdict(lambda: {'rows':0,'count':0,'small_count':0,'amount':0,'small_amount':0,'days':set()})
lookup={ind:g for g,inds in GROUPS.items() for ind in inds}
corp=0;total=0
with source.open(encoding='cp949',newline='') as f:
 for r in csv.DictReader(f,delimiter='\t'):
  total+=1
  if r['SEX_CCD']=='법인':corp+=1;continue
  reg=r['MCT_SGG_CD'];ind=r['MCT_RY_CD'];cnt=int(r['USE_CNT']);amt=int(r['TS_AT'])
  targets=[stats[(reg,ind)]]
  if ind in lookup:targets.append(gstats[(reg,lookup[ind])])
  for item in targets:
   item['rows']+=1;item['count']+=cnt;item['amount']+=amt;item['days'].add(r['TA_YMD'])
   if cnt<10:item['small_count']+=cnt;item['small_amount']+=amt

def clean(reg,name,x):
 return {'region':reg,'industry':name,'rows':x['rows'],'total_transactions':x['count'],'small_observed_cell_transactions':x['small_count'],'small_observed_cell_count_share_pct':100*x['small_count']/x['count'],'total_amount_raw':x['amount'],'small_observed_cell_amount_share_pct':100*x['small_amount']/x['amount'],'observed_days':len(x['days'])}
industry=[clean(reg,name,x) for (reg,name),x in sorted(stats.items())]
groups=[clean(reg,name,x) for (reg,name),x in sorted(gstats.items())]
for g in groups:g['screen_under_2pct_both_metrics']=g['small_observed_cell_count_share_pct']<2 and g['small_observed_cell_amount_share_pct']<2
savecsv(WORK/'industry_observed_small_cells.csv',industry)
savecsv(WORK/'candidate_group_quality.csv',groups)
regional=[]
for reg in sorted({r['region'] for r in industry}):
 rs=[r for r in industry if r['region']==reg]
 regional.append({'region':reg,'industries':len(rs),'small_count_share_pct':100*sum(r['small_observed_cell_transactions'] for r in rs)/sum(r['total_transactions'] for r in rs),'industries_ge5pct':sum(r['small_observed_cell_count_share_pct']>=5 for r in rs),'industries_ge20pct':sum(r['small_observed_cell_count_share_pct']>=20 for r in rs)})
assert total==1044710 and corp==61297
assert source_hash==hashlib.sha256(source.read_bytes()).hexdigest()
summary={'created_at':datetime.now().astimezone().isoformat(),'weather_source':'KMA Weather Nuri public monthly station observations, not Data Portal original CSV','weather_rows':len(weather),'dash_policy':'preserve as unresolved, never silently zero fill; preliminary counts only','weather_summary':weather_summary,'weather_files':[manifest for _,manifest in results],'card_source':str(source),'card_sha256':source_hash,'card_rows':total,'corporate_rows_excluded':corp,'regional_quality':regional,'candidate_groups':GROUPS,'selection_status':'quality candidates, not estimates of suppressed missing data','weather_card_join_performed':False,'effect_model_fit':False}
(WORK/'verification_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps({'weather':weather_summary,'regional':regional,'groups':groups},ensure_ascii=False,indent=2))
