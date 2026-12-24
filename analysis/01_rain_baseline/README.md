# 강수 기본 분석

6개 업종군에 준포아송 시차 회귀를 적용하고 하루 앞 예측을 평가한다. 결과는 [results.md](results.md)에 있다.

| 파일 | 용도 |
|---|---|
| `analysis_config.json` | 결과를 보기 전에 고정한 설정 |
| `analysis.py` | 원본 집계, 설명 모형, 순차 예측, 통신 요약, 그림, 검증 |

```sh
uv run analysis.py prepare
uv run analysis.py check
uv run analysis.py explain
uv run analysis.py forecast
uv run analysis.py telecom
uv run analysis.py figures
uv run analysis.py finalize
```

`explain`은 추정값을 화면에 내지 않고 구간 폭만 먼저 기록한다. `perfect_rain_conditional` 모형은 당일 강수를 미리 안다고 가정한 실험이며 실제 예보 성능이 아니다.

두 번째 단계(`02_rain_followup`)가 이 폴더의 코드와 설정 해시를 확인하므로 두 파일을 고치면 그 단계가 멈춘다.
