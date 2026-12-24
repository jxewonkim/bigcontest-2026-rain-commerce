# 후속 분석: 보충 비율, 예측, 의무휴업 민감도

`01_rain_baseline`의 산출물을 읽는다. 결과는 [results.md](results.md)에 있다.

- `followup.py recovery`: 이후 7일의 보충 비율을 계수 모의추출 4,000회로 계산한다.
- `followup.py predict`: 강수 계수 하나만 쓰는 예측 모형을 기존 세 모형과 비교한다.
- `followup.py closure`: 대형마트 의무휴업일을 넣은 민감도 분석이다. 2025년 공식 지정일을 확인하지 못해 둘째·넷째 일요일로 가정한 달력을 썼다. 근거와 미확인 범위는 [closure_evidence.md](closure_evidence.md)에 있다.

```sh
uv run followup.py recovery
uv run followup.py predict
uv run followup.py closure
uv run verify_followup.py
```
