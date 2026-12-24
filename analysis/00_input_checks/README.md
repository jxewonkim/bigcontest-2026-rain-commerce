# 입력 점검

`verify_inputs.py`는 두 가지 일을 한다.

- 기상청 날씨누리의 2025년 7~12월 일별 관측표(서울 108, 춘천 101)를 `weather_public_html/`에 내려받아 날짜 완결성을 확인한다.
- 카드 데이터1을 업종별로 훑어 184일 모두 관측되는지, 10건 미만 셀의 비중이 얼마인지 센다. 이 결과(`industry_observed_small_cells.csv`)가 `03_vulnerability`의 업종 선정에 쓰인다.

`selected_industry_groups.json`은 날씨와 결합하기 전에 고정한 6개 업종군이다.

```sh
python3 verify_inputs.py
```
