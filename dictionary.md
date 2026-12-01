# 용어 사전

대화와 문서에서 쓰는 용어의 뜻을 적는다. 사용자와 합의한 것만 적는다.

- **allocator**: bit 선택기와 메모리 할당기를 합친 전체. (2026-11-25)
  - bit 선택기: 요청 시작 때 VRAM 예산과 프롬프트 길이로 KV 형식과 4bit로 내릴 층을 고르는 부분(progress.md 결정 2, 3, 6). 
  - 일정 bit 만 읽게 하는것까지 포함한다.
  - 메모리 할당기: KV, 강등 구간, 일시 텐서를 arena 안 고정 오프셋에 두는 부분(progress.md 결정 5).
- **calibration**: 모델마다 한 번 만드는 allocator 입력. KL 손실표, 메모리 trace, 묶음 과제 보정 셋이다. (2026-11-25)
  - KL 손실표: 층별 8→4 KL과 KV 4bit의 KL.
  - 메모리 trace: 길이 몇 개에서 기록한 할당 trace. 메모리 모델과 일시 arena 배치를 여기서 만든다.
  - 묶음 과제 보정: KL 순서를 4개 층씩 묶어 변수 추적 문항으로 lp_sum과 생성 길이 변화를 재고, KL 예측에서 벗어난 묶음만 쪼개 다시 재서 얻는 순서 보정(`adaptive_weight/calib_group_probe.py`).