# HANDOFF — quant (2026-11-29)

작업 디렉터리는 `/home/r97002way/quant`다. 수치와 근거의 원본은 `progress.md`다. 용어는 `dictionary.md`의 뜻으로만 쓰고, 새 용어는 사용자에게 묻는다(`CLAUDE.md`).

## 목표
- Qwen3-8B(MatGPTQ 중첩 8→4 체크포인트)를 R9700 한 장의 VRAM 예산(12 GiB, 결정 4로 9·10 GiB 추가) 안에서 4k~32k 요청으로 돌린다.
- 요청 시작 때 bit 선택기가 프롬프트 길이로 KV 형식(bf16/4bit)과 8→4로 내릴 층을 고른다. 필요 없어진 층은 호스트 RAM 사본에서 8bit로 되돌린다(결정 1~6, progress.md:11-18).
- 세울 주장: 같은 예산에서 요청별 선택이 고정 구성 하나보다 길이 분포 평균 정확도가 높다. 문장은 초안이고 사용자 확인 전이다(progress.md:33-48).

## 현재 상태
- 마지막 작업 11/27 00:25, `.autopilot/state.json`은 `STATUS: DONE`. 돌고 있는 작업 없다.
- 경과: 08월 AWQ W8 + 점유율에 따라 층을 W4로 내리는 Adaptive-Weight(Marlin 경로, commit de37375, README.ko.md) → 11/17 MatGPTQ 843·842, 고정 8/4/3bit와 arena 측정(progress.md:118-162) → 11/23~25 새 설계 결정 1~6, bit 선택기·되돌리기·정적 배치 구현(progress.md:895-970) → 11/26~27 요청 안 bit 전환 측정(progress.md:982-1052).
- 측정된 것:
  - 한 프로세스 요청별 정책 실행(문항 400~799, KV4 모의, OOM 0). 요청별 − 고정: 10 GiB lp_sum +0.56 [+0.46, +0.65], 점수 +1.7. 9 GiB lp_sum +0.22, 점수 +3.2. 9 GiB는 32k를 받지 못한다(progress.md:965-966).
  - 이득은 변수 추적에 한정된다. LongBench-E 10 GiB lp_sum: hotpotqa −0.34 [−0.66, −0.02], 2wikimqa −0.41 [−0.73, −0.09](progress.md:44).
  - 8bit로 되돌린 뒤 로짓 최대 차이 0.0, 층당 되돌리기 3.45~3.51 ms(progress.md:910-917). 전환 시간/작업 시간 0.35~0.41%(progress.md:967).
  - 정적 배치 4k~32k 로짓 bit 일치, static이 stock보다 alloc 32k 0.50 GiB 낮다(progress.md:947-961).
  - 닫힌 루프 τ 0(prefill 8bit + decode 4bit): hotpotqa_e F1 − fixed8 +0.6 [−0.2, +1.6], 출력 같은 문항 92%, decode 속도 fixed4와 같다(progress.md:1037-1041).
- 추정: 요청별 decode 토큰당 시간 10 GiB +8.7%, 9 GiB +5.7%(시간 분리 표로 어림, progress.md:41).
- KV4는 모의 양자화라 요청 중 peak alloc이 8k 이상에서 예산을 넘는다(progress.md:969).

## 다음 할 일 · 미결
- 사용자 결정 대기(progress.md:20-31): 제안 1(8·4bit만), 제안 2(activation 8bit 안 넣음), 결정 2 수정안, 주 지표(점수/lp_sum/KL), KV 층별 내리기, 주장 문장. 혼자 정하지 않는다. `.autopilot/PROGRESS.md:60`은 결정 3 수정 여부(요청 안에서 상태 바꾸기)도 사용자 몫으로 적는다.
- step26 중 E2(`nuq4-o1p` 품질)와 E5(출력 예약 구성) 결과가 progress.md에 없다(progress.md:971은 "아직 도는 것"). `results/_queue/step26_summary.md`의 결과 파일 6~10번을 읽고 옮긴다.
- progress.md:3 머리말("11-24, 구현은 시작하지 않았다")이 본문보다 오래됐다.
- 없는 구현(progress.md:941, 973-980, 1201-1204): KV4 실제 저장과 decode attention 커널, 전용 메모리 할당기(설계는 사용자가 정한다, 결정 5), 9 GiB에서 처음부터 내린 상태로 올리는 경로(지금은 모든 층 8bit로 시작해 alloc 9.01~9.04 GiB), 최대 출력 토큰 수 계산 확정.
- 재지 않은 것: 중첩 비용(GPTQ 4bit 비교, GPU 약 3시간 추정, progress.md:1067-1072), 24k~32k 공개 벤치마크, 닫힌 루프의 KV4·32k(progress.md:1047-1052), step27(밖 과제 층 묶음 비용, `.autopilot/PROGRESS.md:59`, 큐 스크립트 없음), Qwen3-14B(어림만, progress.md:1076-1083).

## 진입점
`adaptive_weight/` 안, 지금 줄기:
- bit 선택기: `bit_selector.py`(`pick --budget 10 --prompt 16384`, `table`). 메모리 식은 `budget_table.py`의 `need()`.
- 8bit로 되돌리기: `transition.py`(`take_host_copy`, `apply_state`, `task_order`. 층 순서는 여기 한 군데). 하위 `nested_linear.py`(`promote`, `demote`), `arena.py`(`promote_prev`). 검사 `transition_check.py`.
- 정적 배치: `static_prefill.py`(기본 꺼짐), 계획 `static_plan.py`, 검사 `static_arena_check.py`.
- 요청별 대 고정 평가: `policy_run.py`(`run`, `check`, `summarize --static A26`). 문항 측정 본체 `ceiling_eval.py`(`gen_lp`), 짝 비교 `ceiling_pairs.py`, 분포 혼합 `mix_pairs.py`, LongBench `longbench_eval.py`·`longbench_lp.py`·`longbench_mix.py`.
- 요청 안 bit 전환: 열린 루프 `token_axis_probe.py`·`token_axis_summary.py`, 닫힌 루프 `token_axis_closed.py`·`token_axis_closed_summary.py`. 큐 `results/_queue/step28.sh`, `step29.sh`.
- calibration: KV4 모의와 보정 `kv_quant_sim.py`(`calib`), KL `kvq_kl_eval.py`, 묶음 과제 보정 `calib_group_probe.py`, 메모리 trace `alloc_profile.py`.
- GPU 작업은 `results/_queue/stepNN.sh` 큐로 카드별로 이어 돌렸다.

08월 AWQ 설계(지금 줄기 아님, git에 있음): `adaptive_weight/` 의 `hf_mixed_demote.py`, `inplace_w_replace.py`, `occupancy_ctrl.py`, `quantize_w8_awq.py`, `build_awq_layer_rank.py`, `plot_beat_scatter.py`, `run_beat_bench.sh`, `run_quantize_w8_awq.sh`, `run_locked_clocks.sh`, `README.md`. 최상위 `qwen_batch4_profile.py`, `qwen_ifstruct_eval.py`, `qwen_quantized_orin_example.py`(08-05), `README.md`, `README.ko.md`.

## 환경 · 의존
- Python: `/home/r97002way/venvs/llm/bin/python`(큐 스크립트의 `PY=`). torch 2.12.0+rocm10.2.0a20261009, transformers 5.20.2.
- `quantized/`: `Qwen3-8B-BF16`(16G), `Qwen3-8B-MatGPTQ-843`(6.7G, 주로 쓴다), `Qwen3-8B-MatGPTQ-842`(6.7G). README의 AWQ 경로(`quantized/Qwen3-8B-W4A16-AWQ`, `quantized_local/`)는 지금 없다.
- calibration 파일: KL 손실표 `results/20261123T120441Z_layer_rank128/summary.json`(`ceiling_eval.py --rank-json` 기본값은 이전 표라 이것을 넘긴다, progress.md:1183). KV4 보정 `adaptive_weight/results/kvq_calib_843_w8.pt`(291M, gitignore, `kv_quant_sim.py`·`policy_run.py`·`calib_group_probe.py` 기본값).
- `~/MatGPTQ`: IST-DASLab/MatGPTQ clone, 86ee3ee, 커밋 안 한 로컬 패치 둘.
  - `quant.py`: `import wandb`를 try/except로 감쌌다.
  - `src/data_utils.py`: `Salesforce/wikitext`를 쓰고, `MATGPTQ_FINEWEB_PARQUET_DIR`가 있으면 fineweb-edu를 로컬 parquet에서 읽는다. parquet은 `/home/r97002way/llm-data/raw/fineweb-edu/sample/10BT`(2026-11-29부터. 이전 경로 `~/llm-project/data/raw/...`는 llm-project trash로 없어졌다. `adaptive_weight/`의 `kvq_kl_eval.py`, `kv_quant_sim.py`, `layer_subset_kl.py`, `build_nested_layer_rank.py` 기본값도 이 경로로 바꿨다. 이전 results json의 `parquet_dir`은 옛 경로 그대로다).
  - `nested_linear.py`, `memcap_eval.py`, `time_split.py` 등이 `/home/r97002way/MatGPTQ`를 기본 경로로 쓴다.
- 843·842를 만든 정확한 명령줄은 기록에 없다. `~/MatGPTQ/scripts/run_gptq.sh`가 같은 조건(4bit, group 128, Fineweb-Edu 1,048,576토큰, seed 0)으로 맞춰져 있다(progress.md:1070).
- LongBench 데이터: `data/longbench_v1/`.

## 주의
- git: origin/main 마지막 커밋 09-03. 11월 작업(`adaptive_weight/` 새 스크립트 49개, `CLAUDE.md`, `dictionary.md`, `progress.md`, 이 HANDOFF.md)은 2026-11-29에 main에 로컬 커밋했고 push하지 않았다. push 전까지 이 기계에만 있다. 안 올린 커밋은 `git log --oneline @{u}..HEAD`로 본다. `results/`, `.autopilot/`는 큰 실행 출력이라 일부러 untracked로 두었고 이 기계에만 있다. 지울 때는 trash를 쓴다.
- VRAM 판정은 alloc 기준이다(결정 5). reserved는 지금 PyTorch 구현의 참고값이다.
- 메모리와 decode 속도 결론을 모의 KV4 값에서 내지 않는다.
- 변수 추적 점수는 이름을 많이 적는 구성에 유리하다. lp_sum·점수·f1을 같이 적는다(progress.md:28, 43).
- `bit_selector.select`와 `pick`의 `out_reserve` 기본값은 sum이다. sum이면 출력 1024토큰 이상에서 측정 구성이 예산을 넘는 칸이 생긴다(progress.md:902). `budget_table.py` 스위치는 모듈 전역이라 스레드 안전하지 않다(progress.md:899).
- `results/fused_dev`(5.4G, 11/22~23 커널 개발 덤프)는 2026-11-29에 trash했다. `.autopilot/runs/20261123-082959/PROGRESS.md`, `adaptive_weight/prefill_mlp.py` docstring, `results/20261122T162926Z_fused_final/compare_vs_baseline.md`가 아직 그 안 파일을 가리킨다. `results/_smoke_*` 3개는 스모크, `results/_queue`에 로그 232개. 정리 여부는 사용자가 정한다.
- trash한 항목은 trash를 비우기 전까지 ~/.local/share/Trash에 있고 `trash-restore`로 되돌릴 수 있다.
- vault 노트 `~/vault/wiki/designs/quant/남은 작업 2026-11-25.md`(11/25 15:47)는 결정 3 경로를 미구현으로 적지만 같은 날 17:00에 구현됐다(progress.md:1058). progress.md를 따른다.
- progress.md 안의 "PROGRESS.md N번"은 이전 자동 실행의 단계 번호다. 이전 판은 `.autopilot/runs/*/PROGRESS.md`에 있다.

## 더 읽을 것
- `progress.md`: 11-18 결정, 20-31 답을 기다리는 제안, 33-48 주장 초안, 895-970 구현과 검사, 982-1052 요청 안 bit 전환, 1154-1216 설계 수치·없는 것·안 잰 것.
- `.autopilot/PROGRESS.md`: 마지막 자동 실행(요청 안 bit 전환)의 목표, 단계, 범위 밖 목록.
- `results/_queue/step26_summary.md`, `results/20261126T112326Z_token_axis/summary.md`, `results/20261126T144001Z_token_axis_closed/closed_summary.md`.
- 기존 연구 보고서: `/home/r97002way/.local/state/search/runs/20261123-212754-23f17a/report.md`.
