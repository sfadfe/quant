# Adaptive-Weight

[English](README.md) | [한국어](README.ko.md)

제한된 단일 GPU VRAM 예산(`9 / 10 / 12 GiB`) 안에서 긴 컨텍스트(`4k–32k`) LLM을 서빙하기 위한 **통합 Layer + Bit + Channel `allocator` 및 HIP Graph 디코드 엔진**입니다.

고정 4bit로 내려 긴 컨텍스트 정확도를 잃거나 8bit 고정(`32k`에서 `15.3 GiB`)으로 OOM이 나는 대신, 중첩 MatGPTQ(`8 → 4` bit) 가중치, 8bit prefill 스트리밍, KV 우선 4bit 압축(`nuq4-o1p`), 그리고 정적 arena 위 채널 선택적 4→8bit MLP 보정을 결합합니다.

대상 모델: **Qwen3-8B-MatGPTQ-843** (`36`층, `H=4096`, `I=12288`, `nq=32`, `nkv=8`, `hd=128`, `fp16`).  
측정 장비: **AMD Radeon AI PRO R9700** (`gfx1201`, ROCm, 단일 GPU cold start).

---

## 핵심 결과

- **`9–12 GiB`에서 `4k–32k` 전 구간 W8급 정확도**: 누수 차단 OOD 다중 키 검색 벤치마크 `gutenberg_mv8`(`Suite A1`, `n=512`)에서 `unified_{12,10,9}g` 모두 **81.59%** (`fixed8_fp16` `81.74%` 대비 `-0.15 pp`, 짝지은 비열등성 PASS)를 달성했습니다. 같은 조건에서 `fixed4_kv4`는 **70.21%** (`-11.52 pp`), `layer_only_9g`는 `32k` OOM으로 **71.58%**에 그칩니다.
- **낮은 OOD Decode-KL**: 미사용 Project Gutenberg 도서(`Suite B`, `n=256`, 128토큰 teacher-forced)에서 `unified_{12,10,9}g`는 **0.0041–0.0059 nats**(`tau0` 대비 `0.11×–0.15×`, top-1 일치율 `96.3%–96.8%`)로 `fixed4_kv4`(`0.0562 nats`, `88.9%`) 대비 손실을 10배 가까이 줄입니다.
- **고정 4bit 수준의 디코드 속도 (`24/24 PASS <= 1.05×` 게이트)**: 융합 KV4 Flash-Decoding, 융합 RMSNorm+GEMV, 2단계 채널 선택적 MLP 보정을 갖춘 전용 ROCm/HIP Graph 엔진(`adaptive_weight/m1_hip_engine.py`)이 `4k–32k × {9, 10, 12 GiB}` 전 지점에서 `stock_fixed4_fp16` 대비 **0.996×–1.039×** (`11.80–18.88 ms/tok`)로 동작합니다.
- **OOM 0건 · 메모리 드리프트 0 B**: 3구간 정적 `UnifiedArena`로 live peak VRAM을 예산 안에 엄격히 유지(`<= 8.99 / 9.94 / 11.97 GiB`)하며, 혼합 길이 서빙 trace에서 **OOM 0건**과 **`alloc_drift_bytes = 0 B`**를 달성했습니다.

---

## 아키텍처

모델마다 1회 생성하는 오프라인 `calibration`과 런타임 `allocator`(`bit_selector.py` + `unified_arena.py`), 그리고 분리된 HIP 디코드 엔진(`m1_hip_engine.py`)으로 구성됩니다. 전체 설계 결정(결정 1–12)은 [`docs/intent.md`](docs/intent.md)와 [`progress.md`](progress.md)에 기록되어 있습니다.

1. **미사용 하위 비트 상시 회수 (Fixed Base `5.245 GiB`)**:
   - FP16 `lm_head`(`1.159 GiB`)를 중첩 RTN 8bit 2단계 `lm_head`(`q4_hi` 상위 512 후보 추출 + `q4_lo` 보정, `0.598 GiB`, `-0.562 GiB`)로 대체합니다.
   - `q_proj`·`o_proj`의 최하위 2bit 평면 `f3_lo`를 디코드 VRAM에서 상시 제외합니다(36층 `-0.281 GiB`).
   - 36층 전체 디코드 VRAM이 `9.012 GiB`에서 **`8.202 GiB`**(`-0.813 GiB`)로 줄어듭니다.
2. **8bit Prefill 스트리밍 (`prefill_stream.py`)**:
   - 모든 요청의 prefill은 전 36층을 8bit로 실행합니다. 고정 호스트 RAM 사본(`3.234 GiB`)에서 층 실행 직전에 하위 4bit 구간(`92 MiB`)을 올리고 직후 해제하며, 이미 디코드용으로 상주한 층은 중복 전송을 건너뜁니다(`keep_resident`).
3. **4단계 `bit_selector` (`bit_selector.py`)**:
   - **Fixed Base (`5.245 GiB`)**: 상시 4bit 가중치, 중첩 W8 `lm_head`, 디코드 메타데이터.
   - **Tier 1 (KV 우선 전환)**: 36층 전체가 예산 `B`에 들어갈 때만 FP16 KV(`147,456 B/tok`)를 유지하고, 아니면 패킹된 `nuq4-o1p`(KVQuant 방식 4bit + 상위 1% fp16 예외값, `41,164 B/tok`)로 전환합니다.
   - **Tier 2a (MLP 강등)**: 부족하면 `decode_layer_kl` 오름차순(`adaptive_weight/results/calib_top.json`)으로 MLP 하위 4bit(`72 MiB/층`)를 먼저 내려, 36층 전체 Attention `Q/O=6b, K/V=8b`(`12 MiB/층`)를 끝까지 유지합니다.
   - **Tier 2b (Attention 강등)**: 36층 MLP 하위 4bit를 모두 내린 뒤에도 부족할 때만 Attention 하위 비트를 내립니다.
4. **3구간 정적 `UnifiedArena` (`unified_arena.py`)**:
   - **Region 1**: Fixed Base (`5.245 GiB`).
   - **Region 2**: Fixed Decode Scratch (`~56 MiB`, HIP Graph 버퍼 + RoPE 캐시).
   - **Region 3 (공유 동적 풀)**: 아래쪽에서 위로 자라는 KV 캐시·prefill 임시 구간(`demote-before-pack`), 위쪽에서 아래로 배치되는 Attention/MLP 고정 슬롯으로 할당기 단편화를 제거합니다.
5. **채널 선택적 HIP Graph 디코드 (`m1_hip_engine.py`)**:
   - KV 바인딩당 단일 HIP Graph를 캡처하고 장치 측 36바이트 모드 표(`d_layer_mode[36]`: `0=4b-all`, `1=attn68+mlp4`, `2=full-3axis`)로 층별 보정 여부를 분기합니다.
   - 활성 MLP 층은 4bit Pass 1(`gate/up`, `down`) 후 `calibration` L1-평균 SwiGLU Jacobian 문턱값(`adaptive_weight/results/m1_rms_alpha.json`)을 넘는 약 16% 채널만 Pass 2에서 4→8bit 보정합니다.
   - 융합 KV4 Flash-Decoding(`m1_dattn_kv4_split_k`)은 256-entry 2-nibble `half2` LDS LUT, 64B coalesced `uint32_t` 로드, `fdot2` + DPP quad reduction, O(1) 병렬 fp32 RoPE-delta 예외값 보정을 사용합니다.

---

## 벤치마크 결과 (누수 차단 4k–32k)

모든 평가는 `verify_zero_leakage()`(`bench/datasets/bench_4k_32k_data.py`) 코드 검사로 `calibration`·개발 데이터를 차단한 뒤 `L ∈ {4k, 8k, 12k, 16k, 20k, 24k, 28k, 32k}` 8개 길이에서 측정했습니다.

### 시스템: 속도, Peak VRAM 및 Zero-Drift Trace (Suite D)

![Suite D 디코드 지연 시간과 Peak VRAM](docs/figs/20261201/suite_d_speed_vram.png)

단일 GPU(`cuda:0`, AMD R9700) cold-start 디코드 지연(`ms/tok`)과 live peak alloc VRAM(`GiB`, `max(prefill, decode)`):

| L | `stock_fixed4` (bf16) | `hipgraph_f4` (bf16 / kv4) | `unified_12g` | `unified_10g` | `unified_9g` |
| ---: | :---: | :---: | :---: | :---: | :---: |
| **4k** | 11.75 ms · 6.80 G | 9.17 / 9.56 ms | 11.80 ms (**1.004×**) · 9.33 G *(bf16)* | 11.80 ms (**1.004×**) · 9.33 G *(bf16)* | 11.81 ms (**1.005×**) · 8.84 G *(bf16)* |
| **8k** | 12.80 ms · 7.60 G | 10.12 / 10.65 ms | 12.75 ms (**0.996×**) · 10.13 G *(bf16)* | 12.77 ms (**0.998×**) · 9.85 G *(bf16)* | 13.30 ms (**1.039×**) · 8.86 G *(kv4)* |
| **12k** | 13.69 ms · 8.32 G | 11.08 / 11.55 ms | 13.71 ms (**1.001×**) · 10.85 G *(bf16)* | 13.71 ms (**1.001×**) · 9.96 G *(bf16)* | 14.23 ms (**1.039×**) · 8.84 G *(kv4)* |
| **16k** | 14.69 ms · 9.04 G | 12.04 / 12.48 ms | 14.65 ms (**0.997×**) · 11.62 G *(bf16)* | 15.09 ms (**1.027×**) · 9.85 G *(kv4)* | 15.07 ms (**1.026×**) · 8.90 G *(kv4)* |
| **20k** | 15.66 ms · 9.83 G | 13.00 / 13.45 ms | 15.65 ms (**0.999×**) · 11.94 G *(bf16)* | 16.02 ms (**1.023×**) · 9.92 G *(kv4)* | 15.98 ms (**1.020×**) · 8.98 G *(kv4)* |
| **24k** | 16.63 ms · 10.63 G | 13.96 / 14.48 ms | 16.57 ms (**0.997×**) · 11.92 G *(bf16)* | 16.99 ms (**1.021×**) · 9.93 G *(kv4)* | 16.86 ms (**1.014×**) · 8.94 G *(kv4)* |
| **28k** | 17.62 ms · 11.43 G | 14.90 / 15.39 ms | 17.94 ms (**1.018×**) · 11.34 G *(kv4)* | 17.93 ms (**1.017×**) · 9.93 G *(kv4)* | 17.74 ms (**1.007×**) · 8.95 G *(kv4)* |
| **32k** | 18.57 ms · 12.23 G | 15.86 / 16.36 ms | 18.88 ms (**1.017×**) · 11.76 G *(kv4)* | 18.86 ms (**1.016×**) · 9.94 G *(kv4)* | 18.59 ms (**1.001×**) · 8.97 G *(kv4)* |

혼합 길이 서빙 trace (`4k–32k`, `Suite D`):

| 예산 | OOM | 최대 Peak Alloc | 평균 전환 시간 | 요청 대비 전환 비중 | Alloc 드리프트 | 판정 |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **12 GiB** | 0 | 11.971 GiB | 149.7 ms | 2.69% | **0 B** | PASS |
| **10 GiB** | 0 | 9.941 GiB | 218.2 ms | 3.66% | **0 B** | PASS |
| **9 GiB** | 0 | 8.986 GiB | 276.8 ms | 4.51% | **0 B** | PASS |

### OOD 정확도 및 Decode-KL (Suites A1, A2, B, C)

![OOD 정확도 및 Decode-KL](docs/figs/20261201/ood_accuracy_kl.png)

`4k–32k` 통합 커버리지 패널티 점수 (OOM 문항은 `0`점 처리; `fixed8_fp16` 대비 짝지은 부트스트랩 95% CI):

| 구성 | Suite A1 OOD `gutenberg_mv8` (n=512) | Suite A2 `vt` f1 (n=512, 동일 계열) | Suite B OOD Decode-KL (n=256) | Suite B Top-1 일치율 | Suite C `repobench-p` (n=200) | Suite C `narrativeqa` (n=100) | Suite C `musique` (n=100) | Suite C `gsm8k` (n=100) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed8_fp16` *(기준)* | 81.74% | 64.83 | 0.0000 | 100.0% | 51.48 | 26.43 | 30.56 | 96.0 |
| `fixed8_kv4` | 81.45% (-0.29) | 66.15 (+1.32) | 0.0021 (0.05×) | 97.9% | 53.52 | 27.03 | 30.23 | 94.0 |
| **`unified_12g`** | **81.59%** (-0.15, PASS) | **65.29** (+0.46, PASS) | **0.0041** (0.11×, PASS) | **96.8%** | **53.14** | **26.83** | **30.06** | 93.0 |
| **`unified_10g`** | **81.59%** (-0.15, PASS) | **65.65** (+0.83, PASS) | **0.0049** (0.13×, PASS) | **96.6%** | **53.44** | **27.12** | 29.83 | 93.0 |
| **`unified_9g`** | **81.59%** (-0.15, PASS) | **66.29** (+1.46, PASS) | **0.0059** (0.15×, PASS) | **96.3%** | **53.32** | **27.06** | **29.83** | 93.0 |
| `layer_only_10g` | 81.30% (-0.44, PASS) | 64.94 (+0.11, PASS) | 0.0057 (0.15×, PASS) | 97.3% | 52.47 | 26.75 | 30.55 | 96.0 |
| `layer_only_9g` | 71.58% *(448/512, OOM)* | 56.81 *(448/512, OOM)* | 0.0090* (0.24×, FAIL) | 95.8% | 51.77 *(192/200)* | 10.12 *(44/100)* | 29.90 | 96.0 |
| `tau0_kv4` | 80.54% (-1.20, FAIL) | 63.74 (-1.09, FAIL) | 0.0382 (1.00×, FAIL) | 90.6% | 52.70 | 26.44 | 29.05 | 94.0 |
| `fixed4_kv4` | 70.21% (-11.52, FAIL) | 63.89 (-0.94, FAIL) | 0.0562 (1.47×, FAIL) | 88.9% | 53.38 | 26.75 | 30.58 | 91.0 |

---

## 디렉토리 구조

```text
adaptive_weight/
  bit_selector.py         # 4단계 bit·KV 형식 선택기 (결정 2, 6, 7–10)
  unified_arena.py        # 3구간 정적 VRAM arena (단편화 0, 결정 11)
  unified_runtime.py      # 요청 실행 조율 (8bit prefill 스트리밍 + 승격/강등 + 디코드)
  m1_hip_engine.py        # ROCm/HIP Graph 디코드 엔진 (융합 KV4 Flash-Decoding, Pass 1/2 MLP 보정)
  prefill_stream.py       # 호스트 RAM 사본 기반 층별 8bit prefill 스트리밍
  kv_packed.py            # 패킹 nuq4-o1p KV 캐시 및 예외값 분리
  nested_kernels.py       # 중첩 MatGPTQ HIP GEMV/역양자화 커널
  nested_linear.py        # 중첩 선형층 추상화
  cold_start.py           # 콜드 모델 및 호스트 사본 로더
  calibration/            # 오프라인 calibration 스크립트 (혼합 프롬프트 셋, 층별 decode KL, 묶음 보정)
  results/                # 소형 calibration JSON (calib_top.json, m1_rms_alpha.json)
bench/
  datasets/               # 누수 차단 4k–32k 데이터 빌더 및 verify_zero_leakage()
  run/                    # 벤치마크 러너 (bench_4k_32k.py, ceiling/longbench/short 평가)
docs/
  intent.md               # 아키텍처 및 벤치마크 설계 의도 문서 (결정 1–12)
  figs/20261201/          # 벤치마크 결과 그래프
dictionary.md             # 프로젝트 용어 사전
progress.md               # 실험 및 설계 진행 기록
```

---

## 재현 방법

ROCm PyTorch 환경(`gfx1201` / R9700 또는 호환 AMD GPU), `quantized/` 아래 `Qwen3-8B-MatGPTQ-843` 체크포인트, KV4 보정 파일(`adaptive_weight/results/kvq_calib_843_w8.pt`)이 필요합니다. 소형 `calibration` JSON(`adaptive_weight/results/calib_top.json`, `adaptive_weight/results/m1_rms_alpha.json`)은 저장소에 포함되어 있습니다.

```bash
# 1. 9 / 10 / 12 GiB 예산별 4k–32k allocator 결정 표 확인
python3 adaptive_weight/bit_selector.py unified-table

# 2. CPU preflight: 누수 차단 4k–32k 데이터셋 생성 및 verify_zero_leakage() 검증
python3 bench/run/bench_4k_32k.py preflight --out-dir adaptive_weight/results/bench_4k_32k_run

# 3. Suite D: 단일 GPU cold-start 속도·VRAM 그리드(4k–32k) + 혼합 길이 서빙 trace
HIP_VISIBLE_DEVICES=0 python3 bench/run/bench_4k_32k.py run-systems \
  --out-dir adaptive_weight/results/bench_4k_32k_run \
  --trace-requests 20

# 4. Suites A1/A2/B/C: OOD 및 동일 계열 정확도 + Gutenberg Decode-KL
HIP_VISIBLE_DEVICES=0 python3 bench/run/bench_4k_32k.py run-accuracy \
  --out-dir adaptive_weight/results/bench_4k_32k_run \
  --suites A1,A2,B,C

# 5. 짝지은 부트스트랩 비열등성 및 커버리지 패널티 요약 생성
python3 bench/run/bench_4k_32k.py summarize --out-dir adaptive_weight/results/bench_4k_32k_run
```

모듈별 상세 설명은 [`adaptive_weight/README.md`](adaptive_weight/README.md)와 [`docs/intent.md`](docs/intent.md)를 참고하세요.
