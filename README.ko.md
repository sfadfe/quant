# Adaptive-Weight

[English](README.md) | [한국어](README.ko.md)

제한된 단일 GPU VRAM 예산(`9 / 10 / 12 GiB`) 안에서 `4k–32k` 긴 컨텍스트를 **W4A16 속도, W8A16 정확도**로 서빙하는 시스템입니다.

고정 `W4A16`으로 내려 긴 컨텍스트 검색 정확도가 무너지거나, `W8A16`으로 돌려 `32k`에서 `15.5 GiB` OOM과 `1.3×–1.5×` 속도 저하를 겪는 대신, 중첩 MatGPTQ(`8 → 6 / 4` bit) 비트플레인, 8bit prefill 스트리밍, 예산 기반 `allocator`(KV 우선 4bit 압축 + 정적 arena 내 층별 MLP/Attention 강등), 그리고 단일 HIP Graph 안의 채널 선택적 4→8bit MLP 디코드 보정을 결합합니다.

측정 스택: **Qwen3-8B-MatGPTQ-843** (`36`층, $H=4096$, $I=12288$, $n_q=32$, $n_{kv}=8$, $d_h=128$, $V=151{,}936$, FP16 활성화), 단일 **AMD Radeon AI PRO R9700** (`gfx1201`, ROCm, cold start).

---

## 핵심 비교 (Idea)

| 지표 (`4k–32k`, Qwen3-8B) | **Adaptive-Weight (`9 / 10 / 12 GiB`)** | **W4A16 (`fixed4`)** | **W8A16 (`fixed8`)** |
| --- | --- | --- | --- |
| **Peak VRAM @ 4k → 32k** | **8.84 → 8.97 GiB** (`9G`) · **9.33 → 9.94 GiB** (`10G`) · **9.33 → 11.76 GiB** (`12G`) | 6.80 → 12.23 GiB *(fp16 KV)* | 10.08 → 15.50 GiB *(9–12G OOM)* |
| **디코드 속도 @ 4k** | **84.7–84.8 tok/s** (`11.80–11.81 ms/tok`, **W8 대비 1.46×**) | 85.1 tok/s (`11.75 ms/tok`) | 58.1 tok/s (`17.22 ms/tok`) |
| **디코드 속도 @ 32k** | **53.0–53.8 tok/s** (`18.59–18.88 ms/tok`, **W8 대비 1.27×–1.29×**) | 53.9 tok/s (`18.57 ms/tok`) | 41.7 tok/s (`24.00 ms/tok`) |
| **OOD `gutenberg_mv8` 통합 (n=512)** | **81.59%** (`W8 대비 -0.15 pp`, PASS) | 70.36% *(fp16)* / 70.21% *(kv4)* | 81.74% *(기준)* |
| **OOD `gutenberg_mv8` @ 32k** | **75.39%** (`W8 대비 -1.17 pp`) | 42.38% *(fp16)* / 43.55% *(kv4)* | 76.56% *(기준)* |
| **OOD Decode-KL (Gutenberg, n=256)** | **0.0041–0.0059 nats** (Top-1 **96.3%–96.8%**) | 0.0552 / 0.0562 nats (88.9%) | 0.0000 nats (100.0%) |
| **OOM / Alloc 드리프트 (`9–12 GiB`)** | **OOM 0건 / 드리프트 0 B** | `9G` 16k+, `10G` 24k+, `12G` 32k OOM | `9G`/`10G` 4k+, `12G` 16k+ OOM |

---

## 매커니즘 (Mechanism)

### 1. 중첩 비트플레인 가중치 (`8 → 6 / 4` bit)와 Zero-Point 소거 보정

양자화 코드 $q_8 \in \{0,\dots,255\}$ (그룹 크기 $G=128$, 스케일 $s$, 영점 $z$)를 GPU 상주 상위 4bit $q_4 = \lfloor q_8 / 16 \rfloor$와 고정 호스트 RAM 사본(`3.234 GiB`)의 하위 4bit $r_4 = q_8 \bmod 16$로 분리해 저장합니다. 8bit, 6bit(Attention `Q/O` 상위 2bit $r_{2,\mathrm{hi}} = \lfloor r_4 / 4 \rfloor$), 4bit 역양자화는 다음과 같습니다.

```math
W_8 = s\,(16 q_4 + r_4 - z), \qquad
W_6 = s\,(16 q_4 + 4 r_{2,\mathrm{hi}} + 1.5 - z), \qquad
W_4 = s\,(16 q_4 + 7.5 - z)
```

$W_8$에서 $W_4$를 빼면 영점 $z$가 정확히 소거되므로, 4→8bit 보정은 하위 4bit $r_4$와 스케일 $s$만 읽으면 됩니다.

```math
\Delta W_{4\to 8} = W_8 - W_4 = s\,(r_4 - 7.5)
```

디코드 VRAM에서는 `q_proj`·`o_proj`의 최하위 2bit 평면을 상시 제외(`-0.281 GiB`)하고, FP16 `lm_head`(`1.159 GiB`)를 중첩 RTN 8bit 2단계 `lm_head`(`0.598 GiB`, `-0.562 GiB`)로 대체합니다. 1단계에서 전 어휘 $V = 151{,}936$을 4bit로 계산하며 블록별 상위 4개(`512` 후보)만 추린 뒤, 2단계에서 `512` 후보에만 4→8bit 보정을 더해 argmax를 구합니다.

### 2. 예산 기반 `allocator` (8bit Prefill 스트리밍 + 4단계 bit 선택)

모든 요청의 prefill은 전 $N = 36$층을 8bit로 실행합니다. GPU에 상주하지 않은 층은 실행 직전 호스트 RAM에서 하위 4bit 구간($S_{\mathrm{seg}} = 92\text{ MiB}$)을 스트리밍하고 직후 해제합니다. VRAM 예산 $B$, 프롬프트 길이 $L$, 생성 길이 $M$ ($T = L + M + 8$)에 대한 prefill·decode 피크 메모리는 다음과 같습니다.

```math
V_{\mathrm{pre}}(L, M, \mathrm{kv}, m_A^{\mathrm{pre}}, m_M^{\mathrm{pre}}) =
V_{\mathrm{base}} + V_{\mathrm{kv}}(L, M, \mathrm{kv}) + V_{\mathrm{act}}(L) + V_{\mathrm{tmp}}(\mathrm{kv}) + m_A^{\mathrm{pre}} S_A + m_M^{\mathrm{pre}} S_M
```

```math
V_{\mathrm{dec}}(L, M, \mathrm{kv}, m_A, m_M) =
V_{\mathrm{base}} + V_{\mathrm{kv}}(L, M, \mathrm{kv}) + m_A S_A + m_M S_M
```

여기서 $V_{\mathrm{base}} = 5.30\text{ GiB}$(4bit 가중치 + 중첩 W8 `lm_head` + 디코드 스크래치/메타데이터), $S_A = 12\text{ MiB/층}$(Attention `Q/O` 6bit + `K/V` 8bit), $S_M = 72\text{ MiB/층}$(MLP 하위 4bit)이며, $V_{\mathrm{kv}}$는 FP16 KV일 때 `147,456 B/tok`, 패킹된 `nuq4-o1p`(KVQuant 방식 4bit + 상위 1% FP16 예외값)일 때 `41,164 B/tok`입니다.

요청 시작 시 bit 선택기(`adaptive_weight/bit_selector.py`)는 $(\mathrm{kv}, m_A, m_M)$을 4단계로 결정합니다.

1. **Tier 1 (KV 우선 압축)**: $V_{\mathrm{pre}}(L,M,\mathrm{fp16},0,0) \le B$와 $V_{\mathrm{dec}}(L,M,\mathrm{fp16},36,36) \le B$를 모두 만족할 때만 $\mathrm{kv} = \mathrm{fp16}$을 유지하고, 아니면 가중치 층을 내리기 전에 KV를 먼저 `nuq4-o1p`로 전환합니다.
2. **Tier 2a (MLP 우선 강등)**: 36층 전체 Attention($m_A = 36$, 6/8bit)을 유지한 채 예산에 들어가는 최대 MLP 보정 층 수를 고릅니다.
   ```math
   m_M = \mathrm{clamp}\!\left(\left\lfloor \frac{B - V_{\mathrm{dec}}(L, M, \mathrm{kv}, 36, 0)}{S_M} \right\rfloor,\; 0,\; 36\right)
   ```
3. **Tier 2b (Attention 강등)**: $m_M = 0$으로도 $B$를 넘을 때만 Attention 하위 비트를 강등합니다.
   ```math
   m_A = \mathrm{clamp}\!\left(\left\lfloor \frac{B - V_{\mathrm{dec}}(L, M, \mathrm{kv}, 0, 0)}{S_A} \right\rfloor,\; 0,\; 36\right)
   ```
4. **Prefill 상주 유지**: prefill 피크 예산 안에서 유지 가능한 $(m_A^{\mathrm{pre}}, m_M^{\mathrm{pre}})$개 층은 호스트 재전송 없이 상주시키며, 유지 순서는 오프라인 `calibration` decode-KL 민감도(`adaptive_weight/results/calib_top.json`)를 따릅니다.

모든 텐서는 3구간 정적 `UnifiedArena`(`unified_arena.py`: Fixed Base, Decode Scratch, 아래에서 위로 자라는 KV·임시 구간과 위에서 아래로 고정 배치되는 Attention/MLP 슬롯의 공유 동적 풀)에 배치되어 단편화와 드리프트(`0 B`)를 없앱니다.

### 3. 채널 선택적 4→8bit MLP 디코드 (SwiGLU Jacobian 게이트)

디코드에서 8bit MLP 가중치를 전부 읽으면 `W8A16` 대역폭 병목(`~17–24 ms/tok`)이 그대로 발생합니다. 대신 활성 MLP 층(`d_layer_mode[l] == 2`)은 4bit Pass 1로 $(g_4, u_4) \in \mathbb{R}^I$를 먼저 구한 뒤, `down_proj` 열 노름 $c_j = \|W_{\mathrm{down}, :, j}\|_2$와 층별 `calibration` 문턱값 $(\alpha_g, \alpha_u, \alpha_d)$(`adaptive_weight/results/m1_rms_alpha.json`)을 넘는 상위 약 16% 민감 채널만 Pass 2에서 4→8bit 보정합니다.

```math
s_j^{(g)} = \left|\mathrm{SiLU}'(g_{4,j})\right| \cdot |u_{4,j}| \cdot c_j \;\ge\; \frac{\alpha_g}{I}\sum_{i=1}^{I} s_i^{(g)}, \qquad
s_j^{(u)} = \left|\mathrm{SiLU}(g_{4,j})\right| \cdot c_j \;\ge\; \frac{\alpha_u}{I}\sum_{i=1}^{I} s_i^{(u)}
```

```math
h_j = \mathrm{SiLU}(g_j)\,u_j, \qquad
s_j^{(d)} = |h_j| \cdot c_j \;\ge\; \frac{\alpha_d}{I}\sum_{i=1}^{I} s_i^{(d)}
```

선택된 `gate`/`up` 행과 `down` 열만 융합 HIP 커널에서 $\Delta W_{4\to 8} x = s\,(r_4 - 7.5)\,x$를 더합니다. 전 36층 디코드(융합 `nuq4-o1p` Flash-Decoding 및 2단계 `lm_head` 포함)는 36바이트 장치 모드 표 `d_layer_mode[36]`(`0`: 전 4bit, `1`: Attn 6/8bit + MLP 4bit, `2`: 전체 3축 보정)으로 제어되는 단일 HIP Graph 안에서 실행됩니다.

---

## Calibration 및 주요 파라미터

모델마다 1회 생성하는 `calibration` 입력을 `allocator`와 디코드 엔진이 사용합니다.

| 입력 / 노브 | 역할 | 출처 / 기본값 (`Qwen3-8B`) |
| --- | --- | --- |
| `calib_top.json` | 층 유지/강등 순서 (`decode_layer_kl`) | `adaptive_weight/results/calib_top.json` (저장소 포함) |
| `m1_rms_alpha.json` | 층별 SwiGLU Jacobian 문턱값 $(\alpha_g, \alpha_u, \alpha_d)$ | `adaptive_weight/results/m1_rms_alpha.json` (평균 `1.91 / 1.37 / 1.70`, 약 16% 채널) |
| `kvq_calib_843_w8.pt` | `nuq4-o1p` 비균일 4bit KV 중심값 및 예외값 문턱 | `adaptive_weight/results/kvq_calib_843_w8.pt` |
| 메모리 trace (`V_act`, `V_base`) | 길이별 prefill 활성화·기본 상주량 구간 선형 모델 | `bit_selector.py` (`LoadUnifiedCalib`) |
| `budget_gib` ($B$) | live allocated VRAM 상한 (`9 / 10 / 12 GiB`) | CLI `--budgets` / `bit_selector.py unified-pick` |

---

## 벤치마크 결과: Adaptive-Weight vs W4A16 vs W8A16

모든 평가는 `verify_zero_leakage()`(`bench/datasets/bench_4k_32k_data.py`) 코드 검사로 `calibration`·개발 데이터를 차단한 뒤 $L \in \{4\text{k}, 8\text{k}, 12\text{k}, 16\text{k}, 20\text{k}, 24\text{k}, 28\text{k}, 32\text{k}\}$ 8개 길이에서 측정했습니다.

### 속도 및 Peak VRAM (`4k–32k`, Suite D)

![Adaptive-Weight 대 W4A16·W8A16 디코드 처리량과 Peak VRAM](docs/figs/20261201/suite_d_speed_vram.png)

단일 GPU(`cuda:0`, AMD R9700) cold-start 디코드 처리량(`tok/s` · `ms/tok`)과 live peak allocated VRAM(`GiB`, $\max(\text{prefill}, \text{decode})$):

| L | **W8A16** (`fixed8_fp16`) | **W4A16** (`fixed4_fp16`) | **Adaptive `12 GiB`** | **Adaptive `10 GiB`** | **Adaptive `9 GiB`** |
| ---: | :---: | :---: | :---: | :---: | :---: |
| **4k** | 58.1 tok/s (`17.22 ms`) · 10.08 G | 85.1 tok/s (`11.75 ms`) · 6.80 G | **84.8 tok/s** (`11.80 ms`) · 9.33 G *(fp16)* | **84.8 tok/s** (`11.80 ms`) · 9.33 G *(fp16)* | **84.7 tok/s** (`11.81 ms`) · 8.84 G *(fp16)* |
| **8k** | 54.9 tok/s (`18.22 ms`) · 10.87 G | 78.1 tok/s (`12.80 ms`) · 7.60 G | **78.4 tok/s** (`12.75 ms`) · 10.13 G *(fp16)* | **78.3 tok/s** (`12.77 ms`) · 9.85 G *(fp16)* | **75.2 tok/s** (`13.30 ms`) · 8.86 G *(kv4)* |
| **12k** | 52.1 tok/s (`19.19 ms`) · 11.59 G | 73.0 tok/s (`13.69 ms`) · 8.32 G | **72.9 tok/s** (`13.71 ms`) · 10.85 G *(fp16)* | **73.0 tok/s** (`13.71 ms`) · 9.96 G *(fp16)* | **70.3 tok/s** (`14.23 ms`) · 8.84 G *(kv4)* |
| **16k** | 49.6 tok/s (`20.16 ms`) · 12.32 G | 68.1 tok/s (`14.69 ms`) · 9.04 G | **68.3 tok/s** (`14.65 ms`) · 11.62 G *(fp16)* | **66.3 tok/s** (`15.09 ms`) · 9.85 G *(kv4)* | **66.4 tok/s** (`15.07 ms`) · 8.90 G *(kv4)* |
| **20k** | 47.4 tok/s (`21.11 ms`) · 13.10 G | 63.9 tok/s (`15.66 ms`) · 9.83 G | **63.9 tok/s** (`15.65 ms`) · 11.94 G *(fp16)* | **62.4 tok/s** (`16.02 ms`) · 9.92 G *(kv4)* | **62.6 tok/s** (`15.98 ms`) · 8.98 G *(kv4)* |
| **24k** | 45.3 tok/s (`22.06 ms`) · 13.90 G | 60.1 tok/s (`16.63 ms`) · 10.63 G | **60.3 tok/s** (`16.57 ms`) · 11.92 G *(fp16)* | **58.9 tok/s** (`16.99 ms`) · 9.93 G *(kv4)* | **59.3 tok/s** (`16.86 ms`) · 8.94 G *(kv4)* |
| **28k** | 43.4 tok/s (`23.05 ms`) · 14.70 G | 56.8 tok/s (`17.62 ms`) · 11.43 G | **55.7 tok/s** (`17.94 ms`) · 11.34 G *(kv4)* | **55.8 tok/s** (`17.93 ms`) · 9.93 G *(kv4)* | **56.4 tok/s** (`17.74 ms`) · 8.95 G *(kv4)* |
| **32k** | 41.7 tok/s (`24.00 ms`) · 15.50 G | 53.9 tok/s (`18.57 ms`) · 12.23 G | **53.0 tok/s** (`18.88 ms`) · 11.76 G *(kv4)* | **53.0 tok/s** (`18.86 ms`) · 9.94 G *(kv4)* | **53.8 tok/s** (`18.59 ms`) · 8.97 G *(kv4)* |

- 24개 `(L, B)` 전 지점에서 Adaptive-Weight는 스톡 `W4A16` 대비 **0.996×–1.039×** 지연(`24/24 PASS <= 1.05×` 게이트)이며 **`W8A16` 대비 1.27×–1.46× 빠릅니다**. (동일 HIP Graph 엔진 위 `hipgraph_fixed4`는 fp16 KV `9.17–15.86 ms/tok`, KV4 `9.56–16.36 ms/tok`입니다.)
- 혼합 길이 서빙 trace (`4k–32k`, `n=20`): **OOM 0건**, 최대 피크 **`11.971 / 9.941 / 8.986 GiB`**, 평균 층 전환 시간 **`149.7 / 218.2 / 276.8 ms`**(요청 대비 `2.69%–4.51%`), **`alloc_drift_bytes = 0 B`** (`3/3 PASS`).

### 정확도 및 OOD Decode-KL (Suites A1, A2, B, C)

![Adaptive-Weight 대 W4A16·W8A16 OOD 정확도와 Decode-KL](docs/figs/20261201/ood_accuracy_kl.png)

`4k–32k` 통합 커버리지 패널티 점수 (OOM 문항은 `0`점 처리; `W8A16` 대비 짝지은 부트스트랩 95% CI):

| 구성 | OOD `gutenberg_mv8` 통합 (n=512) | OOD `gutenberg_mv8` @ 32k | `vt` f1 (n=512, 동일 계열) | OOD Decode-KL (n=256) | Top-1 일치율 | `repobench-p` (n=200) | `narrativeqa` (n=100) | `musique` (n=100) | `gsm8k` (n=100) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **W8A16** (`fixed8_fp16`, *기준*) | 81.74% | 76.56% | 64.83 | 0.0000 | 100.0% | 51.48 | 26.43 | 30.56 | 96.0 |
| **W8A16 + KV4** (`fixed8_kv4`) | 81.45% (-0.29) | 76.56% | 66.15 | 0.0021 | 97.9% | 53.52 | 27.03 | 30.23 | 94.0 |
| **Adaptive `12 GiB`** | **81.59%** (-0.15, PASS) | **75.39%** | **65.29** (PASS) | **0.0041** (PASS) | **96.8%** | **53.14** | **26.83** | **30.06** | 93.0 |
| **Adaptive `10 GiB`** | **81.59%** (-0.15, PASS) | **75.39%** | **65.65** (PASS) | **0.0049** (PASS) | **96.6%** | **53.44** | **27.12** | **29.83** | 93.0 |
| **Adaptive `9 GiB`** | **81.59%** (-0.15, PASS) | **75.39%** | **66.29** (PASS) | **0.0059** (PASS) | **96.3%** | **53.32** | **27.06** | **29.83** | 93.0 |
| `layer_only_9g` *(ablation)* | 71.58% *(32k OOM)* | 0.00% *(OOM)* | 56.81 *(OOM)* | 0.0090* (FAIL) | 95.8% | 51.77 *(192/200)* | 10.12 *(44/100)* | 29.90 | 96.0 |
| `tau0_kv4` *(8b pre, 4b dec)* | 80.54% (-1.20, FAIL) | 73.05% | 63.74 (FAIL) | 0.0382 (FAIL) | 90.6% | 52.70 | 26.44 | 29.05 | 94.0 |
| **W4A16** (`fixed4_fp16`) | 70.36% (-11.38, FAIL) | **42.38%** | 63.76 (FAIL) | 0.0552 (FAIL) | 88.9% | 52.16 | 26.37 | 31.73 | 92.0 |
| **W4A16 + KV4** (`fixed4_kv4`) | 70.21% (-11.52, FAIL) | **43.55%** | 63.89 (FAIL) | 0.0562 (FAIL) | 88.9% | 53.38 | 26.75 | 30.58 | 91.0 |

---

## 재현 방법

ROCm PyTorch 환경(`gfx1201` / R9700 또는 호환 AMD GPU), `quantized/` 아래 `Qwen3-8B-MatGPTQ-843` 체크포인트, `adaptive_weight/results/kvq_calib_843_w8.pt`가 필요합니다. 소형 `calibration` 파일(`calib_top.json`, `m1_rms_alpha.json`)은 저장소에 포함되어 있습니다.

```bash
# 1. 9 / 10 / 12 GiB 예산별 4k–32k allocator 결정 표 확인
python3 adaptive_weight/bit_selector.py unified-table --phase 2 --max-new 128

# 2. CPU preflight: 누수 차단 4k–32k 데이터셋 생성 및 verify_zero_leakage() 검증
python3 bench/run/bench_4k_32k.py preflight --out-dir adaptive_weight/results/bench_4k_32k_run

# 3. Suite D: 단일 GPU cold-start 속도·VRAM 그리드(4k–32k) + 혼합 길이 서빙 trace
HIP_VISIBLE_DEVICES=0 python3 bench/run/bench_4k_32k.py run-systems \
  --out-dir adaptive_weight/results/bench_4k_32k_run --trace-requests 20

# 4. Suites A1/A2/B/C: OOD 및 동일 계열 정확도 + Gutenberg Decode-KL
HIP_VISIBLE_DEVICES=0 python3 bench/run/bench_4k_32k.py run-accuracy \
  --out-dir adaptive_weight/results/bench_4k_32k_run --suites A1,A2,B,C

# 5. 짝지은 부트스트랩 비열등성 및 커버리지 패널티 요약 생성
python3 bench/run/bench_4k_32k.py summarize --out-dir adaptive_weight/results/bench_4k_32k_run
```

## 디렉토리 구조

- `adaptive_weight/`: `bit_selector.py`(4단계 bit 선택기), `unified_arena.py`(3구간 정적 arena), `unified_runtime.py`(요청 실행 조율), `m1_hip_engine.py`(HIP Graph 디코드 + 융합 KV4 Flash-Decoding + Pass 1/2 MLP 보정), `prefill_stream.py`(8bit prefill 스트리밍), `kv_packed.py`(`nuq4-o1p`), `calibration/`, `results/`.
- `bench/`: 누수 차단 `4k–32k` 데이터 빌더(`bench/datasets/`) 및 벤치마크 러너(`bench/run/bench_4k_32k.py`).
- 문서: [`adaptive_weight/README.md`](adaptive_weight/README.md) · [`docs/intent.md`](docs/intent.md) · [`dictionary.md`](dictionary.md) · [`progress.md`](progress.md).
