#!/usr/bin/env python3
"""Data builders, zero-leakage guard, official scorers, and paired non-inferiority stats
for the leak-free 4k-32k benchmark suite (Decision 12 / B1-B6).

Pure-CPU module (never touches GPUs): can be preflight-verified before committing GPU hours.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import re
import string
import sys
import zipfile
from argparse import Namespace
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "adaptive_weight"
for _d in (ROOT, ROOT / "calibration", REPO / "bench" / "datasets", REPO / "bench" / "run"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import bench_short_eval as bse  # noqa: E402
import longbench_eval as lbe  # noqa: E402
from lb6_closed_eval import EVAL_FIRST_LINE, OFFICIAL, PRED_NO_CHAT, CodeSimScore, Selection as Lb6Selection  # noqa: E402
from nested_longctx_eval import StripThink  # noqa: E402

# Constants & grid (Decision B1) // 상수 및 그리드 (결정 B1)

LENGTH_GRID = (4096, 8192, 12288, 16384, 20480, 24576, 28672, 32768)
FAST_LENGTH_GRID = (4096, 12288, 20480, 32768)
PILOT_LENGTH_GRID = (4096, 32768)
LENGTH_TOL = 64  # Prompt tokens must lie in [L - 64, L] // 프롬프트 토큰은 [L - 64, L] 범위에 있어야 함

GUTENBERG_DIR = Path("/home/r97002way/llm-data/raw/gutenberg/data")
CALIB_MIX_DIR = ROOT / "results" / "calib_mix_v1"
BENCH_SHORT_ITEMS = REPO / "results" / "20261129T181941Z_bench_short" / "items.json"
LONGBENCH_ZIP_ROOT = Path("/home/r97002way/.cache/huggingface/hub/datasets--zai-org--LongBench/snapshots")
MAX_LONGBENCH_PROMPT = 31500  # Official head+tail truncation limit matching lb6/hotpot300 // lb6/hotpot300과 일치하는 공식 head+tail 절단 한계

# Forbidden datasets/corpora (Decision B2: FineWeb-Edu + DCLM + calib/tau-tuned sets) // 금지된 데이터셋/코퍼스 (결정 B2: FineWeb-Edu + DCLM + calibration/tau 튜닝 셋)
FORBIDDEN_SOURCES = frozenset({
    "fineweb_edu",
    "fineweb",
    "dclm",
    "lcc",
    "lcc_e",
    "niah_mk",
    "wikitext2",
    "wikitext",
    "hotpotqa_e",
    "2wikimqa_e",
    "gov_report_e",
    "gov_report",
    "qmsum",
    "multi_news",
})

# Forbidden VT ID ranges (calib_group_probe 0..399, ceiling 400..799, warm 1000..1009, calib_mix 20000..20063) // 금지된 VT ID 범위 (calib_group_probe 0..399, ceiling 400..799, warm 1000..1009, calib_mix 20000..20063)
VT_FORBIDDEN_IDS = frozenset(list(range(0, 800)) + list(range(1000, 1010)) + list(range(20000, 20064)))
VT_BENCH_START_ID = 50000
MV8_BENCH_START_ID = 60000
MV8_PILOT_START_ID = 90000


def Sha1Text(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def LengthBucket(n_tok: int) -> str:
    for l in LENGTH_GRID:
        if n_tok <= l:
            lo = l - 4096
            return f"<=4k" if l == 4096 else f"{lo // 1024}-{l // 1024}k"
    return ">32k"


def CodeSimBackendInfo() -> dict[str, Any]:
    """Pin and log exact fuzzywuzzy / SequenceMatcher backend (Opus 5.5 finding #5)."""
    import fuzzywuzzy
    has_lev = importlib.util.find_spec("Levenshtein") is not None
    return {
        "fuzzywuzzy_version": getattr(fuzzywuzzy, "__version__", "unknown"),
        "python_Levenshtein_installed": has_lev,
        "matcher": "python-Levenshtein" if has_lev else "difflib.SequenceMatcher",
    }


def FindLongbenchZip() -> Path:
    zips = sorted(LONGBENCH_ZIP_ROOT.glob("*/data.zip"))
    if not zips:
        raise FileNotFoundError(f"LongBench data.zip not found under {LONGBENCH_ZIP_ROOT}")
    return zips[-1]


# Decision B2: Zero-Leakage Guard // 결정 B2: 누수 방지 가드


class LeakageGuard:
    """Machine-checked exclusion table across all prior calibration, heldout, and threshold-tuning sets."""

    def __init__(self) -> None:
        self.blocked_ids: set[str] = set()
        self.blocked_context_sha1: set[str] = set()
        self.blocked_prompt_sha1: set[str] = set()
        self.blocked_gsm8k_indices: set[int] = set()
        self.blocked_lb6_repobench_e_ids: set[str] = set()
        self.stats: dict[str, int] = {}
        self.LoadExclusions()

    def LoadExclusions(self) -> None:
        n_cm = 0
        if CALIB_MIX_DIR.exists():
            for p in sorted(CALIB_MIX_DIR.rglob("*.jsonl")):
                for line in p.read_text(encoding="utf-8").split("\n"):
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    n_cm += 1
                    for k in ("item_id", "_id"):
                        if r.get(k):
                            self.blocked_ids.add(str(r[k]))
                    if r.get("prompt"):
                        self.blocked_prompt_sha1.add(Sha1Text(r["prompt"]))
                    meta = r.get("meta") or {}
                    if meta.get("context_sha1"):
                        self.blocked_context_sha1.add(str(meta["context_sha1"]))
        self.stats["calib_mix_rows"] = n_cm

        if BENCH_SHORT_ITEMS.exists():
            d = json.loads(BENCH_SHORT_ITEMS.read_text(encoding="utf-8"))
            self.blocked_gsm8k_indices = {int(x) for x in d.get("gsm8k", [])}
        self.stats["blocked_gsm8k_indices"] = len(self.blocked_gsm8k_indices)

        # Exclude lb6_closed_eval seed-0 200 items from repobench-p_e // repobench-p_e에서 lb6_closed_eval 시드 0의 200개 항목 제외
        rp_e_path = lbe.DATA_DIR / "data" / "repobench-p_e.jsonl"
        if rp_e_path.exists():
            rows = [json.loads(ln) for ln in rp_e_path.read_text(encoding="utf-8").split("\n") if ln.strip()]
            for idx in Lb6Selection(len(rows)):
                self.blocked_lb6_repobench_e_ids.add(str(rows[idx]["_id"]))
        self.stats["blocked_lb6_repobench_e"] = len(self.blocked_lb6_repobench_e_ids)
        self.stats["blocked_ids"] = len(self.blocked_ids)
        self.stats["blocked_context_sha1"] = len(self.blocked_context_sha1)
        self.stats["blocked_prompt_sha1"] = len(self.blocked_prompt_sha1)

    def VerifyZeroLeakage(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        """Raise RuntimeError immediately if ANY item overlaps forbidden sources, IDs, hashes, or reuses books."""
        seen_books: dict[str, tuple[str, int]] = {}
        seen_prompts: dict[str, tuple[str, str | None]] = {}
        multi_ref_same_prompt = 0
        for it in items:
            src = str(it.get("source", "")).lower()
            task = str(it.get("task", "")).lower()
            if src in FORBIDDEN_SOURCES or task in FORBIDDEN_SOURCES:
                raise RuntimeError(f"LEAKAGE BLOCKED: forbidden source/task ({src!r}, {task!r})")

            raw_id = it.get("_id")
            if raw_id is not None and str(raw_id) in self.blocked_ids:
                raise RuntimeError(f"LEAKAGE BLOCKED: item _id {raw_id!r} in calib_mix_v1 ({task})")

            if task == "vt":
                iid = int(it["item"])
                if iid in VT_FORBIDDEN_IDS:
                    raise RuntimeError(f"LEAKAGE BLOCKED: vt item {iid} in forbidden calib/eval range")
                if it.get("ood_claim", False):
                    raise RuntimeError("POLICY VIOLATION: vt must be marked ood_claim=False (in-family regression)")

            if task == "gsm8k_clean":
                gidx = int(it["hf_idx"])
                if gidx in self.blocked_gsm8k_indices:
                    raise RuntimeError(f"LEAKAGE BLOCKED: gsm8k test idx {gidx} used in bench_short_eval")

            if task == "repobench-p_clean" and it.get("split") == "repobench-p_e":
                if str(raw_id) in self.blocked_lb6_repobench_e_ids:
                    raise RuntimeError(f"LEAKAGE BLOCKED: repobench-p_e _id {raw_id} used in lb6_closed_eval")

            psha = it.get("prompt_sha1") or Sha1Text(it["prompt"])
            if psha in self.blocked_prompt_sha1:
                raise RuntimeError(f"LEAKAGE BLOCKED: prompt_sha1 {psha[:16]} matches calib_mix_v1 ({task})")
            if psha in seen_prompts:
                prev_task, prev_id = seen_prompts[psha]
                # Official LongBench narrativeqa contains 18 multi-annotator rows with distinct _id sharing (context, question) // 공식 LongBench narrativeqa에는 (context, question)을 공유하고 _id가 다른 18개의 다중 주석자 행이 포함됨
                if prev_task == task and task in ("narrativeqa", "musique") and raw_id is not None and str(raw_id) != prev_id:
                    multi_ref_same_prompt += 1
                else:
                    raise RuntimeError(f"DUPLICATE PROMPT detected within benchmark ({task}, item={it.get('item')})")
            else:
                seen_prompts[psha] = (task, str(raw_id) if raw_id is not None else None)

            csha = it.get("context_sha1")
            if csha and csha in self.blocked_context_sha1:
                raise RuntimeError(f"LEAKAGE BLOCKED: context_sha1 {csha[:16]} matches calib_mix_v1 ({task})")

            bid = it.get("book_id")
            if bid is not None:
                bkey = str(bid)
                if bkey in seen_books:
                    prev_t, prev_l = seen_books[bkey]
                    raise RuntimeError(
                        f"BOOK REUSE BLOCKED: Gutenberg book {bkey} reused across ({prev_t}, L={prev_l}) and ({task}, L={it.get('ctx')})"
                    )
                seen_books[bkey] = (task, int(it.get("ctx", 0)))

        return {
            "passed": True,
            "n_items_checked": len(items),
            "unique_gutenberg_books": len(seen_books),
            "official_multi_ref_same_prompt": multi_ref_same_prompt,
            "guard_exclusions": dict(self.stats),
        }


# Gutenberg Streamer (Zero Overlap) // Gutenberg 스트리머 (중복 없음)


class GutenbergBookPool:
    """Deterministic, zero-reuse book pool backed by local Project Gutenberg parquets (61,340 books)."""

    def __init__(self, parquet_dir: Path = GUTENBERG_DIR, *, seed: int = 20261201, min_chars: int = 165_000) -> None:
        self.parquet_dir = parquet_dir
        self.files = sorted(parquet_dir.glob("*.parquet"))
        if not self.files:
            raise FileNotFoundError(f"No Gutenberg parquet files in {parquet_dir}")
        self.rng = random.Random(seed)
        self.file_order = list(self.files)
        self.rng.shuffle(self.file_order)
        self.min_chars = min_chars
        self.used_ids: set[str] = set()
        self._file_idx = 0
        self._buf: list[tuple[str, str]] = []

    def Refill(self) -> None:
        import pyarrow.parquet as pq

        while not self._buf and self._file_idx < len(self.file_order):
            pf = self.file_order[self._file_idx]
            self._file_idx += 1
            tbl = pq.read_table(pf, columns=["id", "text"])
            ids = tbl.column("id").to_pylist()
            texts = tbl.column("text").to_pylist()
            rows = []
            for bid, txt in zip(ids, texts):
                if txt and len(txt) >= self.min_chars and str(bid) not in self.used_ids:
                    rows.append((str(bid), txt))
            self.rng.shuffle(rows)
            self._buf.extend(rows)

    def TakeBook(self, tok, min_tokens: int) -> tuple[str, list[int]]:
        """Return one unique (book_id, token_ids) with len(token_ids) >= min_tokens."""
        while True:
            if not self._buf:
                self.Refill()
                if not self._buf:
                    raise RuntimeError(f"Exhausted Gutenberg pool before finding book with >= {min_tokens} tokens")
            bid, txt = self._buf.pop()
            if bid in self.used_ids:
                continue
            # Skip Project Gutenberg header boilerplate (~first 1500 chars) if book is long enough // 책이 충분히 길면 Project Gutenberg 헤더 상용구(처음 약 1500자) 건너뜀
            body = txt[1500:] if len(txt) > 20000 else txt
            # Encode only enough characters to comfortably exceed min_tokens (fast!) // min_tokens를 여유 있게 넘을 만큼의 문자만 인코딩 (빠른 처리)
            max_chars = max(len(body), 0) if len(body) < min_tokens * 6 else min_tokens * 6
            tids = tok.encode(body[:max_chars], add_special_tokens=False)
            if len(tids) < min_tokens and max_chars < len(body):
                tids = tok.encode(body, add_special_tokens=False)
            if len(tids) >= min_tokens:
                self.used_ids.add(bid)
                return bid, tids


# Suite A1: gutenberg_mv8 (Primary OOD Grid) // 스위트 A1: gutenberg_mv8 (기본 OOD 그리드)

MV8_DEPTHS = (0.05, 0.17, 0.30, 0.43, 0.56, 0.69, 0.82, 0.94)
MV8_ALPHABET = string.ascii_uppercase + string.digits


def MakeMv8Pairs(item_id: int, n_keys: int = 8, val_len: int = 6) -> list[tuple[str, str]]:
    rng = random.Random(item_id * 1009 + 77)
    # Use neutral synthetic key codes (no overlap with vt variable names) // 중립적인 합성 키 코드 사용 (vt 변수명과 겹치지 않음)
    words = ["ALPHA", "BRAVO", "CEDAR", "DELTA", "EMBER", "FROST", "GROVE", "HAVEN",
             "IVORY", "JADE", "KESTREL", "LOTUS", "MAPLE", "NOVA", "ONYX", "PRISM"]
    chosen = rng.sample(words, n_keys)
    pairs = []
    for i, w in enumerate(chosen):
        key = f"TAG_{w}_{10 + i}"
        val = "".join(rng.choice(MV8_ALPHABET) for _ in range(val_len))
        pairs.append((key, val))
    return pairs


def BuildGutenbergMv8(
    tok,
    lengths: tuple[int, ...],
    n_per_len: int,
    pool: GutenbergBookPool,
    *,
    start_id: int = MV8_BENCH_START_ID,
    n_keys: int = 8,
    val_len: int = 6,
    max_new: int = 96,
) -> list[dict[str, Any]]:
    """Suite A1 (Primary OOD): 8 key-value bindings at stratified depths inside 1 untouched Gutenberg book."""
    items: list[dict[str, Any]] = []
    for li, l in enumerate(lengths):
        for j in range(n_per_len):
            item_id = start_id + li * 1000 + j
            pairs = MakeMv8Pairs(item_id, n_keys=n_keys, val_len=val_len)
            key_list = ", ".join(k for k, _ in pairs)
            header = (
                "Read the following document carefully. Embedded inside the text are 8 reference records "
                "of the form `[RECORD KEY = VALUE]`.\n\n"
            )
            footer = (
                f"\n\nList the exact VALUE for each of these 8 keys in order: {key_list}.\n"
                "Format each on its own line as `KEY: VALUE` with no extra commentary."
            )
            # Measure exact wrapper + record tokens using Qwen3 chat template // Qwen3 채팅 템플릿으로 정확한 래퍼 및 레코드 토큰 수 측정
            recs = [f"\n[RECORD {k} = {v}]\n" for k, v in pairs]
            probe_user = header + "".join(recs) + footer
            probe_prompt = tok.apply_chat_template(
                [{"role": "user", "content": probe_user}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            overhead_toks = len(tok.encode(probe_prompt, add_special_tokens=False))
            hay_budget = l - overhead_toks - 12  # Leave small margin so final prompt lands in [L-64, L] // 최종 프롬프트가 [L-64, L]에 들도록 약간의 여유 확보
            if hay_budget < 256:
                raise ValueError(f"Context length {l} too small for mv8 overhead {overhead_toks}")

            bid, book_toks = pool.TakeBook(tok, min_tokens=hay_budget + 64)
            hay_toks = book_toks[:hay_budget]

            # Split haystack at stratified depths and interleave the 8 records // 건초더미를 계층화된 깊이로 나누고 8개 레코드를 교차 배치
            cuts = [int(round(d * len(hay_toks))) for d in MV8_DEPTHS[:n_keys]]
            parts = []
            prev = 0
            for c, rec in zip(cuts, recs):
                parts.append(tok.decode(hay_toks[prev:c], skip_special_tokens=True))
                parts.append(rec)
                prev = c
            parts.append(tok.decode(hay_toks[prev:], skip_special_tokens=True))

            user_msg = header + "".join(parts) + footer
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            n_tok = len(tok.encode(prompt, add_special_tokens=False))
            # Fine-tune haystack tail if BPE boundary shifted token count outside [L - LENGTH_TOL, L] // BPE 경계로 토큰 수가 [L - LENGTH_TOL, L]을 벗어나면 건초더미 끝부분 미세 조정
            if n_tok > l or n_tok < l - LENGTH_TOL:
                delta = n_tok - (l - 16)
                adj_budget = max(256, hay_budget - delta)
                hay_toks = book_toks[:adj_budget]
                cuts = [int(round(d * len(hay_toks))) for d in MV8_DEPTHS[:n_keys]]
                parts, prev = [], 0
                for c, rec in zip(cuts, recs):
                    parts.append(tok.decode(hay_toks[prev:c], skip_special_tokens=True))
                    parts.append(rec)
                    prev = c
                parts.append(tok.decode(hay_toks[prev:], skip_special_tokens=True))
                prompt = tok.apply_chat_template(
                    [{"role": "user", "content": header + "".join(parts) + footer}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                n_tok = len(tok.encode(prompt, add_special_tokens=False))
                if n_tok > l:
                    # Hard trim last segment tokens to guarantee n_tok <= L // n_tok <= L을 보장하기 위해 마지막 세그먼트 토큰 강제 절단
                    last_t = tok.encode(parts[-1], add_special_tokens=False)
                    parts[-1] = tok.decode(last_t[: max(0, len(last_t) - (n_tok - l + 4))], skip_special_tokens=True)
                    prompt = tok.apply_chat_template(
                        [{"role": "user", "content": header + "".join(parts) + footer}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    n_tok = len(tok.encode(prompt, add_special_tokens=False))

            items.append({
                "suite": "A1",
                "task": "gutenberg_mv8",
                "source": "gutenberg",
                "ood_claim": True,
                "ctx": l,
                "item": item_id,
                "book_id": bid,
                "n_in": n_tok,
                "max_new": max_new,
                "gold_pairs": pairs,
                "prompt": prompt,
                "prompt_sha1": Sha1Text(prompt),
            })
    return items


def ScoreGutenbergMv8(text: str, gold_pairs: list[tuple[str, str]]) -> dict[str, float]:
    """Score mv8 output: per_key_acc (0-100), all8_strict_em (0/100), token_f1 (0-100)."""
    clean = StripThink(text)
    pred_map: dict[str, str] = {}
    for line in clean.split("\n"):
        m = re.search(r"(TAG_[A-Z]+_\d+)\s*[:=]\s*([A-Z0-9]{4,12})", line.strip().upper())
        if m and m.group(1) not in pred_map:
            pred_map[m.group(1)] = m.group(2)
    hits = sum(1 for k, v in gold_pairs if pred_map.get(k) == v)
    per_key_acc = 100.0 * hits / max(1, len(gold_pairs))
    all8_em = 100.0 if hits == len(gold_pairs) else 0.0
    gold_str = " ".join(v for _, v in gold_pairs)
    pred_str = " ".join(pred_map.get(k, "") for k, _ in gold_pairs)
    tok_f1 = 100.0 * lbe.QaF1Score(pred_str, gold_str)
    return {"per_key_acc": per_key_acc, "all8_strict_em": all8_em, "token_f1": tok_f1}


# Suite A2: VT (In-Family Regression Check) // 스위트 A2: VT (동일 분포 회귀 검사)


def BuildVtRegression(
    tok,
    lengths: tuple[int, ...],
    n_per_len: int,
    *,
    start_id: int = VT_BENCH_START_ID,
    max_new: int = 64,
) -> list[dict[str, Any]]:
    """Suite A2 (In-family regression check — NOT OOD): fresh VT IDs 50000..50199."""
    from token_axis_probe import BuildItems

    items: list[dict[str, Any]] = []
    for l in lengths:
        its, _ = BuildItems(
            Namespace(task="vt", ctx=l, items=f"{start_id}:{start_id + n_per_len}", max_new=max_new), tok
        )
        for it in its:
            pr = it["prompt"]
            n_tok = int(it["pr"].get("prompt_tokens") or len(tok.encode(pr, add_special_tokens=False)))
            items.append({
                "suite": "A2",
                "task": "vt",
                "source": "vt_synth",
                "ood_claim": False,  # Strictly in-family regression check (Opus 5.5 finding #1) // 엄격한 동일 분포 회귀 검사 (Opus 5.5 지적 #1)
                "ctx": l,
                "item": int(it["item"]),
                "n_in": n_tok,
                "max_new": max_new,
                "gold_names": list(it["pr"]["gold"]),
                "prompt": pr,
                "prompt_sha1": Sha1Text(pr),
            })
    return items


def ScoreVt(text: str, gold_names: list[str], n_new_tokens: int) -> dict[str, float]:
    """All 7 VT metrics to prevent recall gaming (Decision B4-A2)."""
    clean = StripThink(text)
    # Match exact VT name extraction convention (5-letter uppercase variable tokens) // 정확한 VT 이름 추출 규칙(5글자 대문자 변수 토큰)에 맞춤
    found = re.findall(r"\b[A-Z]{5}\b", clean)
    pred_set = set(found)
    gold_set = set(gold_names)
    tp = len(pred_set & gold_set)
    rec = 100.0 * tp / max(1, len(gold_set))
    prec = 100.0 * tp / max(1, len(pred_set)) if pred_set else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    strict = 100.0 if pred_set == gold_set else 0.0
    return {
        "recall": rec,
        "precision": prec,
        "f1": f1,
        "strict_em": strict,
        "n_names": float(len(pred_set)),
        "new_tokens": float(n_new_tokens),
    }


# Suite B: Gutenberg Continuous Decode-KL (100% OOD) // 스위트 B: Gutenberg 연속 디코드 KL (100% OOD)


def BuildGutenbergKl(
    tok,
    lengths: tuple[int, ...],
    n_per_len: int,
    pool: GutenbergBookPool,
    *,
    tf_tokens: int = 128,
    greedy_tokens: int = 64,
) -> list[dict[str, Any]]:
    """Suite B (100% Project Gutenberg, zero DCLM/FineWeb-Edu): exact L-token prefill + 128-tok teacher-forced KL."""
    items: list[dict[str, Any]] = []
    for li, l in enumerate(lengths):
        for j in range(n_per_len):
            bid, book_toks = pool.TakeBook(tok, min_tokens=l + tf_tokens + 16)
            prompt_ids = book_toks[:l]
            target_ids = book_toks[l : l + tf_tokens]
            prompt_str = tok.decode(prompt_ids, skip_special_tokens=True)
            items.append({
                "suite": "B",
                "task": "gutenberg_kl",
                "source": "gutenberg",
                "ood_claim": True,
                "ctx": l,
                "item": li * 1000 + j,
                "book_id": bid,
                "n_in": l,
                "prompt_ids": prompt_ids,
                "target_ids": target_ids,
                "greedy_tokens": greedy_tokens,
                "prompt": prompt_str,
                "prompt_sha1": Sha1Text(prompt_str),
            })
    return items


# Suite C: Real Public OOD (LongBench + GSM8K clean) // 스위트 C: 실제 공개 OOD (LongBench + GSM8K clean)


def LoadLongbenchFromZip(name: str) -> list[dict[str, Any]]:
    """Load a LongBench v1 jsonl file directly from the cached data.zip using split('\n') (never splitlines())."""
    zpath = FindLongbenchZip()
    member = f"data/{name}.jsonl"
    with zipfile.ZipFile(zpath, "r") as zf:
        raw = zf.read(member).decode("utf-8")
    return [json.loads(ln) for ln in raw.split("\n") if ln.strip()]


def FormatLongbenchPrompt(tok, base_task: str, row: dict[str, Any], prompt_tmpl: str, max_prompt: int) -> tuple[str, int]:
    """Official LongBench head+tail truncation + Qwen3 chat template honoring PRED_NO_CHAT."""
    text = prompt_tmpl.format(**row)
    tids = tok.encode(text, add_special_tokens=False)
    if len(tids) > max_prompt:
        half = max_prompt // 2
        text = tok.decode(tids[:half], skip_special_tokens=True) + tok.decode(tids[-half:], skip_special_tokens=True)
    if base_task not in PRED_NO_CHAT:
        text = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    return text, len(tok.encode(text, add_special_tokens=False))


def BuildSuiteC(
    tok,
    guard: LeakageGuard,
    *,
    gsm8k_n: int = 300,
    max_rp_non_e: int | None = None,
    max_rp_e_tail: int | None = None,
    max_qa: int | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Suite C: repobench-p clean union + narrativeqa (200) + musique (200) + gsm8k_clean (300)."""
    p = json.loads((OFFICIAL / "dataset2prompt.json").read_text(encoding="utf-8"))
    m = json.loads((OFFICIAL / "dataset2maxlen.json").read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []

    # C1: repobench-p clean union = non-E (excluding any _e overlap) + untouched >16k tail of repobench-p_e // C1: repobench-p clean 합집합 = non-E (_e 중복 제외) + repobench-p_e의 미사용 >16k 꼬리 구간
    rp_non_e = LoadLongbenchFromZip("repobench-p")
    rp_e = LoadLongbenchFromZip("repobench-p_e")
    e_csha = {Sha1Text(r.get("context", "")) for r in rp_e}
    e_ids = {str(r["_id"]) for r in rp_e}

    idx_c1 = 0
    n_non_e = 0
    for r in rp_non_e:
        if max_rp_non_e is not None and n_non_e >= max_rp_non_e:
            break
        csha = Sha1Text(r.get("context", ""))
        rid = str(r["_id"])
        if rid in e_ids or csha in e_csha or rid in guard.blocked_ids or csha in guard.blocked_context_sha1:
            continue
        pr, n_tok = FormatLongbenchPrompt(tok, "repobench-p", r, p["repobench-p"], MAX_LONGBENCH_PROMPT)
        items.append({
            "suite": "C1",
            "task": "repobench-p_clean",
            "source": "longbench_repobench-p",
            "split": "repobench-p",
            "ood_claim": True,
            "ctx": n_tok,
            "bucket": LengthBucket(n_tok),
            "item": idx_c1,
            "_id": rid,
            "context_sha1": csha,
            "n_in": n_tok,
            "max_new": int(m["repobench-p"]),
            "answers": list(r["answers"]),
            "prompt": pr,
            "prompt_sha1": Sha1Text(pr),
        })
        idx_c1 += 1
        n_non_e += 1

    n_e_tail = 0
    for r in rp_e:
        if max_rp_e_tail is not None and n_e_tail >= max_rp_e_tail:
            break
        rid = str(r["_id"])
        csha = Sha1Text(r.get("context", ""))
        if rid in guard.blocked_ids or csha in guard.blocked_context_sha1 or rid in guard.blocked_lb6_repobench_e_ids:
            continue
        pr, n_tok = FormatLongbenchPrompt(tok, "repobench-p", r, p["repobench-p"], MAX_LONGBENCH_PROMPT)
        if n_tok <= 16384:
            continue
        items.append({
            "suite": "C1",
            "task": "repobench-p_clean",
            "source": "longbench_repobench-p_e_tail",
            "split": "repobench-p_e",
            "ood_claim": True,
            "ctx": n_tok,
            "bucket": LengthBucket(n_tok),
            "item": idx_c1,
            "_id": rid,
            "context_sha1": csha,
            "n_in": n_tok,
            "max_new": int(m["repobench-p"]),
            "answers": list(r["answers"]),
            "prompt": pr,
            "prompt_sha1": Sha1Text(pr),
        })
        idx_c1 += 1
        n_e_tail += 1

    # C2 (narrativeqa, 200) & C3 (musique, 200) // C2 (narrativeqa, 200) 및 C3 (musique, 200)
    for suite_code, task in (("C2", "narrativeqa"), ("C3", "musique")):
        rows = LoadLongbenchFromZip(task)
        n_qa = 0
        for j, r in enumerate(rows):
            if max_qa is not None and n_qa >= max_qa:
                break
            rid = str(r["_id"])
            csha = Sha1Text(r.get("context", ""))
            if rid in guard.blocked_ids or csha in guard.blocked_context_sha1:
                continue
            pr, n_tok = FormatLongbenchPrompt(tok, task, r, p[task], MAX_LONGBENCH_PROMPT)
            items.append({
                "suite": suite_code,
                "task": task,
                "source": f"longbench_{task}",
                "ood_claim": True,
                "ctx": n_tok,
                "bucket": LengthBucket(n_tok),
                "item": j,
                "_id": rid,
                "context_sha1": csha,
                "n_in": n_tok,
                "max_new": int(m[task]),
                "answers": list(r["answers"]),
                "prompt": pr,
                "prompt_sha1": Sha1Text(pr),
            })
            n_qa += 1

    # C4: gsm8k_clean (300 items sampled from untouched 819 test items) // C4: gsm8k_clean (미사용 테스트 819개에서 샘플링한 300개 항목)
    gsm_data = bse.LoadSplit("gsm8k")
    clean_idxs = [i for i in range(len(gsm_data)) if i not in guard.blocked_gsm8k_indices]
    rng = random.Random(seed)
    chosen = sorted(rng.sample(clean_idxs, min(gsm8k_n, len(clean_idxs))))
    for j, hf_idx in enumerate(chosen):
        row = gsm_data[hf_idx]
        pr = bse.ChatPrompt(tok, bse.UserText("gsm8k", row))
        n_tok = len(tok.encode(pr, add_special_tokens=False))
        items.append({
            "suite": "C4",
            "task": "gsm8k_clean",
            "source": "gsm8k_test_clean",
            "ood_claim": True,
            "ctx": n_tok,
            "bucket": LengthBucket(n_tok),
            "item": j,
            "hf_idx": hf_idx,
            "n_in": n_tok,
            "max_new": 320,
            "gold": bse.GoldOf("gsm8k", row),
            "prompt": pr,
            "prompt_sha1": Sha1Text(pr),
        })

    return items


def ScoreSuiteCItem(item: dict[str, Any], text: str) -> float:
    """Official metric for Suite C items (0-100 scale)."""
    task = item["task"]
    clean = StripThink(text)
    if task == "repobench-p_clean":
        return 100.0 * max((CodeSimScore(clean, g) for g in item["answers"]), default=0.0)
    if task in ("narrativeqa", "musique"):
        if task in EVAL_FIRST_LINE:
            clean = clean.lstrip("\n").split("\n")[0]
        return 100.0 * max((lbe.QaF1Score(clean, g) for g in item["answers"]), default=0.0)
    if task == "gsm8k_clean":
        return 100.0 * float(bse.ScoreOut("gsm8k", clean, item["gold"])["correct"])
    raise ValueError(f"Unknown Suite C task {task!r}")


# Decision B5 & B6: Statistics // 결정 B5 및 B6: 통계


def PairedBootstrapNi(
    method_scores: list[float],
    ref_scores: list[float],
    *,
    delta_ni: float = 1.5,
    n_boot: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Item-level paired bootstrap Non-Inferiority & Superiority test (Decision B6).
    Non-inferiority passes iff 95% CI lower bound >= -delta_ni.
    Superiority passes iff 95% CI lower bound > 0."""
    assert len(method_scores) == len(ref_scores) and len(method_scores) > 0
    a = np.asarray(method_scores, dtype=np.float64)
    b = np.asarray(ref_scores, dtype=np.float64)
    diff = a - b
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    mean_d = float(diff.mean())
    return {
        "n": n,
        "method_mean": float(a.mean()),
        "ref_mean": float(b.mean()),
        "mean_diff": mean_d,
        "ci_lo": lo,
        "ci_hi": hi,
        "delta_ni": delta_ni,
        "non_inferior_pass": bool(lo >= -delta_ni),
        "superior_pass": bool(lo > 0.0),
    }


def ScoreWithOomRules(
    method_recs: dict[Any, dict[str, Any]],
    ref_recs: dict[Any, dict[str, Any]],
    metric_key: str,
    *,
    delta_ni: float = 1.5,
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """Decision B5 OOM scoring rule: reports BOTH feasible-intersection NI stats AND coverage-penalized score."""
    all_keys = sorted(set(method_recs) & set(ref_recs))
    feas_m, feas_r = [], []
    cov_m, cov_r = [], []
    n_oom_m = n_oom_r = 0
    for k in all_keys:
        rm, rr = method_recs[k], ref_recs[k]
        m_ok = rm.get("status", "ok") == "ok"
        r_ok = rr.get("status", "ok") == "ok"
        if not m_ok:
            n_oom_m += 1
        if not r_ok:
            n_oom_r += 1
        mv = float(rm[metric_key]) if m_ok else 0.0
        rv = float(rr[metric_key]) if r_ok else 0.0
        cov_m.append(mv)
        cov_r.append(rv)
        if m_ok and r_ok:
            feas_m.append(mv)
            feas_r.append(rv)
    return {
        "n_total": len(all_keys),
        "method_feasibility": f"{len(all_keys) - n_oom_m}/{len(all_keys)}",
        "ref_feasibility": f"{len(all_keys) - n_oom_r}/{len(all_keys)}",
        "feasible_intersection": PairedBootstrapNi(feas_m, feas_r, delta_ni=delta_ni, n_boot=n_boot, seed=seed)
        if feas_m else None,
        "coverage_penalized": PairedBootstrapNi(cov_m, cov_r, delta_ni=delta_ni, n_boot=n_boot, seed=seed)
        if cov_m else None,
    }


def BuildAllDatasets(tok, tier: str = "fast") -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Build all suites for tier ('pilot' | 'fast' | 'full') and run mandatory verify_zero_leakage()."""
    guard = LeakageGuard()
    pool = GutenbergBookPool(seed=20261201 if tier != "pilot" else 20269999)
    if tier == "pilot":
        lens = PILOT_LENGTH_GRID
        a1 = BuildGutenbergMv8(tok, lens, n_per_len=10, pool=pool, start_id=MV8_PILOT_START_ID)
        suites = {"A1": a1}
    elif tier == "fast":
        lens = FAST_LENGTH_GRID
        suites = {
            "A1": BuildGutenbergMv8(tok, lens, n_per_len=64, pool=pool, start_id=MV8_BENCH_START_ID),
            "A2": BuildVtRegression(tok, lens, n_per_len=64, start_id=VT_BENCH_START_ID),
            "B": BuildGutenbergKl(tok, lens, n_per_len=32, pool=pool),
            "C": BuildSuiteC(tok, guard, gsm8k_n=100, seed=0),
        }
    elif tier == "overnight":
        lens = LENGTH_GRID
        suites = {
            "A1": BuildGutenbergMv8(tok, lens, n_per_len=64, pool=pool, start_id=MV8_BENCH_START_ID),
            "A2": BuildVtRegression(tok, lens, n_per_len=64, start_id=VT_BENCH_START_ID),
            "B": BuildGutenbergKl(tok, lens, n_per_len=32, pool=pool),
            "C": BuildSuiteC(tok, guard, gsm8k_n=100, max_rp_non_e=160, max_rp_e_tail=40, max_qa=100, seed=0),
        }
    elif tier == "full":
        lens = LENGTH_GRID
        suites = {
            "A1": BuildGutenbergMv8(tok, lens, n_per_len=200, pool=pool, start_id=MV8_BENCH_START_ID),
            "A2": BuildVtRegression(tok, lens, n_per_len=200, start_id=VT_BENCH_START_ID),
            "B": BuildGutenbergKl(tok, lens, n_per_len=64, pool=pool),
            "C": BuildSuiteC(tok, guard, gsm8k_n=300, seed=0),
        }
    else:
        raise ValueError(f"Unknown tier {tier!r}; expected 'pilot', 'fast', 'overnight', or 'full'")

    flat = [it for lst in suites.values() for it in lst]
    report = guard.VerifyZeroLeakage(flat)
    report["tier"] = tier
    report["code_sim_backend"] = CodeSimBackendInfo()
    report["suite_counts"] = {k: len(v) for k, v in suites.items()}
    return suites, report
