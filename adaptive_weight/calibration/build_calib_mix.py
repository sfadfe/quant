#!/usr/bin/env python3
"""Mixed prompt set for per-layer KL tables: one table from the `calib` sources mixed together, one table per
`heldout` source (never mixed into the calib table). Tokenizer only (Qwen3-8B, quantized/Qwen3-8B-BF16); no model,
no GPU.

Sources (64 prompts each, one jsonl per source under <out>/<role>/):
  role     source                  kind                    from
  calib    lcc_e                   code                    LongBench-E, official prompt "lcc", no chat template
  calib    niah_mk                 niah                    nested_longctx_eval.Prompts (multi-key needle)
  calib    fineweb_edu             plain_text              Fineweb-Edu held-out half, 2048-token document prefix
  heldout  repobench-p_e           code                    LongBench-E, official prompt "repobench-p", no chat template
  heldout  vt                      niah_like               nested_longctx_eval.Prompts (variable tracking)
  heldout  passage_retrieval_en_e  niah_like               LongBench-E, longbench_eval.PROMPT, chat template
  heldout  hotpotqa_e              qa                      LongBench-E, longbench_eval.PROMPT, chat template
  heldout  trec_e                  fewshot_classification  LongBench-E, official prompt "trec", no chat template
  heldout  samsum_e                fewshot_summarization   LongBench-E, official prompt "samsum", no chat template
  heldout  qasper_e                qa                      LongBench-E, official prompt "qasper", chat template
  heldout  multifieldqa_en_e       qa                      LongBench-E, official prompt "multifieldqa_en", chat template
Chat template = Qwen3, enable_thinking=False (nested_longctx_eval.Prompts.chat). No chat template for
lcc/repobench-p/trec/samsum as LongBench pred.py (and longbench_eval.NO_CHAT). A LongBench-E source with fewer than
64 qualifying items takes all of them.

LongBench-E: items from the cached zai-org/LongBench data.zip; item = line index of data/<task>.jsonl
(= longbench_eval.load_task "idx"), item_id = "_id". Prompt = longbench_eval.Builder(tok, 31500).build (no kept item
is truncated). Only prompts with <= MAX_TOKENS tokens (len(tok(prompt, add_special_tokens=False).input_ids)) are
kept, and one random item per document context (qasper_e / multifieldqa_en_e ask several questions on one
document). Strata by prompt tokens 0-4k / 4-8k / 8-12k / 12-16k, 16 per stratum; a stratum with fewer items gives its
shortfall to the strata with spare items (water-filling); random.Random per (task, stratum), fixed SEED.
niah_mk / vt: settings of token_axis_probe.VT_SETTINGS (results/20261123T122746Z_ceiling/settings.json, the standard
runs), ctx 4096 / 8192 / 16384 (22 / 21 / 21), items GEN_ITEM0[task].. (earlier runs used items 0-799 and 1000-1009
of both tasks).
fineweb_edu: build_nested_layer_rank.heldout_samples (held-out half, shuffled by FW_SEED, first 2048 tokens of docs
with >= 2048 tokens), minus the rows of FW_EXCLUDE_FILES (layer_rank128, KV calibration and other earlier runs); the
prompt is decode(ids[:2048]) and only docs whose prompt re-tokenizes to the same 2048 ids are kept.
Half labels a / b: per stratum, prompts sorted by (tokens, item) and paired; one random label per pair; leftover
singles across strata alternate a / b.

  python build_calib_mix.py build [--out-dir D]     # default adaptive_weight/results/calib_mix_v1
  python build_calib_mix.py check [--out-dir D] [--rebuild-dir D2] [--row-numbering] [--fw-content]

Loader for measurement code (role is required; a source of the other role is refused):
  from build_calib_mix import load_calib_mix, calib_prompts
  calib = calib_prompts()                                   # the mixed calib list (lcc_e + niah_mk + fineweb_edu)
  held = load_calib_mix("heldout")                          # {source: [records]}, one table per source
"""

from __future__ import annotations

import argparse
import bisect
import glob
import hashlib
import json
import random
import sys
import zipfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "adaptive_weight"
for _d in (ROOT, ROOT / "calibration", REPO / "bench" / "datasets", REPO / "bench" / "run"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

VERSION = "calib_mix_v1"
DEFAULT_DIR = ROOT / "results" / VERSION
SEED = 20261130
N_PER_SOURCE = 64
MAX_TOKENS = 16384
MAX_NEW = 64
LB_MAX_PROMPT = 31500  # longbench_eval default `--max-prompt-tokens` (no kept item reaches it) // longbench_eval 기본 `--max-prompt-tokens` (유지된 항목 중 도달하는 것 없음)
LB_ZIP = Path.home() / ".cache/huggingface/hub/datasets--zai-org--LongBench/snapshots/" \
    "5e628be450b7e67fb7ae6e201bd6d8f7056f7672/data.zip"
LB_OFFICIAL = REPO / "data" / "longbench_v1" / "official"
LB_LOCAL = REPO / "data" / "longbench_v1" / "data"  # Extracted copies used by the benchmark scripts // 벤치마크 스크립트가 사용하는 추출된 사본
LB_STRATA = [(0, 4096, "0-4k"), (4096, 8192, "4-8k"), (8192, 12288, "8-12k"), (12288, MAX_TOKENS + 1, "12-16k")]
GEN_CTX = (4096, 8192, 16384)
GEN_ITEM0 = {"niah_mk": 30000, "vt": 20000}  # Earlier runs: items 0-799 and 1000-1009 of both tasks // 이전 실행: 두 태스크의 항목 0-799 및 1000-1009
FW_SEQ = 2048
FW_SEED = 3000  # Earlier: layer_rank128 seeds 0-7, KV calibration 1000, kvq_kl_eval 2000 // 이전: layer_rank128 시드 0-7, KV calibration 1000, kvq_kl_eval 2000
FW_CANDIDATES = 128  # heldout_samples draws this many; the first 64 that pass the filters are kept // heldout_samples가 이만큼 추출하며 필터를 통과한 처음 64개를 유지
FW_EXCLUDE_FILES = [  # (path, kind): Fineweb-Edu rows already used // (path, kind): 이미 사용된 Fineweb-Edu 행
    *[(f"results/20261123T120441Z_layer_rank128/rank_seed{s}.json", "layer_rank128") for s in range(8)],
    ("results/20261123T120441Z_layer_rank128/subset_kl_seed0.json", "layer_rank128"),
    ("results/20261123T120441Z_layer_rank128/summary.json", "layer_rank128"),
    ("adaptive_weight/results/kvq_calib_843_w8.pt", "kv_calibration"),
    ("results/20261123T123852Z_kvq_kl/results.json", "other"),
    ("adaptive_weight/results/layer_rank_matgptq842_4to2.json", "other"),
    ("adaptive_weight/results/layer_rank_matgptq843_4to3.json", "other"),
    ("adaptive_weight/results/layer_rank_matgptq843_8to4.json", "other"),
]
ROLES = ("calib", "heldout")
SOURCES = {  # name -> (role, kind, LongBench official prompt key or None); manifest / file order // name -> (role, kind, LongBench 공식 프롬프트 키 또는 None); 매니페스트/파일 순서
    "lcc_e": ("calib", "code", "lcc"),
    "niah_mk": ("calib", "niah", None),
    "fineweb_edu": ("calib", "plain_text", None),
    "repobench-p_e": ("heldout", "code", "repobench-p"),
    "vt": ("heldout", "niah_like", None),
    "passage_retrieval_en_e": ("heldout", "niah_like", "passage_retrieval_en"),
    "hotpotqa_e": ("heldout", "qa", "hotpotqa"),
    "trec_e": ("heldout", "fewshot_classification", "trec"),
    "samsum_e": ("heldout", "fewshot_summarization", "samsum"),
    "qasper_e": ("heldout", "qa", "qasper"),
    "multifieldqa_en_e": ("heldout", "qa", "multifieldqa_en"),
}
ROLE = {s: v[0] for s, v in SOURCES.items()}
LB_SOURCES = [s for s, v in SOURCES.items() if v[2] is not None]
GEN_SOURCES = list(GEN_ITEM0)
# pred.py / longbench_eval.py comment: no build_chat for trec/triviaqa/samsum/lsht/lcc/repobench-p // pred.py / longbench_eval.py 주석: trec/triviaqa/samsum/lsht/lcc/repobench-p에는 build_chat 미사용
NO_CHAT = {"lcc_e", "repobench-p_e", "trec_e", "samsum_e"}
STRATUM_ORDER = [n for _a, _b, n in LB_STRATA] + [f"ctx{c}" for c in GEN_CTX] + ["2k"]


def Sha256Bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def Dumps(o: Any) -> str:
    return json.dumps(o, ensure_ascii=False, sort_keys=True)


# Loader // 로더


def LoadCalibMix(role: str, sources=None, half: str | None = None, out_dir: Path | str = DEFAULT_DIR,
                   Verify: bool = True) -> dict[str, list[dict[str, Any]]]:
    """{source: records} of one role ("calib" or "heldout"; required). sources: None = every source of that role
    (manifest order); naming a source of the other role raises ValueError. half: None, "a" or "b". Files are read
    only from <out_dir>/<role>/; every record must carry this role and source. verify: sha256 of every file read
    must match manifest.json. Record keys: role, source, kind, item, item_id, prompt, prompt_tokens, max_new_tokens,
    half, stratum, chat_template, answers, meta, prompt_sha1."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    if half not in (None, "a", "b"):
        raise ValueError(f"half must be None, 'a' or 'b', got {half!r}")
    d = Path(out_dir)
    man = json.loads((d / "manifest.json").read_text())
    mine = [s for s, e in man["sources"].items() if e["role"] == role]
    names = mine if sources is None else ([sources] if isinstance(sources, str) else list(sources))
    out: dict[str, list[dict[str, Any]]] = {}
    for s in names:
        if s not in man["sources"]:
            raise KeyError(f"{s} not in {d / 'manifest.json'} ({list(man['sources'])})")
        e = man["sources"][s]
        if e["role"] != role or ROLE.get(s) != role:
            raise ValueError(f"{s} is a {e['role']} source; load_calib_mix(role={role!r}) does not return it")
        p = d / e["file"]
        if p.parent != d / role:
            raise RuntimeError(f"{p}: not under {d / role}")
        b = p.read_bytes()
        if Verify and Sha256Bytes(b) != e["sha256"]:
            raise RuntimeError(f"{p}: sha256 differs from manifest.json")
        recs = []
        for line in b.decode("utf-8").split("\n"):
            if line.strip():
                r = json.loads(line)
                if r["role"] != role or r["source"] != s:
                    raise RuntimeError(f"{p}: record ({r['role']}, {r['source']}, {r['item']}) in a {role}/{s} file")
                if half is None or r["half"] == half:
                    recs.append(r)
        out[s] = recs
    return out


def CalibPrompts(half: str | None = None, out_dir: Path | str = DEFAULT_DIR) -> list[dict[str, Any]]:
    """The mixed calib list (all calib sources, manifest order); never contains a heldout record."""
    return [r for xs in LoadCalibMix("calib", half=half, out_dir=out_dir).values() for r in xs]


# Selection helpers // 선택 도우미


def WaterFill(avail: list[int], n: int) -> list[int]:
    """Equal quota per stratum capped by availability; the shortfall goes to strata with spare items (lower stratum
    first on ties)."""
    q = [0] * len(avail)
    left = n
    while left > 0:
        open_ = [i for i in range(len(avail)) if q[i] < avail[i]]
        if not open_:
            raise SystemExit(f"[error] only {sum(avail)} items for {n}")
        share, extra = divmod(left, len(open_))
        for j, i in enumerate(open_):
            add = min(share + (1 if j < extra else 0), avail[i] - q[i])
            q[i] += add
            left -= add
    return q


def AssignHalves(recs: list[dict[str, Any]], source: str) -> None:
    """recs carry 'stratum', 'prompt_tokens', 'item'. Sets r['half']."""
    strata: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        strata.setdefault(r["stratum"], []).append(r)
    singles = []
    for st in sorted(strata, key=STRATUM_ORDER.index):
        xs = sorted(strata[st], key=lambda r: (r["prompt_tokens"], r["item"]))
        rng = random.Random(f"{VERSION}|half|{source}|{st}|{SEED}")
        for k in range(0, len(xs) - 1, 2):
            a = rng.random() < 0.5
            xs[k]["half"], xs[k + 1]["half"] = ("a", "b") if a else ("b", "a")
        if len(xs) % 2:
            singles.append(xs[-1])
    rng = random.Random(f"{VERSION}|half|{source}|singles|{SEED}")
    first = "a" if rng.random() < 0.5 else "b"
    other = "b" if first == "a" else "a"
    for k, r in enumerate(singles):
        r["half"] = first if k % 2 == 0 else other


def LbStratum(n: int) -> str:
    for lo, hi, name in LB_STRATA:
        if lo <= n < hi:
            return name
    raise ValueError(n)


# Sources // 소스 목록


def ReadLb(task: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rows as longbench_eval.load_task (split on "\\n", non-empty lines, idx = position), from data.zip."""
    with zipfile.ZipFile(LB_ZIP) as z:
        b = z.read(f"data/{task}.jsonl")
    rows = [json.loads(line) for line in b.decode("utf-8").split("\n") if line.strip()]
    for i, r in enumerate(rows):
        r["idx"] = i
    loc = LB_LOCAL / f"{task}.jsonl"
    info = {"zip_member": f"data/{task}.jsonl", "member_sha256": Sha256Bytes(b), "n_items": len(rows),
            "local_copy": str(loc.relative_to(REPO)) if loc.exists() else None,
            "local_copy_identical": (loc.read_bytes() == b) if loc.exists() else None}
    return rows, info


def RegisterLb() -> Any:
    """longbench_eval with runtime entries for the LongBench-E tasks it does not define (official prompts; pred.py
    chat rule). Entries of the existing tasks are not changed; they must equal the official prompts."""
    import longbench_eval as lbe

    off_p = json.loads((LB_OFFICIAL / "dataset2prompt.json").read_text())
    for s in LB_SOURCES:
        key = SOURCES[s][2]
        if s not in lbe.PROMPT:  # Runtime entry; longbench_eval.py itself is not changed // 런타임 항목; longbench_eval.py 자체는 변경하지 않음
            lbe.PROMPT[s] = off_p[key]
            lbe.MAXLEN[s] = MAX_NEW
            if s in NO_CHAT:
                lbe.NO_CHAT.add(s)
        if (s in lbe.NO_CHAT) != (s in NO_CHAT):
            raise SystemExit(f"[error] {s}: longbench_eval.NO_CHAT disagrees with pred.py build_chat rule")
        if lbe.PROMPT[s] != off_p[key]:
            raise SystemExit(f"[error] longbench_eval.PROMPT[{s}] != official {key}")
    return lbe


def BuildLb(task: str, tok, lbe) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows, info = ReadLb(task)
    builder = lbe.Builder(tok, LB_MAX_PROMPT)
    off_len = json.loads((LB_OFFICIAL / "dataset2maxlen.json").read_text())[SOURCES[task][2]]
    cand: dict[str, list[dict[str, Any]]] = {name: [] for _lo, _hi, name in LB_STRATA}
    n_over = 0
    for r in rows:
        b = builder.Build(task, r)
        if b["prompt_tokens"] > MAX_TOKENS:
            n_over += 1
            continue
        if b["truncated"]:
            raise RuntimeError(f"{task} idx {r['idx']}: truncated but <= {MAX_TOKENS} tokens")
        cand[LbStratum(b["prompt_tokens"])].append({
            "source": task, "kind": SOURCES[task][1], "item": r["idx"], "item_id": r["_id"],
            "prompt": b["prompt"], "prompt_tokens": b["prompt_tokens"], "max_new_tokens": MAX_NEW,
            "stratum": LbStratum(b["prompt_tokens"]), "chat_template": task not in NO_CHAT,
            "answers": list(r["answers"]),
            "meta": {"length_words": int(r["length"]), "official_max_new": int(off_len),
                     "language": r.get("language"), "raw_tokens": b["raw_tokens"],
                     "context_sha1": hashlib.sha1(r["context"].encode("utf-8")).hexdigest()}})
    # Several questions on one document (qasper_e, multifieldqa_en_e): keep one random item per context // 한 문서에 여러 질문이 있는 경우(qasper_e, multifieldqa_en_e): 문맥당 무작위 1개 항목만 유지
    groups: dict[str, list[dict[str, Any]]] = {}
    for xs in cand.values():
        for c in xs:
            groups.setdefault(c["meta"]["context_sha1"], []).append(c)
    keep = set()
    for h in sorted(groups):
        xs = sorted(groups[h], key=lambda r: r["item"])
        keep.add(random.Random(f"{VERSION}|{task}|context|{h}|{SEED}").choice(xs)["item"])
    n_dup = sum(len(xs) for xs in cand.values()) - len(keep)
    cand = {k: [c for c in xs if c["item"] in keep] for k, xs in cand.items()}
    names = [name for _lo, _hi, name in LB_STRATA]
    avail = [len(cand[n]) for n in names]
    quota = WaterFill(avail, min(N_PER_SOURCE, sum(avail)))  # Fewer qualifying items: take all // 조건 충족 항목이 적으면 전부 선택
    out = []
    for name, k in zip(names, quota):
        xs = sorted(cand[name], key=lambda r: r["item"])
        rng = random.Random(f"{VERSION}|{task}|{name}|{SEED}")
        out += sorted(rng.sample(xs, k), key=lambda r: r["item"])
    info.update({"n_qualifying": sum(avail), "excluded_over_max_tokens": n_over,
                 "excluded_same_context": n_dup,
                 "available_per_stratum": dict(zip(names, avail)), "chosen_per_stratum": dict(zip(names, quota))})
    return out, info


def BuildGen(task: str, tok, p, st: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """niah_mk / vt from nested_longctx_eval.Prompts (P built with the standard settings st)."""
    from token_axis_probe import VT_SETTINGS

    base, extra = divmod(N_PER_SOURCE, len(GEN_CTX))
    counts = [base + (1 if j < extra else 0) for j in range(len(GEN_CTX))]
    out = []
    item = GEN_ITEM0[task]
    for ctx, k in zip(GEN_CTX, counts):
        for _ in range(k):
            pr = p.Get(task, ctx, item)
            if pr["prompt_tokens"] > MAX_TOKENS:
                raise RuntimeError(f"{task} ctx {ctx} item {item}: {pr['prompt_tokens']} tokens")
            if task == "vt":
                answers = list(pr["gold"])
                meta = {"ctx": ctx, "value": pr["value"], "distractor_names": pr["distractor_names"],
                        "official_max_new": int(st["vt_max_new"]),
                        "score": "nested_longctx_eval.score('vt', rec_as_item, output): answers = gold chain"}
            else:
                answers = [pr["gold"]]
                meta = {"ctx": ctx, "target_key": pr["target_key"], "target_depth": pr["target_depth"],
                        "distractor_numbers": pr["distractor_numbers"], "official_max_new": int(st["niah_max_new"]),
                        "score": "nested_longctx_eval.score('niah_mk', ...): answers[0] in output"}
            out.append({"source": task, "kind": SOURCES[task][1], "item": item, "item_id": f"{task}|{ctx}|{item}",
                        "prompt": pr["prompt"], "prompt_tokens": pr["prompt_tokens"], "max_new_tokens": MAX_NEW,
                        "stratum": f"ctx{ctx}", "chat_template": True, "answers": answers, "meta": meta})
            item += 1
    info = {"generator": f"nested_longctx_eval.Prompts.get('{task}', ctx, item)",
            "settings_file": str(VT_SETTINGS.relative_to(REPO)), "settings": st, "ctx": list(GEN_CTX),
            "per_ctx": dict(zip([str(c) for c in GEN_CTX], counts)),
            "item_range": [GEN_ITEM0[task], item - 1],
            "earlier_items": "0-799 and 1000-1009 (task vt and niah_mk records in results/**/*.jsonl, "
                             "--items ranges in run scripts / logs)"}
    return out, info


def FwExcluded() -> tuple[set[int], dict[str, Any]]:
    def Ints(o) -> list[int]:
        if isinstance(o, int):
            return [o]
        if isinstance(o, list):
            return [x for v in o for x in Ints(v)]
        if isinstance(o, dict):
            return [x for v in o.values() for x in Ints(v)]
        return []

    def RowsOf(o) -> list[int]:
        res: list[int] = []
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("rows", "calib_rows_skipped"):
                    res += Ints(v)
                else:
                    res += RowsOf(v)
        elif isinstance(o, list):
            for v in o:
                res += RowsOf(v)
        return res

    allr: set[int] = set()
    per: dict[str, Any] = {}
    for rel, kind in FW_EXCLUDE_FILES:
        p = REPO / rel
        if not p.exists():
            raise SystemExit(f"[error] exclusion file {p} missing")
        if p.suffix == ".pt":
            import torch

            rs = [int(x) for x in torch.load(p, map_location="cpu", weights_only=True)["rows"]]
        else:
            rs = RowsOf(json.loads(p.read_text()))
        if not rs:
            raise SystemExit(f"[error] no rows in {p}")
        per[rel] = {"kind": kind, "n_rows": len(set(rs))}
        allr |= set(rs)
    return allr, per


def FwTexts(parquet_dir: Path, rows) -> dict[int, str]:
    """Full text of the given global rows (row numbering as heldout_samples), one read per row group."""
    import pyarrow.parquet as pq

    files = [pq.ParquetFile(p) for p in sorted(glob.glob(str(parquet_dir / "*.parquet")))]
    starts, groups, off = [], [], 0
    for fi, pf in enumerate(files):
        for gi in range(pf.metadata.num_row_groups):
            starts.append(off)
            groups.append((fi, gi))
            off += pf.metadata.row_group(gi).num_rows
    by: dict[int, list[int]] = {}
    for row in rows:
        by.setdefault(bisect.bisect_right(starts, row) - 1, []).append(row)
    out: dict[int, str] = {}
    for k, rs in sorted(by.items()):
        fi, gi = groups[k]
        col = files[fi].read_row_group(gi, columns=["text"]).column("text")
        for row in rs:
            out[row] = col[row - starts[k]].as_py() or ""
        del col
    return out


def BuildFw(tok) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from build_nested_layer_rank import HeldoutSamples
    from kv_quant_sim import PARQUET_DIR

    excl, per = FwExcluded()
    seqs, rows, scanned = HeldoutSamples(PARQUET_DIR, tok, FW_CANDIDATES, FW_SEQ, FW_SEED)
    out = []
    n_excl = n_rt = 0
    for ids, row in zip(seqs, rows):
        if len(out) >= N_PER_SOURCE:
            break
        if row in excl:
            n_excl += 1
            continue
        text = tok.decode(ids)
        if tok(text, add_special_tokens=False).input_ids != ids:
            n_rt += 1
            continue
        out.append({"source": "fineweb_edu", "kind": "plain_text", "item": int(row), "item_id": f"row{row}",
                    "prompt": text, "prompt_tokens": len(ids), "max_new_tokens": MAX_NEW, "stratum": "2k",
                    "chat_template": False, "answers": None,
                    "meta": {"row": int(row), "doc_prefix_tokens": FW_SEQ}})
    if len(out) < N_PER_SOURCE:
        raise SystemExit(f"[error] fineweb_edu: {len(out)} docs after filters from {FW_CANDIDATES}")
    out.sort(key=lambda r: r["item"])
    info = {"parquet_dir": str(PARQUET_DIR), "selection": "build_nested_layer_rank.heldout_samples(parquet_dir, tok, "
            f"{FW_CANDIDATES}, {FW_SEQ}, seed={FW_SEED}): held-out half of rows (MatGPTQ calibration uses the first "
            f"half), shuffled by seed, first {FW_SEQ} tokens of docs with >= {FW_SEQ} tokens; first 64 in that order "
            "kept that are not in the excluded rows and whose decode(ids) re-tokenizes to the same ids; no chat "
            "template",
            "seed": FW_SEED, "candidates": FW_CANDIDATES, "candidates_docs_scanned": scanned,
            "skipped_excluded_row": n_excl, "skipped_roundtrip": n_rt, "excluded_rows_total": len(excl),
            "exclude_files": per}
    return out, info


# Build // 빌드


def Tokenizer():
    from transformers import AutoTokenizer

    from nested_longctx_eval import BF16_DIR

    return AutoTokenizer.from_pretrained(str(BF16_DIR)), BF16_DIR


def Stats(xs: list[int]) -> dict[str, Any]:
    return {"min": min(xs), "mean": round(sum(xs) / len(xs), 1), "max": max(xs), "sum": sum(xs)}


def CmdBuild(args) -> int:
    from nested_longctx_eval import Prompts
    from token_axis_probe import VT_SETTINGS

    tok, bf16 = Tokenizer()
    out: Path = args.out_dir
    for ro in ROLES:
        (out / ro).mkdir(parents=True, exist_ok=True)
    lbe = RegisterLb()
    gen_st = json.loads(VT_SETTINGS.read_text())
    p = Prompts(tok, gen_st)
    man: dict[str, Any] = {
        "version": VERSION, "script": "adaptive_weight/build_calib_mix.py", "seed": SEED,
        "roles": {"calib": "mixed into one per-layer KL table", "heldout": "one table per source; never mixed into "
                  "the calib table"},
        "tokenizer": {"dir": str(Path(bf16).relative_to(REPO)) if str(bf16).startswith(str(REPO)) else str(bf16),
                      "tokenizer_json_sha256": Sha256Bytes((Path(bf16) / "tokenizer.json").read_bytes()),
                      "count": "len(tok(prompt, add_special_tokens=False).input_ids)"},
        "max_prompt_tokens": MAX_TOKENS, "max_new_tokens": MAX_NEW, "n_per_source": N_PER_SOURCE,
        "longbench": {"zip": str(LB_ZIP), "official_config": str(LB_OFFICIAL.relative_to(REPO)),
                      "builder": f"longbench_eval.Builder(tok, {LB_MAX_PROMPT}).build",
                      "no_chat_template": sorted(NO_CHAT),
                      "one_item_per_context": True,
                      "strata": [n for _a, _b, n in LB_STRATA],
                      "note": "LongBench-E items are also benchmark items; item = line index "
                              "(longbench_eval.load_task idx), item_id = _id; exclude these from later benchmarks"},
        "half_rule": "per stratum sorted by (prompt_tokens, item), consecutive pairs, one random a/b per pair; "
                     "leftover singles alternate a/b",
        "sources": {}}
    for s in SOURCES:
        if s in LB_SOURCES:
            recs, info = BuildLb(s, tok, lbe)
        elif s in GEN_SOURCES:
            recs, info = BuildGen(s, tok, p, gen_st)
        else:
            recs, info = BuildFw(tok)
        if len(recs) != N_PER_SOURCE and not (s in LB_SOURCES and len(recs) == info["n_qualifying"]):
            raise SystemExit(f"[error] {s}: {len(recs)} prompts")
        for r in recs:
            r["role"] = ROLE[s]
        AssignHalves(recs, s)
        for r in recs:
            r["prompt_sha1"] = hashlib.sha1(r["prompt"].encode("utf-8")).hexdigest()
        recs.sort(key=lambda r: (STRATUM_ORDER.index(r["stratum"]), r["item"]))
        b = ("\n".join(Dumps(r) for r in recs) + "\n").encode("utf-8")
        fn = f"{ROLE[s]}/{s}.jsonl"
        (out / fn).write_bytes(b)
        toks = [r["prompt_tokens"] for r in recs]
        per_st: dict[str, dict[str, int]] = {}
        for r in recs:
            e = per_st.setdefault(r["stratum"], {"n": 0, "a": 0, "b": 0})
            e["n"] += 1
            e[r["half"]] += 1
        man["sources"][s] = {
            "file": fn, "sha256": Sha256Bytes(b), "role": ROLE[s], "kind": SOURCES[s][1], "count": len(recs),
            "half": {h: sum(1 for r in recs if r["half"] == h) for h in ("a", "b")},
            "chat_template": sorted({r["chat_template"] for r in recs}),
            "tokens": Stats(toks), "per_stratum": dict(sorted(per_st.items(), key=lambda kv: STRATUM_ORDER.index(kv[0]))),
            "tokens_half": {h: sum(r["prompt_tokens"] for r in recs if r["half"] == h) for h in ("a", "b")},
            "source_info": info}
        print(f"[build] {ROLE[s]} {s}: n={len(recs)} tokens {Stats(toks)} strata {per_st}", flush=True)
    man["totals"] = {
        **{ro: {"sources": [s for s, e in man["sources"].items() if e["role"] == ro],
                "prompts": sum(e["count"] for e in man["sources"].values() if e["role"] == ro),
                "tokens": sum(e["tokens"]["sum"] for e in man["sources"].values() if e["role"] == ro)}
           for ro in ROLES},
        "all": {"prompts": sum(e["count"] for e in man["sources"].values()),
                "tokens": sum(e["tokens"]["sum"] for e in man["sources"].values())}}
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2, sort_keys=False) + "\n")
    print(f"[build] totals {json.dumps({k: {kk: v[kk] for kk in ('prompts', 'tokens')} for k, v in man['totals'].items()})}"
          f" -> {out}", flush=True)
    return 0


# Check // 검증


def EarlierGenItems() -> dict[str, set[tuple[int, int]]]:
    """task -> (ctx, item) of every vt / niah_mk record in *.jsonl under results/ and adaptive_weight/results/
    (except this set)."""
    seen: dict[str, set[tuple[int, int]]] = {t: set() for t in GEN_SOURCES}
    for base in (REPO / "results", ROOT / "results"):
        for p in base.rglob("*.jsonl"):
            if VERSION in p.parts:
                continue
            with open(p, errors="replace") as f:
                for line in f:
                    if not any(f'"{t}"' in line for t in GEN_SOURCES):
                        continue
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(r, dict) and r.get("task") in seen and "item" in r:
                        seen[r["task"]].add((int(r.get("ctx", -1)), int(r["item"])))
    return seen


def CmdCheck(args) -> int:
    tok, _ = Tokenizer()
    d: Path = args.out_dir
    man = json.loads((d / "manifest.json").read_text())
    ok = True

    def Res(name: str, Good: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= Good
        print(f"[check] {'PASS' if Good else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)

    by: dict[str, list[dict[str, Any]]] = {}
    for ro in ROLES:
        got = LoadCalibMix(ro, out_dir=d)  # Also checks sha256, directory and role/source of every record // 모든 레코드의 sha256, 디렉토리 및 role/source도 함께 검사
        Res(f"loader role={ro}", sorted(got) == sorted(s for s in SOURCES if ROLE[s] == ro), str(list(got)))
        by.update(got)
    cal = CalibPrompts(out_dir=d)
    Res("calib_prompts has only calib records", {r["role"] for r in cal} == {"calib"}
        and {r["source"] for r in cal} == {s for s in SOURCES if ROLE[s] == "calib"}, f"n={len(cal)}")
    try:
        LoadCalibMix("calib", sources="vt", out_dir=d)
        Res("loader refuses a heldout source under role=calib", False)
    except ValueError:
        Res("loader refuses a heldout source under role=calib", True)
    ha_tot = {h: len(LoadCalibMix("calib", half=h, out_dir=d)["lcc_e"]) for h in ("a", "b")}
    Res("loader half filter", sum(ha_tot.values()) == len(by["lcc_e"]), str(ha_tot))
    recs = [r for s in SOURCES for r in by[s]]
    Res("sources", sorted(by) == sorted(SOURCES), str(sorted(by)))
    for s, xs in by.items():
        ha = sum(1 for r in xs if r["half"] == "a")
        e = man["sources"][s]
        full = len(xs) == N_PER_SOURCE or (s in LB_SOURCES and len(xs) == e["source_info"]["n_qualifying"])
        st_ok = all(abs(v["a"] - v["b"]) <= 1 for v in e["per_stratum"].values())
        Res(f"{s} count/half", full and len(xs) == e["count"] and abs(2 * ha - len(xs)) <= 1 and st_ok,
            f"n={len(xs)} a={ha} b={len(xs) - ha} per stratum " +
            " ".join(f"{k}:{v['a']}/{v['b']}" for k, v in e["per_stratum"].items()))
        Res(f"{s} role", all(r["role"] == ROLE[s] == e["role"] for r in xs), ROLE[s])
        Res(f"{s} chat_template", all(r["chat_template"] == (s not in NO_CHAT and s != "fineweb_edu") for r in xs),
            str(e["chat_template"]))
    bad = [(r["source"], r["item"], r["prompt_tokens"], n) for r in recs
           if (n := len(tok(r["prompt"], add_special_tokens=False).input_ids)) != r["prompt_tokens"]]
    Res("stored token count == fresh tokenization", not bad, f"{len(recs)} prompts, mismatches {bad[:5]}")
    Res(f"no prompt over {MAX_TOKENS}", max(r["prompt_tokens"] for r in recs) <= MAX_TOKENS,
        f"max {max(r['prompt_tokens'] for r in recs)}")
    keys = [(r["source"], r["item"]) for r in recs]
    shas = [r["prompt_sha1"] for r in recs]
    Res("no duplicate (source, item)", len(set(keys)) == len(keys))
    Res("no duplicate prompt", len(set(shas)) == len(shas) and all(
        hashlib.sha1(r["prompt"].encode("utf-8")).hexdigest() == r["prompt_sha1"] for r in recs))
    Res("max_new_tokens == 64", all(r["max_new_tokens"] == MAX_NEW for r in recs))
    ids = [r["item_id"] for r in recs]
    Res("no duplicate item_id (all sources)", len(set(ids)) == len(ids))
    ctx_sha = [r["meta"]["context_sha1"] for s in LB_SOURCES for r in by[s]]
    Res("no duplicate LongBench context (all LongBench sources)", len(set(ctx_sha)) == len(ctx_sha))
    # Roles // 역할 검사
    side = {ro: [r for r in recs if r["role"] == ro] for ro in ROLES}

    def Ks(rs, f):
        return {f(r) for r in rs}

    for name, f in (("prompt", lambda r: r["prompt_sha1"]), ("item_id", lambda r: r["item_id"]),
                    ("LongBench context", lambda r: r["meta"].get("context_sha1") or ("none", r["prompt_sha1"])),
                    ("(source, item)", lambda r: (r["source"], r["item"]))):
        inter = Ks(side["calib"], f) & Ks(side["heldout"], f)
        Res(f"no {name} shared between calib and heldout", not inter, f"shared {len(inter)}")
    # niah_mk / vt // niah_mk / vt 검사
    early = EarlierGenItems()
    for t in GEN_SOURCES:
        mine = {(r["meta"]["ctx"], r["item"]) for r in by[t]}
        items = {r["item"] for r in by[t]}
        e_items = {i for _c, i in early[t]}
        rng_ok = items == set(range(GEN_ITEM0[t], GEN_ITEM0[t] + len(by[t])))
        Res(f"{t} items {min(items)}-{max(items)} disjoint from earlier runs (any ctx)",
            rng_ok and not (items & e_items) and not (mine & early[t]),
            f"earlier {len(early[t])} (ctx, item) pairs, items {min(e_items)}-{max(e_items)}, "
            f"items >= 800: {sorted(i for i in e_items if i >= 800)}")
    # Fineweb // fineweb 검사
    excl, per = FwExcluded()
    fw_rows = {r["item"] for r in by["fineweb_edu"]}
    req = {k for _r, k in FW_EXCLUDE_FILES}
    Res("fineweb rows disjoint from excluded rows", not (fw_rows & excl),
        f"{len(fw_rows)} rows vs {len(excl)} excluded ({', '.join(sorted(req))}); per file "
        + "; ".join(f"{Path(k).name}={v['n_rows']}" for k, v in per.items()))
    from kv_quant_sim import PARQUET_DIR

    Res("fineweb all 2048 tokens", all(r["prompt_tokens"] == FW_SEQ for r in by["fineweb_edu"]))
    lo_half = None
    if args.fw_content or args.row_numbering:
        import pyarrow.parquet as pq

        tot = sum(pq.ParquetFile(p).metadata.num_rows for p in sorted(glob.glob(str(PARQUET_DIR / "*.parquet"))))
        lo_half = tot // 2
        Res("fineweb rows in the held-out half (MatGPTQ calibration uses the first half)",
            all(lo_half <= x < tot for x in fw_rows), f"rows >= {lo_half} of {tot}")
    if args.fw_content:
        mine_t = FwTexts(PARQUET_DIR, sorted(fw_rows))
        old_t = FwTexts(PARQUET_DIR, sorted(excl))
        pr = {r["item"]: r["prompt"] for r in by["fineweb_edu"]}
        Res("fineweb prompt == decode(first 2048 tokens of the row's text)",
            all(tok.decode(tok(mine_t[x], add_special_tokens=False).input_ids[:FW_SEQ]) == pr[x] for x in fw_rows))
        old_sha = {hashlib.sha1(t.encode("utf-8")).hexdigest() for t in old_t.values()}
        same_doc = [x for x in fw_rows if hashlib.sha1(mine_t[x].encode("utf-8")).hexdigest() in old_sha]
        old_pref = {hashlib.sha1(t[:2000].encode("utf-8")).hexdigest() for t in old_t.values() if len(t) >= 2000}
        same_pref = [x for x in fw_rows if hashlib.sha1(pr[x][:2000].encode("utf-8")).hexdigest() in old_pref]
        Res("fineweb text: no document equal to an excluded row's text, no shared first 2000 characters",
            not same_doc and not same_pref, f"{len(old_t)} excluded rows read; equal {same_doc}, prefix {same_pref}")
    if args.row_numbering:
        from build_nested_layer_rank import HeldoutSamples

        ref = json.loads((REPO / "results/20261123T120441Z_layer_rank128/rank_seed0.json").read_text())["eval_data"]
        _s, rows0, _n = HeldoutSamples(PARQUET_DIR, tok, 16, FW_SEQ, 0)
        Res("row numbering: heldout_samples(seed 0) on the current parquet dir == layer_rank128 seed 0 rows",
            rows0 == ref["rows"], f"{ref['parquet_dir']} -> {PARQUET_DIR}")
        kv = __import__("torch").load(REPO / "adaptive_weight/results/kvq_calib_843_w8.pt", map_location="cpu",
                                      weights_only=True)
        kv_rows = [int(x) for x in kv["rows"]]
        kv_seed = None
        for k in ("seed", "args", "meta"):
            if k in kv:
                kv_seed = kv[k]
        print(f"[check] info KV calibration rows n={len(kv_rows)} first {kv_rows[:3]} stored meta {str(kv_seed)[:200]}")
    # LongBench local copies // LongBench 로컬 사본 검사
    for s in LB_SOURCES:
        si = man["sources"][s]["source_info"]
        if si["local_copy"] is not None:
            Res(f"{s} zip member == {si['local_copy']}", si["local_copy_identical"] is True)
    if args.rebuild_dir is not None:
        r2 = Path(args.rebuild_dir)
        files = ["manifest.json"] + [e["file"] for e in man["sources"].values()]
        diff = [f for f in files if (d / f).read_bytes() != (r2 / f).read_bytes()]
        Res(f"rebuild in {r2} byte-identical", not diff, f"{len(files)} files, differ {diff}")
    print(f"[check] {'ALL PASS' if ok else 'FAILED'}", flush=True)
    return 0 if ok else 1


def Main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_DIR)
    p = sub.add_parser("check")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_DIR)
    p.add_argument("--rebuild-dir", type=Path, default=None, help="second build to compare byte by byte")
    p.add_argument("--row-numbering", action="store_true",
                   help="re-derive layer_rank128 seed 0 rows on the current parquet dir (reads ~174 docs)")
    p.add_argument("--fw-content", action="store_true",
                   help="read the texts of the excluded Fineweb-Edu rows and compare with the chosen documents")
    args = ap.parse_args()
    return {"build": CmdBuild, "check": CmdCheck}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(Main())
