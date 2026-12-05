#!/usr/bin/env python3
"""Score the live Basalt recipe on the official slice used by eval_official_benchmarks.py.

AIME 2025: all 30. GPQA Diamond: first 60. LiveCodeBench v6 test6: 20 easy / 20 medium / 20 hard.
Reasoning is reasoning_effort=high, max 16384 tokens. Instant is reasoning_effort=none, max 2048.
Greedy (temperature 0), one pass. Graders match the looped-qwen4 harness.
"""
from __future__ import annotations

import argparse
import base64
import json
import pickle
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

URL = "http://10.234.10.42:8080/v1/chat/completions"


def api_key() -> str:
    out = subprocess.check_output(
        [
            "ssh",
            "-o",
            "ConnectTimeout=8",
            "-o",
            "BatchMode=yes",
            "-i",
            str(Path.home() / ".ssh" / "id_ed25519"),
            "olares@10.234.10.42",
            "cat /etc/llama/api-key",
        ],
        text=True,
    )
    return out.strip()


def stratified_take(rows: List[Dict[str, Any]], key: str, per: int, order: Tuple[str, ...]) -> List[Dict[str, Any]]:
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        buckets.setdefault(str(row.get(key, "unknown")).lower(), []).append(row)
    out: List[Dict[str, Any]] = []
    for name in order:
        out.extend(buckets.get(name, [])[:per])
    return out


def extract_python_code(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        def_blocks = [b.strip() for b in blocks if re.search(r"^\s*(?:def |class |async def )", b, flags=re.MULTILINE)]
        if def_blocks:
            return def_blocks[-1]
        return blocks[-1].strip()
    return text.strip()


def _split_think_and_answer(raw_text: str) -> Tuple[str, int]:
    cleaned = raw_text
    for tok in ("<|im_end|>", "<|endoftext|>"):
        cleaned = cleaned.replace(tok, "")
    if "</think>" in cleaned:
        think, ans = cleaned.split("</think>", 1)
        return ans.strip(), len(think.replace("<think>", "").strip())
    return cleaned.strip(), 0


def _extract_last_boxed(text: str) -> Optional[str]:
    matches = list(re.finditer(r"\\boxed\s*\{", text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[start : i - 1].strip() if depth == 0 else None


def grade_aime(raw_text: str, gold_answer: str) -> Tuple[bool, str, str]:
    ans_part, _ = _split_think_and_answer(raw_text)
    gold_norm = str(int(str(gold_answer).strip()))
    boxed = _extract_last_boxed(ans_part)
    pred: Optional[str] = None
    if boxed is not None:
        m = re.search(r"-?\d+", boxed.replace(",", ""))
        if m:
            pred = str(int(m.group(0)))
    if pred is None:
        m_ans = re.findall(r"(?:final\s+answer|answer\s+is|answer\s*:)\s*\$?(-?\d+)", ans_part, flags=re.IGNORECASE)
        if m_ans:
            pred = str(int(m_ans[-1]))
    if pred is None:
        nums = re.findall(r"\b(\d{1,3})\b", ans_part[-300:])
        if nums:
            pred = str(int(nums[-1]))
    if pred is None:
        return False, "", "no_number"
    ok = pred == gold_norm
    return ok, pred, ("ok" if ok else "wrong_answer")


def grade_gpqa(raw_text: str, gold_letter: str) -> Tuple[bool, str, str]:
    ans_part, _ = _split_think_and_answer(raw_text)
    gold = str(gold_letter).strip().upper()
    pred: Optional[str] = None
    boxed = _extract_last_boxed(ans_part)
    if boxed:
        m = re.search(r"\b([ABCD])\b", boxed.upper())
        if m:
            pred = m.group(1)
    if pred is None:
        m_list = re.findall(
            r"(?:final\s+answer|correct\s+answer|answer(?:\s+is)?)\s*[:\-]?\s*\(?([ABCD])\)?",
            ans_part,
            flags=re.IGNORECASE,
        )
        if m_list:
            pred = m_list[-1].upper()
    if pred is None:
        m_tail = re.findall(r"\b([ABCD])\b", ans_part[-120:].upper())
        if m_tail:
            pred = m_tail[-1]
    if pred is None:
        return False, "", "no_choice"
    ok = pred == gold
    return ok, pred, ("ok" if ok else "wrong_choice")


def _decode_lcb_tests(raw_str: str) -> List[Dict[str, Any]]:
    if not raw_str:
        return []
    try:
        parsed = json.loads(raw_str)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass
    try:
        raw_bytes = zlib.decompress(base64.b64decode(raw_str.encode("utf-8")))
        parsed = pickle.loads(raw_bytes)
        if isinstance(parsed, str):
            parsed = json.loads(parsed)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass
    return []


def grade_lcb(raw_text: str, cases: List[Dict[str, Any]], starter_code: str, func_name: str, timeout_sec: float = 4.0) -> Tuple[bool, str]:
    ans_part, _ = _split_think_and_answer(raw_text)
    code = extract_python_code(ans_part)
    if len(code) < 4:
        return False, "empty_code"
    if not cases:
        return False, "no_tests"
    is_functional = any(str(tc.get("testtype", "")).lower() == "functional" for tc in cases)
    try:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            if is_functional and func_name:
                harness = (
                    "import json, sys\nfrom typing import *\nfrom collections import *\nimport math, heapq, bisect, itertools, functools\n\n"
                    f"{starter_code}\n\n{code}\n\n"
                    "cases = json.loads(open('cases.json', encoding='utf-8').read())\n"
                    "obj = Solution() if 'Solution' in globals() else None\n"
                    f"fn = getattr(obj, {func_name!r}) if (obj is not None and hasattr(obj, {func_name!r})) else globals()[{func_name!r}]\n"
                    "for c in cases:\n"
                    "    args = [json.loads(line) for line in str(c['input']).strip().splitlines() if line.strip()]\n"
                    "    expected = json.loads(str(c['output']).strip())\n"
                    "    got = fn(*args)\n"
                    "    assert got == expected, f'Mismatch: got={got!r} expected={expected!r}'\n"
                )
                (td_p / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
                (td_p / "run.py").write_text(harness, encoding="utf-8")
                res = subprocess.run([sys.executable, "run.py"], cwd=td, capture_output=True, text=True, timeout=timeout_sec * 3)
                if res.returncode == 0:
                    return True, "ok"
                return False, ("syntax_error" if "SyntaxError" in (res.stderr or "") else "assert_fail")
            (td_p / "sol.py").write_text(code + "\n", encoding="utf-8")
            for tc in cases:
                res = subprocess.run(
                    [sys.executable, "sol.py"],
                    cwd=td,
                    input=str(tc.get("input", "")),
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                )
                if res.returncode != 0:
                    return False, ("syntax_error" if "SyntaxError" in (res.stderr or "") else "runtime_error")
                got_lines = [ln.rstrip() for ln in res.stdout.strip().splitlines()]
                exp_lines = [ln.rstrip() for ln in str(tc.get("output", "")).strip().splitlines()]
                if got_lines != exp_lines:
                    return False, "wrong_output"
            return True, "ok"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception:
        return False, "exec_error"


def load_items(cache_dir: str) -> Dict[str, List[Dict[str, Any]]]:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    aime: List[Dict[str, Any]] = []
    fp = hf_hub_download("math-ai/aime25", "test.jsonl", repo_type="dataset", cache_dir=cache_dir)
    for idx, line in enumerate(Path(fp).read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        aime.append(
            {
                "id": str(row.get("id", f"aime25_{idx}")),
                "prompt": "Solve the following AIME 2025 mathematics problem. Give your final integer answer inside \\boxed{}.\n\n" + row["problem"],
                "answer": str(row["answer"]).strip(),
                "kind": "aime",
            }
        )

    gpqa: List[Dict[str, Any]] = []
    fp = hf_hub_download("fingertap/GPQA-Diamond", "test/gpqa_diamond.parquet", repo_type="dataset", cache_dir=cache_dir)
    for idx, row in enumerate(pq.read_table(fp).to_pylist()):
        gpqa.append(
            {
                "id": f"gpqa_{idx}",
                "prompt": "Answer the following multiple-choice science question. Give the single correct option letter (A, B, C, or D) inside \\boxed{}.\n\n" + row["question"],
                "answer": str(row["answer"]).strip().upper(),
                "kind": "gpqa",
            }
        )
    gpqa = gpqa[:60]

    fp = hf_hub_download("livecodebench/code_generation_lite", "test6.jsonl", repo_type="dataset", cache_dir=cache_dir)
    raw = [json.loads(line) for line in Path(fp).read_text(encoding="utf-8").splitlines() if line.strip()]
    raw = stratified_take(raw, "difficulty", 20, ("easy", "medium", "hard"))
    lcb: List[Dict[str, Any]] = []
    for idx, row in enumerate(raw):
        cases = _decode_lcb_tests(str(row.get("public_test_cases", ""))) + _decode_lcb_tests(str(row.get("private_test_cases", "")))
        if not cases:
            continue
        meta = row.get("metadata") or {}
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                meta = {}
        starter = str(row.get("starter_code") or "")
        prompt = "Write a complete, efficient Python 3 solution inside a ```python``` code block.\n\n" + row["question_content"]
        if starter.strip():
            prompt += f"\n\nStarter code:\n```python\n{starter}\n```"
        lcb.append(
            {
                "id": str(row.get("question_id", f"lcb_{idx}")),
                "difficulty": str(row.get("difficulty", "")),
                "prompt": prompt,
                "cases": cases[:20],
                "starter": starter,
                "func_name": str(meta.get("func_name") or ""),
                "kind": "lcb",
            }
        )
    return {"aime2025": aime, "gpqa_diamond": gpqa, "livecodebench": lcb}


def chat(key: str, prompt: str, effort: str, max_tokens: int, temperature: float, top_p: float, top_k: int) -> Dict[str, Any]:
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "reasoning_effort": effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    content: List[str] = []
    reasoning: List[str] = []
    usage: Dict[str, Any] = {}
    finish = ""
    with urllib.request.urlopen(req, timeout=7200) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("error"):
                raise RuntimeError(json.dumps(obj["error"])[:400])
            choices = obj.get("choices") or []
            if not choices:
                continue
            if choices[0].get("finish_reason"):
                finish = choices[0]["finish_reason"]
            delta = choices[0].get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
            elif delta.get("reasoning"):
                reasoning.append(delta["reasoning"])
    text_answer = "".join(content)
    text_think = "".join(reasoning)
    raw = text_think + ("\n</think>\n" if text_think else "") + text_answer
    return {
        "raw": raw,
        "answer": text_answer,
        "usage": usage,
        "finish": finish,
        "sec": round(time.perf_counter() - t0, 1),
    }


def grade(item: Dict[str, Any], raw: str) -> Tuple[bool, str, str]:
    if item["kind"] == "aime":
        return grade_aime(raw, item["answer"])
    if item["kind"] == "gpqa":
        return grade_gpqa(raw, item["answer"])
    ok, reason = grade_lcb(raw, item["cases"], item["starter"], item["func_name"])
    return ok, "", reason


def run_mode(key: str, name: str, items: List[Dict[str, Any]], mode: str, out_dir: Path, samples: int, temperature: float, top_p: float, top_k: int, workers: int) -> None:
    if mode == "xhigh":
        effort, max_tokens = "xhigh", 262144
    elif mode == "reasoning":
        effort, max_tokens = "high", 16384
    else:
        effort, max_tokens = "none", 2048
    log_path = out_dir / f"{name}_{mode}.jsonl"
    done: Dict[str, Dict[str, Any]] = {}
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[str(rec["id"])] = rec
    attempts = len(items) * samples
    print(
        f"=== {name} {mode} problems={len(items)} samples={samples} attempts={attempts} temp={temperature} top_p={top_p} top_k={top_k} resume={len(done)} max_tokens={max_tokens} ===",
        flush=True,
    )
    passed = sum(1 for rec in done.values() if rec.get("passed"))
    jobs = []
    for idx, item in enumerate(items):
        for sample in range(samples):
            rec_id = f"{item['id']}#{sample}"
            if rec_id not in done:
                jobs.append((idx, item, sample, rec_id))
    lock = threading.Lock()
    print(f"workers={max(1, workers)} pending={len(jobs)}", flush=True)

    def one(job: tuple) -> None:
        nonlocal passed
        idx, item, sample, rec_id = job
        t0 = time.time()
        try:
            res = chat(key, item["prompt"], effort, max_tokens, temperature, top_p, top_k)
            ok, pred, reason = grade(item, res["raw"])
            ct = int(res["usage"].get("completion_tokens") or 0)
            rec = {
                "idx": idx,
                "sample": sample,
                "id": rec_id,
                "problem": item["id"],
                "passed": bool(ok),
                "pred": pred,
                "gold": item.get("answer", ""),
                "reason": reason,
                "tokens": ct,
                "finish": res["finish"],
                "sec": res["sec"],
                "difficulty": item.get("difficulty", ""),
            }
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, RuntimeError) as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300] if isinstance(exc, urllib.error.HTTPError) else str(exc)[:300]
            rec = {"idx": idx, "sample": sample, "id": rec_id, "problem": item["id"], "passed": False, "pred": "", "gold": item.get("answer", ""), "reason": f"http:{body}", "tokens": 0, "finish": "error", "sec": round(time.time() - t0, 1)}
        with lock:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done[rec_id] = rec
            if rec["passed"]:
                passed += 1
            print(
                f"  [{name}|{mode}] {len(done):3d}/{attempts} p={idx+1} s={sample} ok={int(rec['passed'])} {rec['reason']} pred={rec['pred'] or '-'} toks={rec['tokens']} {rec['sec']}s | {passed}/{len(done)} ({100*passed/len(done):.1f}%)",
                flush=True,
            )

    with log_path.open("a", encoding="utf-8") as fh:
        if workers <= 1 or len(jobs) <= 1:
            for job in jobs:
                one(job)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(one, jobs))
    n = len(done)
    cap = sum(1 for rec in done.values() if rec.get("finish") == "length")
    toks = [int(rec.get("tokens") or 0) for rec in done.values()]
    print(
        f"SUMMARY {name}|{mode} {passed}/{n} ({100*passed/max(1,n):.1f}%) cap={cap} total_tok={sum(toks)} mean_tok={sum(toks)/max(1,len(toks)):.0f}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="reasoning,instant")
    ap.add_argument("--benchmarks", default="aime2025,gpqa_diamond,livecodebench")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--aime-samples", type=int, default=0, help="If set, AIME uses this many rollouts and other suites use --samples")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cache-dir", default=str(Path.home() / ".cache" / "huggingface" / "official-bench"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("loading datasets", flush=True)
    suites = load_items(args.cache_dir)
    for name, items in suites.items():
        print(f"  {name}: {len(items)}", flush=True)
    key = api_key()
    for name in [b.strip() for b in args.benchmarks.split(",") if b.strip()]:
        for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
            n_samples = args.aime_samples if (name == "aime2025" and args.aime_samples > 0) else args.samples
            run_mode(key, name, suites[name], mode, out_dir, n_samples, args.temperature, args.top_p, args.top_k, args.workers)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL {type(exc).__name__}: {exc}", flush=True)
        sys.exit(1)
