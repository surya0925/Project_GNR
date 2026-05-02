"""
final_image_to_ans.py
─────────────────────
VQA pipeline for map images using Qwen2.5-VL.

Public API
----------
    QwenVLPipeline        – load once, call .generate() many times
    predict_image_question – thin wrapper around pipeline.generate()
    run_inference          – full 3-phase loop: reads test.csv, writes submission.csv
"""

from __future__ import annotations

import os
import re
import sys
import pandas as pd
from difflib import SequenceMatcher
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info


# ── Model ─────────────────────────────────────────────────────────────────────

MODEL_ID_DEFAULT = "Qwen/Qwen2.5-VL-7B-Instruct"


class QwenVLPipeline:
    """Load once, call generate many times with (image_path, question)."""

    def __init__(
        self,
        model_id: str = MODEL_ID_DEFAULT,
        torch_dtype: str | torch.dtype = "auto",
        attn_implementation: str | None = None,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for this pipeline.")

        self.device = torch.device("cuda:0")

        if torch_dtype == "auto":
            resolved_dtype = (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            )
        elif isinstance(torch_dtype, torch.dtype):
            resolved_dtype = torch_dtype
        else:
            resolved_dtype = getattr(torch, str(torch_dtype))

        kwargs: dict[str, Any] = {
            "torch_dtype": resolved_dtype,
            "device_map": {"": 0},
        }
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation

        print(f"Loading model from: {model_id}")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, **kwargs
        )
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model_id = model_id
        self.autocast_dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
        print("Model ready.")

    @torch.inference_mode()
    def generate(
        self,
        image_path: str,
        question: str,
        max_new_tokens: int = 192,
    ) -> str:
        if not question or not str(question).strip():
            raise ValueError("question must be non-empty text")

        abs_path = os.path.abspath(image_path)
        if not os.path.isfile(abs_path):
            raise FileNotFoundError(f"image not found: {abs_path}")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": f"file://{abs_path}"},
                    {"type": "text", "text": question.strip()},
                ],
            }
        ]

        chat_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[chat_text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = {
            k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
            for k, v in inputs.items()
        }

        with torch.autocast(device_type="cuda", dtype=self.autocast_dtype):
            gen_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        trimmed = [out[len(inp):] for inp, out in zip(inputs["input_ids"], gen_ids)]
        return self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]


def predict_image_question(
    pipeline: QwenVLPipeline,
    image_path: str,
    question: str,
    max_new_tokens: int = 296,
) -> str:
    return pipeline.generate(image_path, question, max_new_tokens=max_new_tokens)


# ── Matching helpers ───────────────────────────────────────────────────────────

_STOPWORDS = {
    "area", "region", "zone", "zones", "the", "and", "of", "in", "a", "an",
    "near", "from", "with", "along", "roads", "road", "lake", "lines", "line",
    "blocks", "block", "large", "dense", "rural", "urban", "north", "south",
    "east", "west", "center", "central", "only", "none", "above",
}


def strip_question(q: str) -> str:
    q = str(q).strip()
    q = re.sub(r"^\s*ques[_\-\s]*\d+\s*,\s*", "", q, flags=re.IGNORECASE)
    return q.strip()


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def _expand_option(opt: str) -> list:
    parts = re.split(r"[/,&]", opt)
    return [_norm(p) for p in parts if _norm(p)]


def _significant_words(text: str) -> set:
    return {w for w in _norm(text).split() if w not in _STOPWORDS and len(w) >= 3}


def _is_noise(answer: str) -> bool:
    low = answer.lower().strip()
    noise_phrases = (
        "i don", "i can", "not sure", "cannot", "unclear",
        "i'm not", "i am not", "no clear", "unable", "don't know",
    )
    if any(p in low for p in noise_phrases):
        return True
    return False


def pick_option(answer: str, options: list, threshold: float = 0.72) -> int:
    """
    Returns 1-based index (1..4) when confident, else 5.
    Four matching tiers (first hit wins):
      1. Full normalised containment (either direction)
      2. Expanded-part containment — guarded by significant-word check
      3. Significant-word Jaccard overlap
      4. Fuzzy SequenceMatcher as final tiebreak
    """
    if _is_noise(answer):
        return 5

    ans = _norm(answer)
    ans_sig = _significant_words(answer)

    # Tier 1
    for i, opt in enumerate(options, start=1):
        opt_n = _norm(opt)
        if opt_n and (opt_n in ans or ans in opt_n):
            return i

    # Tier 2
    for i, opt in enumerate(options, start=1):
        for part in _expand_option(opt):
            part_sig = _significant_words(part)
            if len(part) >= 4 and part in ans and part_sig:
                return i
        for part in _expand_option(opt):
            part_words = set(part.split())
            part_sig = part_words - _STOPWORDS
            if part_sig and part_sig.issubset(ans_sig) and len(part_sig) >= 2:
                return i

    # Tier 3
    best_i, best_overlap = -1, 0.0
    for i, opt in enumerate(options, start=1):
        opt_sig = _significant_words(opt)
        if not opt_sig:
            continue
        overlap = len(ans_sig & opt_sig) / len(ans_sig | opt_sig)
        if overlap > best_overlap:
            best_i, best_overlap = i, overlap
    if best_overlap >= 0.45:
        return best_i

    # Tier 4
    best_i, best_score = -1, -1.0
    for i, opt in enumerate(options, start=1):
        scores = [SequenceMatcher(None, ans, _norm(opt)).ratio()]
        for part in _expand_option(opt):
            scores.append(SequenceMatcher(None, ans, part).ratio())
        score = max(scores)
        if score > best_score:
            best_i, best_score = i, score

    return best_i if best_score >= threshold else 5


def extract_digit(text: str) -> int:
    """
    Robust digit extraction for phase-3 responses.
    Always returns 1–5; falls back to 5.
    """
    t = text.strip()
    m = re.search(
        r"(?:option|answer|choice|select|number)[^\d]*([1-5])", t, re.IGNORECASE
    )
    if m:
        return int(m.group(1))
    m = re.search(r"(?<!\d)([1-5])(?!\d)", t)
    if m:
        return int(m.group(1))
    return 5


# ── Phase prompts ──────────────────────────────────────────────────────────────

_CTX_PROMPT = (
    "Describe this map image as a spatial reference. List: all named places, "
    "landmarks, roads, and zones you can identify with their compass positions "
    "(north/south/east/west/center/northeast etc). Also describe visual patterns: "
    "road density, land use, water bodies, industrial vs residential textures. "
    "Be concise, factual, and spatial. Only describe what is clearly visible."
)


def phase1_prompt(question: str) -> str:
    return (
        f"{question}\n\n"
        "Answer with a specific place name, direction, or feature — "
        "one short phrase only. No explanation."
    )


def phase2_prompt(question: str, image_context: str) -> str:
    return (
        "Map description:\n"
        f"{image_context}\n\n"
        "---\n"
        f"Question: {question}\n\n"
        "Using the map description and the image, give your single best answer. "
        "One short phrase — place name, direction, or visual feature. No explanation."
    )


def phase3_prompt(question: str, image_context: str, options: list) -> str:
    opt_lines = "\n".join(f"{i}. {opt}" for i, opt in enumerate(options, start=1))
    return (
        "Map description:\n"
        f"{image_context}\n\n"
        "---\n"
        f"Question: {question}\n\n"
        "Options:\n"
        f"{opt_lines}\n"
        "5. None of the above / not sure\n\n"
        "Instructions:\n"
        "- Study the map image and the description carefully.\n"
        "- Choose the option number (1-4) that best answers the question.\n"
        "- Only choose 1-4 if you are confident. Choose 5 if you are unsure — "
        "a wrong answer is penalised, skipping is not.\n"
        "- Reply with ONLY the digit: 1, 2, 3, 4, or 5. Nothing else."
    )


# ── Main inference loop ────────────────────────────────────────────────────────

def run_inference(
    pipe: QwenVLPipeline,
    image_path: str,
    test_csv_path: str,
    out_csv_path: str,
) -> pd.DataFrame:
    """
    Full 3-phase VQA loop.

    Parameters
    ----------
    pipe          : loaded QwenVLPipeline
    image_path    : path to the stitched map image
    test_csv_path : path to test.csv (must have columns: id, question, option_1..4)
    out_csv_path  : where to save submission.csv

    Returns
    -------
    DataFrame with columns [id, question_num, option, phase, raw_answer]
    """
    # ── Generate image context once ───────────────────────────────────────────
    print("Generating image context… (once per run)")
    image_context = predict_image_question(
        pipe, image_path, _CTX_PROMPT, max_new_tokens=600
    )
    print(f"Context ready ({len(image_context)} chars).")

    test_df = pd.read_csv(test_csv_path)
    rows = []

    total = len(test_df)
    for idx, r in test_df.iterrows():
        q = strip_question(r["question"])
        options = [
            str(r["option_1"]),
            str(r["option_2"]),
            str(r["option_3"]),
            str(r["option_4"]),
        ]
        print(f"[{idx + 1}/{total}] {r['id']}  Q: {q[:60]}…")

        # Phase 1 — open-ended, short cap
        ans1 = predict_image_question(
            pipe, image_path, phase1_prompt(q), max_new_tokens=60
        )
        opt_idx = pick_option(ans1, options)
        print(f"  phase1 → {ans1!r}  pick={opt_idx}")

        if opt_idx != 5:
            rows.append({
                "id": r["id"], "question_num": r["id"],
                "option": opt_idx, "phase": 1, "raw_answer": ans1,
            })
            continue

        # Phase 2 — grounded phrase with context
        ans2 = predict_image_question(
            pipe, image_path, phase2_prompt(q, image_context), max_new_tokens=80
        )
        opt_idx = pick_option(ans2, options)
        print(f"  phase2 → {ans2!r}  pick={opt_idx}")

        if opt_idx != 5:
            rows.append({
                "id": r["id"], "question_num": r["id"],
                "option": opt_idx, "phase": 2, "raw_answer": ans2,
            })
            continue

        # Phase 3 — options shown, model picks digit
        ans3 = predict_image_question(
            pipe, image_path, phase3_prompt(q, image_context, options),
            max_new_tokens=10,
        )
        opt_idx = extract_digit(ans3)
        print(f"  phase3 → {ans3!r}  pick={opt_idx}")

        rows.append({
            "id": r["id"], "question_num": r["id"],
            "option": opt_idx, "phase": 3, "raw_answer": ans3,
        })

    sub_df = pd.DataFrame(rows, columns=["id", "question_num", "option", "phase", "raw_answer"])
    sub_df[["id", "question_num", "option"]].to_csv(out_csv_path, index=False)

    print(sub_df[["id", "option", "phase"]].to_string())
    print(f"\nPhase breakdown:\n{sub_df['phase'].value_counts().sort_index()}")
    print(f"\nSaved: {out_csv_path}")
    return sub_df