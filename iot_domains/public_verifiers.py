"""Deterministic verifiers for MCQA (ORANBench, IoT-RCA-Audit, MMLU-Pro) and IFEval."""

from __future__ import annotations

import json
import re
from typing import Any

from common.env_resolver import strip_thinking


def format_mcqa_prompt(item: dict[str, Any]) -> str:
    letters = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
    choices = item.get("choices") or []
    opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(choices[: len(letters)]))
    return (
        f"Question: {item['question']}\n\nOptions:\n{opts}\n\n"
        f"Respond with ONLY the single capital option letter (e.g., A)."
    )


def evaluate_mcqa_item(item: dict[str, Any], pred_text: str) -> bool:
    raw = strip_thinking(pred_text)
    m_act = re.search(r"<action>(.*?)</action>", raw, flags=re.DOTALL | re.IGNORECASE)
    if m_act:
        cleaned = m_act.group(1).strip()
    else:
        cleaned = re.sub(r"<c[123]_[a-z0-9_]+>.*?</c[123]_[a-z0-9_]+>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"<c[123]_.*$", " ", cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"</?[a-z0-9_]+>", " ", cleaned, flags=re.IGNORECASE).strip()

    cleaned_upper = cleaned.upper()
    choices = item.get("choices") or []
    ans_idx = int(item.get("answer_idx", 0))
    if not (0 <= ans_idx < len(choices)):
        return False
    gold_letter = chr(ord("A") + ans_idx)

    m = re.match(r"^\s*(?:OPTION|ANSWER|CHOICE)?\s*[:\-]?\s*([A-J])\b", cleaned_upper)
    if m:
        return m.group(1) == gold_letter
    m_tag = re.search(r"(?:OPTION|ANSWER|CHOICE)\s*(?:IS|:)?\s*\(?([A-J])\)?\b", cleaned_upper)
    if m_tag:
        return m_tag.group(1) == gold_letter
    # Match uppercase standalone option letters only (avoid matching lowercase English article 'a')
    m_any = re.search(r"\b([A-J])\b", cleaned)
    if m_any:
        return m_any.group(1) == gold_letter

    gold_txt = re.sub(r"\s+", " ", str(choices[ans_idx]).lower().strip())
    pred_low = re.sub(r"\s+", " ", cleaned.lower().strip())
    return bool(gold_txt and gold_txt in pred_low)


def _count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _count_sentences(text: str) -> int:
    return len([s.strip() for s in re.split(r"[.!?]+", text) if s.strip()])


def _count_paragraphs(text: str) -> int:
    parts = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    return max(len(parts), 1 if text.strip() else 0)


def _check_relation(count: int, relation: str, target: int) -> bool:
    rel = relation.lower().strip()
    if rel in ("at least", ">=", "greater than or equal to"):
        return count >= target
    if rel in ("at most", "<=", "less than or equal to"):
        return count <= target
    if rel in ("less than", "<"):
        return count < target
    if rel in ("more than", "greater than", ">"):
        return count > target
    return count == target


def _verify_single_ifeval_rule(inst_id: str, kw: dict[str, Any], text: str) -> bool:
    kw = {k: v for k, v in (kw or {}).items() if v is not None}
    if inst_id == "punctuation:no_comma":
        return "," not in text
    if inst_id == "length_constraints:number_words":
        return _check_relation(_count_words(text), str(kw.get("relation", "at least")), int(kw.get("num_words", 0)))
    if inst_id == "length_constraints:number_paragraphs":
        return _count_paragraphs(text) == int(kw.get("num_paragraphs", 1))
    if inst_id == "length_constraints:number_sentences":
        return _check_relation(_count_sentences(text), str(kw.get("relation", "at least")), int(kw.get("num_sentences", 1)))
    if inst_id == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
        nth = int(kw.get("nth_paragraph", 1)) - 1
        first_w = str(kw.get("first_word", "")).strip().lower()
        if nth < 0 or nth >= len(paras):
            return False
        words = re.findall(r"\b\w+\b", paras[nth].lower())
        return bool(words) and words[0] == first_w
    if inst_id == "detectable_format:number_bullet_lists":
        return len(re.findall(r"^\s*(?:[-*]|\d+[.)])\s+", text, flags=re.MULTILINE)) == int(kw.get("num_bullets", 1))
    if inst_id == "detectable_format:number_highlighted_sections":
        return len(re.findall(r"\*[^*\n]+\*", text)) >= int(kw.get("num_highlights", 1))
    if inst_id == "detectable_format:json_format":
        cand = text.strip()
        m = re.search(r"```(?:json)?\s*(.*?)```", cand, flags=re.DOTALL | re.IGNORECASE)
        if m:
            cand = m.group(1).strip()
        try:
            json.loads(cand)
            return True
        except json.JSONDecodeError:
            return False
    if inst_id == "detectable_format:title":
        return bool(re.search(r"<<[^>\n]+>>", text))
    if inst_id == "detectable_format:multiple_sections":
        spl = str(kw.get("section_splitter", "SECTION")).strip()
        return len(re.findall(re.escape(spl) + r"\s*\d+", text, flags=re.IGNORECASE)) >= int(kw.get("num_sections", 1))
    if inst_id == "detectable_format:constrained_response":
        return any(o.lower() in text.lower() for o in ("My answer is yes.", "My answer is no.", "My answer is maybe."))
    if inst_id == "detectable_content:number_placeholders":
        return len(re.findall(r"\[[^\]]+\]", text)) >= int(kw.get("num_placeholders", 1))
    if inst_id == "detectable_content:postscript":
        return str(kw.get("postscript_marker", "P.S.")).strip().lower() in text.lower()
    if inst_id == "keywords:existence":
        low = text.lower()
        return all(str(k).lower() in low for k in kw.get("keywords", []))
    if inst_id == "keywords:frequency":
        word = str(kw.get("keyword", "")).lower()
        cnt = len(re.findall(rf"\b{re.escape(word)}\b", text.lower())) if word else 0
        return _check_relation(cnt, str(kw.get("relation", "at least")), int(kw.get("frequency", 1)))
    if inst_id == "keywords:forbidden_words":
        low = text.lower()
        return all(not re.search(rf"\b{re.escape(str(w).lower())}\b", low) for w in kw.get("forbidden_words", []))
    if inst_id == "keywords:letter_frequency":
        letter = str(kw.get("letter", "a")).lower()
        return _check_relation(text.lower().count(letter), str(kw.get("let_relation", "at least")), int(kw.get("let_frequency", 1)))
    if inst_id == "change_case:english_capital":
        letters = [c for c in text if c.isalpha()]
        return bool(letters) and all(c.isupper() for c in letters)
    if inst_id == "change_case:english_lowercase":
        letters = [c for c in text if c.isalpha()]
        return bool(letters) and all(c.islower() for c in letters)
    if inst_id == "change_case:capital_word_frequency":
        caps = re.findall(r"\b[A-Z]{2,}\b", text)
        return _check_relation(len(caps), str(kw.get("capital_relation", "at least")), int(kw.get("capital_frequency", 1)))
    if inst_id == "start_and_end:end_checker":
        return text.strip().lower().endswith(str(kw.get("end_phrase", "")).strip().lower())
    if inst_id == "start_and_end:quotation":
        s = text.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'
    if inst_id == "combination:repeat_prompt":
        return text.strip().lower().startswith(str(kw.get("prompt_to_repeat", "")).strip().lower())
    if inst_id == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]
    if inst_id == "language:response_language":
        if str(kw.get("language", "en")).lower() == "en":
            return len(re.findall(r"[A-Za-z]", text)) > len(text) * 0.4
        return len(text.strip()) > 0
    return True


def verify_ifeval_item(item: dict[str, Any], response_text: str) -> dict[str, Any]:
    cleaned = strip_thinking(response_text)
    inst_ids = item.get("instruction_id_list", [])
    kw_list = item.get("kwargs", [])
    results: list[bool] = []
    for idx, iid in enumerate(inst_ids):
        kw = kw_list[idx] if idx < len(kw_list) else {}
        if isinstance(kw, str):
            try:
                kw = json.loads(kw)
            except json.JSONDecodeError:
                kw = {}
        results.append(_verify_single_ifeval_rule(str(iid), kw or {}, cleaned))
    return {"prompt_strict_pass": bool(results) and all(results), "inst_passed": sum(results), "inst_total": len(results)}
