"""A small, inspectable rule baseline for the pilot error patterns."""

import re


VI_SPELLING = {
    "chường": "trường",
}
EN_SPELLING = {
    "chek": "check",
    "tiket": "ticket",
    "recieve": "receive",
    "grammer": "grammar",
}
VI_FUTURE_VERBS = "đến|gửi|gọi|chờ|mang|đặt|ghé|trả|đóng|đưa|nộp|học|làm|về|đi"
VI_ACTION_NOUNS = "bài|hộp|lỗi|chính tả|đáp án"
EN_SINGULAR_SUBJECTS = "my sister|the dog|the painter|our host|she|he|it"
EN_VERBS = "play|like|need|cook|go|have"


def _case_like(source: str, replacement: str) -> str:
    if source.isupper():
        return replacement.upper()
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def _replace_words(text: str, mapping: dict[str, str]) -> str:
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, mapping)) + r")\b", re.IGNORECASE)
    return pattern.sub(lambda m: _case_like(m.group(), mapping[m.group().casefold()]), text)


def _third_person(verb: str) -> str:
    lower = verb.casefold()
    if lower == "have":
        return _case_like(verb, "has")
    if lower.endswith(("s", "sh", "ch", "x", "z", "o")):
        return _case_like(verb, lower + "es")
    if lower.endswith("y") and len(lower) > 1 and lower[-2] not in "aeiou":
        return _case_like(verb, lower[:-1] + "ies")
    return _case_like(verb, lower + "s")


def correct(text: str, lang: str) -> str:
    """Apply conservative typo, duplicate-token, and selected agreement rules."""
    if lang not in {"vi", "en"}:
        raise ValueError("lang phải là 'vi' hoặc 'en'")
    output = text
    if lang == "vi":
        output = _replace_words(output, VI_SPELLING)
        output = re.sub(
            rf"\bsẻ(?=\s+(?:{VI_FUTURE_VERBS})\b)", "sẽ", output, flags=re.IGNORECASE
        )
        output = re.sub(
            rf"\bsữa(?=\s+(?:{VI_ACTION_NOUNS})\b)", "sửa", output, flags=re.IGNORECASE
        )
        output = re.sub(r"\b(vì\b.*?\bnên)\s+khiến\b", r"\1", output, flags=re.IGNORECASE)
    else:
        output = _replace_words(output, EN_SPELLING)
        output = re.sub(r"\bevery\s+days\b", "every day", output, flags=re.IGNORECASE)
        output = re.sub(r"\b(when|where|why|what|how)\s+(is|are|was|were)\s+((?:the|my|our|a|an)\s+\w+)\b",
                        r"\1 \3 \2", output, flags=re.IGNORECASE)
        embedded = re.compile(
            rf"\b(when|where|why|what|how)\s+does\s+((?:the|my|our|a|an)\s+\w+)\s+({EN_VERBS})\b",
            re.IGNORECASE,
        )
        output = embedded.sub(lambda m: f"{m.group(1)} {m.group(2)} {_third_person(m.group(3))}", output)
        agreement = re.compile(
            rf"\b({EN_SINGULAR_SUBJECTS})\s+({EN_VERBS})\b", re.IGNORECASE
        )
        output = agreement.sub(lambda m: f"{m.group(1)} {_third_person(m.group(2))}", output)
    # A repeated adjacent token is treated as an accidental duplication.
    output = re.sub(r"\b([\w]+)(\s+\1\b)", r"\1", output, flags=re.IGNORECASE)
    return output
