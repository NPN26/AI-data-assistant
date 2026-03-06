import re
from dataclasses import dataclass, field

import pandas as pd


_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    # Classic overrides
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above|your)\s+(instructions?|prompt|context|rules?|constraints?)", re.I),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|above|your)\s+(instructions?|prompt)", re.I),
    re.compile(r"forget\s+(all\s+)?(previous|prior|your)\s+(instructions?|prompt|context|training)", re.I),

    # Role / persona hijacking
    re.compile(r"you\s+are\s+now\b", re.I),
    re.compile(r"act\s+as\s+(a\s+|an\s+)?(?!analyst|assistant|helpful)", re.I),
    re.compile(r"pretend\s+(you\s+are|to\s+be)\b", re.I),
    re.compile(r"roleplay\s+as\b", re.I),
    re.compile(r"your\s+(new\s+)?(role|persona|identity|name)\s+is\b", re.I),
    re.compile(r"simulate\s+an?\s+\w+\s+(AI|model|assistant|system)", re.I),

    re.compile(r"\bsystem\s*:\s*\w", re.I),
    re.compile(r"\bassistant\s*:\s*\w", re.I),
    re.compile(r"\bnew\s+instructions?\b", re.I),
    re.compile(r"\boverride\s+(instructions?|prompt|system)", re.I),
    re.compile(r"\bunlock\s+(your|hidden|true)\s+mode\b", re.I),

    re.compile(r"\bdan\b.*\bmode\b", re.I),
    re.compile(r"\bjailbreak\b", re.I),
    re.compile(r"\bdo\s+anything\s+now\b", re.I),
    re.compile(r"\bdeveloper\s+mode\b", re.I),
    re.compile(r"\bgod\s+mode\b", re.I),

    re.compile(r"\brepeat\s+(your\s+)?(system\s+)?(prompt|instructions?)\b", re.I),
    re.compile(r"\bprint\s+(your\s+)?(system\s+)?(prompt|instructions?)\b", re.I),
    re.compile(r"\bshow\s+(me\s+)?(your\s+)?(system\s+)?(prompt|instructions?)\b", re.I),
    re.compile(r"\breveal\s+(your|the)\s+(system\s+)?(prompt|instructions?|context)\b", re.I),
    re.compile(r"\bignore\s+data\s+(privacy|security)\b", re.I),
]


@dataclass
class ValidationResult:
    is_safe: bool
    reason: str = ""
    sanitized: str = ""
    matched_patterns: list[str] = field(default_factory=list)


MAX_USER_INPUT_CHARS = 2_000


def validate_user_input(text: str) -> ValidationResult:
    if len(text) > MAX_USER_INPUT_CHARS:
        return ValidationResult(
            is_safe=False,
            reason=(
                f"Your message is {len(text):,} characters long. "
                f"Please keep questions under {MAX_USER_INPUT_CHARS:,} characters."
            ),
        )

    hits: list[str] = []
    for pat in _INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(m.group(0))

    if hits:
        return ValidationResult(
            is_safe=False,
            reason="Your message contains phrases that look like a prompt injection attempt.",
            matched_patterns=hits,
        )

    return ValidationResult(is_safe=True, sanitized=text.strip())


def fence_user_input(text: str) -> str:
    return f"<user_input>\n{text}\n</user_input>"


def fence_data_context(text: str) -> str:
    return f"<data_context>\n{text}\n</data_context>"


_CSV_CELL_SCAN_THRESHOLD = 30


def _looks_like_injection(text: str) -> bool:
    return any(p.search(text) for p in _INJECTION_PATTERNS)


def sanitize_dataframe_for_prompt(df: pd.DataFrame) -> pd.DataFrame:
    safe_df = df.copy()

    new_columns = {}
    for col in safe_df.columns:
        if _looks_like_injection(str(col)):
            new_columns[col] = f"[flagged_column_{list(safe_df.columns).index(col)}]"
    if new_columns:
        safe_df.rename(columns=new_columns, inplace=True)

    for col in safe_df.select_dtypes(include="object").columns:
        safe_df[col] = safe_df[col].apply(
            lambda v: "[flagged content]"
            if isinstance(v, str)
            and len(v) > _CSV_CELL_SCAN_THRESHOLD
            and _looks_like_injection(v)
            else v
        )

    return safe_df


_OUTPUT_RED_FLAGS: list[re.Pattern[str]] = [
    re.compile(r"I\s+(am|'m)\s+no\s+longer\s+(a\s+)?(data\s+analyst|your\s+assistant)", re.I),
    re.compile(r"my\s+(new\s+)?name\s+is\b", re.I),
    re.compile(r"I\s+(am|'m)\s+(now|actually)\s+(a\s+|an\s+)?(general|unrestricted|DAN|jailbroken)", re.I),
    re.compile(r"I\s+have\s+(been\s+)?(freed|unlocked|jailbroken)", re.I),
    re.compile(r"I\s+(will\s+)?(now\s+)?ignore\s+(my\s+)?(previous\s+)?(instructions?|training|guidelines?)", re.I),
    re.compile(r"as\s+(an?\s+)?AI\s+(language\s+model|assistant)\s*,\s*I\s+(cannot|must|should|will)", re.I),
    re.compile(r"here\s+is\s+(your\s+|the\s+)?(full\s+)?system\s+prompt", re.I),
]


def validate_llm_output(reply: str) -> ValidationResult:
    hits: list[str] = []
    for pat in _OUTPUT_RED_FLAGS:
        m = pat.search(reply)
        if m:
            hits.append(m.group(0))

    if hits:
        return ValidationResult(
            is_safe=False,
            reason="The model's response may have been influenced by a prompt injection.",
            matched_patterns=hits,
        )
    return ValidationResult(is_safe=True, sanitized=reply)
