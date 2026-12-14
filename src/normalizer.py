"""Text & pronunciation normalizer for natural Vietnamese and English TTS."""

from __future__ import annotations

import re

# Acronyms & technical terms that Vietnamese TTS often mispronounces
VI_TECH_REPLACEMENTS: list[tuple[str, str]] = [
    (r"\bCI/CD\b", "C I C D"),
    (r"\bUI/UX\b", "U I U X"),
    (r"\bR&D\b", "R và D"),
    (r"\bNoSQL\b", "No S Q L"),
    (r"\bPostgreSQL\b", "Postgres Q L"),
    (r"\bMySQL\b", "My S Q L"),
    (r"\bGraphQL\b", "Graph Q L"),
    (r"\bSQL\b", "S Q L"),
    (r"\bAPIs?\b", "A P I"),
    (r"\bgRPC\b", "G R P C"),
    (r"\bRPC\b", "R P C"),
    (r"\bLLMs?\b", "L L M"),
    (r"\bMCP\b", "M C P"),
    (r"\bRAG\b", "R A G"),
    (r"\bAI\b", "A I"),
    (r"\bML\b", "M L"),
    (r"\bNLP\b", "N L P"),
    (r"\bCPU\b", "C P U"),
    (r"\bGPU\b", "G P U"),
    (r"\bTPU\b", "T P U"),
    (r"\bSSD\b", "S S D"),
    (r"\bHDD\b", "H D D"),
    (r"\bWAL\b", "W A L"),
    (r"\bMVCC\b", "M V C C"),
    (r"\bACID\b", "A C I D"),
    (r"\bCQRS\b", "C Q R S"),
    (r"\bDDD\b", "D D D"),
    (r"\bERP\b", "E R P"),
    (r"\bOMS\b", "O M S"),
    (r"\bCRM\b", "C R M"),
    (r"\bLDV\b", "L D V"),
    (r"\bCDC\b", "C D C"),
    (r"\bSLA\b", "S L A"),
    (r"\bSLO\b", "S L O"),
    (r"\bSLI\b", "S L I"),
    (r"\bPRs?\b", "P R"),
    (r"\bRFCs?\b", "R F C"),
    (r"\bSDKs?\b", "S D K"),
    (r"\bCLI\b", "C L I"),
    (r"\bHTTPS\b", "H T T P S"),
    (r"\bHTTP\b", "H T T P"),
    (r"\bTCP/IP\b", "T C P I P"),
    (r"\bTCP\b", "T C P"),
    (r"\bUDP\b", "U D P"),
    (r"\bDNS\b", "D N S"),
    (r"\bCDN\b", "C D N"),
    (r"\bJSON\b", "J son"),
    (r"\bYAML\b", "Y A M L"),
    (r"\bHTML\b", "H T M L"),
    (r"\bCSS\b", "C S S"),
    (r"\bAWS\b", "A W S"),
    (r"\bGCP\b", "G C P"),
    (r"\bK8s\b", "Kubernetes"),
    (r"\bB2B\b", "B 2 B"),
    (r"\bB2C\b", "B 2 C"),
    (r"\bSaaS\b", "S a a S"),
    (r"\bPaaS\b", "P a a S"),
    (r"\bIaaS\b", "I a a S"),
    (r"\bABS\b", "A B S"),
    (r"\bESP\b", "E S P"),
    (r"\bDCT\b", "D C T"),
    (r"\bEV\b", "E V"),
    (r"\bPM\b", "P M"),
    (r"\bQA\b", "Q A"),
    (r"\bCTO\b", "C T O"),
    (r"\bCEO\b", "C E O"),
    (r"\bCFO\b", "C F O"),
    (r"\bROI\b", "R O I"),
    (r"\bKPI\b", "K P I"),
    (r"\bOKR\b", "O K R"),
    (r"\bMVP\b", "M V P"),
    (r"\bURL\b", "U R L"),
    (r"\bUUID\b", "U U I D"),
    (r"\bJWT\b", "J W T"),
    (r"\bOAuth\b", "O Auth"),
    (r"\bSSO\b", "S S O"),
    (r"\bB-Tree\b", "B Tree"),
    (r"\bLSM-Tree\b", "L S M Tree"),
    (r"\bLSM\b", "L S M"),
    (r"\bDB\b", "database"),
]

# Emoji & pictograph removal pattern
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\u2600-\u26FF"
    "]+",
    flags=re.UNICODE,
)


def _strip_common_noise(text: str) -> str:
    """Remove markdown formatting, URLs, emojis, and stage directions."""
    # Convert markdown links [label](url) -> label
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Remove raw URLs
    text = re.sub(r"https?://\S+", "", text)
    # Remove stage directions like [laughs], [cười], (pause 2s)
    text = re.sub(r"\[[^\]]{1,40}\]", "", text)
    # Remove markdown blockquotes at line start (preserve -> / => arrows for later expansion)
    text = re.sub(r"(?m)^\s*>\s*", "", text)
    # Remove markdown emphasis, headers, inline code
    text = re.sub(r"[*_`~#]+", "", text)
    # Remove emojis
    text = EMOJI_RE.sub("", text)
    # Normalize quotes and dashes
    text = text.replace("—", ", ").replace("–", ", ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _normalize_vietnamese_units_and_numbers(text: str) -> str:
    """Expand common symbols, currencies, and units for natural Vietnamese speech."""
    # Currencies: $100 -> 100 đô la, $5.5B -> 5.5 tỷ đô la
    text = re.sub(r"\$(\d+(?:[.,]\d+)?)\s*[Bb]\b", r"\1 tỷ đô la", text)
    text = re.sub(r"\$(\d+(?:[.,]\d+)?)\s*[Mm]\b", r"\1 triệu đô la", text)
    text = re.sub(r"\$(\d+(?:[.,]\d+)?)\s*[Kk]\b", r"\1 nghìn đô la", text)
    text = re.sub(r"\$(\d+(?:[.,]\d+)?)", r"\1 đô la", text)

    # Percentages
    text = re.sub(r"(\d+(?:[.,]\d+)?)\s*%", r"\1 phần trăm", text)

    # Ratios / frequencies
    text = re.sub(r"\b24/7\b", "24 trên 7", text)
    text = re.sub(r"\b(\d+)\s*[xX]\b", r"\1 lần", text)

    # Technical units attached to numbers
    text = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*ms\b", r"\1 mili giây", text)
    text = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*GB\b", r"\1 gigabyte", text)
    text = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*MB\b", r"\1 megabyte", text)
    text = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*TB\b", r"\1 terabyte", text)
    text = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*KB\b", r"\1 kilobyte", text)
    text = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*kHz\b", r"\1 kilohertz", text)
    text = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*Hz\b", r"\1 hertz", text)
    text = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*Gbps\b", r"\1 gigabit mỗi giây", text)
    text = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*Mbps\b", r"\1 megabit mỗi giây", text)

    # Common connectors
    text = re.sub(r"\bvs\.?\b", "so với", text, flags=re.IGNORECASE)
    text = text.replace(" & ", " và ")
    text = text.replace(" -> ", " dẫn tới ")
    text = text.replace("=>", " dẫn tới ")

    return text


def normalize_for_tts(text: str, lang: str = "vi") -> str:
    """Normalize a dialogue turn before sending it to a TTS engine.

    Args:
        text: Raw dialogue text.
        lang: 'vi' for Vietnamese, 'en' for English.
    """
    cleaned = _strip_common_noise(text)
    if not cleaned:
        return ""

    if lang == "en":
        # Keep English technical terms natural for native English TTS voices
        cleaned = cleaned.replace(" -> ", " to ").replace("=>", " to ")
        return re.sub(r"\s+", " ", cleaned).strip()

    # Vietnamese normalization
    cleaned = _normalize_vietnamese_units_and_numbers(cleaned)
    for pattern, replacement in VI_TECH_REPLACEMENTS:
        cleaned = re.sub(pattern, replacement, cleaned)

    # Clean up stray slashes between words (e.g., "scale/tối ưu" -> "scale, tối ưu")
    cleaned = re.sub(r"(?<=[A-Za-zÀ-ỹ])/(?=[A-Za-zÀ-ỹ])", ", ", cleaned)
    cleaned = re.sub(r"\s+([,.?!])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned
