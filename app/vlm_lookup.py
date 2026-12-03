"""Conservative Vietnamese/English lookup routing over the verified KB aliases."""
from __future__ import annotations

import re
import unicodedata

from src.vlm.assistant_knowledge import AssistantKnowledge, LookupIntent, LookupKind


_IMAGE_LOOKUP = re.compile(
    r"(?:đây|chó này|con chó này|chó trong ảnh|ảnh này) (?:là |thuộc )?giống(?: chó)? gì"
    r"|(?:giống(?: chó)? gì) (?:đây|trong ảnh)|đây là (?:con )?chó giống gì"
    r"|(?:what|which) breed (?:is this(?: dog)?|is (?:the|this) dog in (?:the|this) (?:image|photo))"
)
_VISUAL_SUBJECT = (
    r"tai|màu lông|bộ lông|lông|mõm|đuôi|dáng thân|hình dáng"
    r"|ears?|coat(?: color| texture)?|fur|muzzle|tail|body shape"
)
_VISUAL = re.compile(
    rf"(?:(?:hãy |vui lòng )?(?:mô tả|quan sát) (?:ảnh(?: này)?|con vật trong ảnh|đặc điểm quan sát được|{_VISUAL_SUBJECT})"
    rf"|ảnh (?:có gì|có những màu (?:chính )?nào)|ảnh này có gì"
    rf"|(?:con vật trong ảnh )?(?:có )?(?:{_VISUAL_SUBJECT}) (?:gì|màu gì|như thế nào|ra sao|trông thế nào|"
    rf"trông như thế nào|có nhìn rõ không|có màu gì|dài hay ngắn|dựng hay cụp)"
    rf"|(?:please )?describe (?:the|this) (?:image|photo|{_VISUAL_SUBJECT})"
    rf"|what can you see|what (?:colou?r|shape) (?:is|are) (?:the )?(?:{_VISUAL_SUBJECT}))"
)
_NAMED_FORMS = tuple(re.compile(pattern) for pattern in (
    r"(?:hãy |vui lòng )?(?:tra cứu(?: thông tin về)?|tìm hiểu về|cho biết thông tin về|look up) "
    r"(?:giống(?: chó)? |breed )?(?P<name>[^,;!?]+)",
    r"(?:theo tri thức về|theo kb về|về) (?P<name>[^,;!?]+), .+",
    r"(?:(?:mô tả|cho biết) )?(?:đặc điểm|ngoại hình|hình thái|bộ lông|màu lông|tai|mõm|đuôi|dáng thân) "
    r"(?:của |về )?(?:giống(?: chó)? )?(?P<name>[^,;!?]+?)(?: (?:là gì|có gì|thế nào|như thế nào|ra sao))?",
    r"(?:giống(?: chó)? )?(?P<name>[^,;!?]+?) (?:có|thường có) "
    r"(?:đặc điểm|ngoại hình|bộ lông|lông|tai|mõm|đuôi|dáng thân)(?: .+)?",
    r"(?:what are the (?:physical )?traits of|describe the (?:coat|appearance) of) (?:the )?(?P<name>[^,;!?]+)",
))
_TOPIC_OUTSIDE_KB = re.compile(
    r"(?<!\w)(?:chăm sóc|chăm nuôi|vận động|tập luyện|huấn luyện|dinh dưỡng|"
    r"exercise|care|training|grooming|activity|nutrition|feeding)(?!\w)"
)
_UNCOVERED = "Kho tri thức giống chó V1 có dữ liệu hình thái. Chủ đề chăm sóc và vận động chưa có nguồn đã duyệt."
_BREED_TERMS = re.compile(r"(?<!\w)(?:giống|breed|breeds|thuần chủng)(?!\w)")
_CONJUNCTION = re.compile(r"\s+(?:và|and|so với)\s+")
_UNNAMED = frozenset({"này", "con này", "chó này", "ảnh", "trong ảnh", "this", "this dog", "the dog"})


def _normalize(text: str) -> str:
    folded = unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).casefold())
    return " ".join(folded.split()).rstrip("?.! ")


def is_observation_question(question: str) -> bool:
    """Recognize complete visual prompts for controlled attribute extraction."""
    return _VISUAL.fullmatch(_normalize(question)) is not None


class ProductLookup:
    """Confirm complete target spans. Resolution and ambiguity stay in the KB."""

    def __init__(self, release: AssistantKnowledge) -> None:
        self._names = frozenset(
            _normalize(name)
            for breed in release.knowledge.data.breeds
            for name in (breed.canonical_name, *breed.aliases["vi"], *breed.aliases["en"])
        )
        phrases = "|".join(re.escape(name) for name in sorted(self._names, key=lambda n: (-len(n), n)))
        self._name_in_text = re.compile(rf"(?<!\w)(?:{phrases})(?!\w)")

    def __call__(self, question: str) -> LookupIntent | str:
        text = _normalize(question)
        if _TOPIC_OUTSIDE_KB.search(text):
            # The published release is morphology-only. Keep this reply outside model output.
            return _UNCOVERED
        if _IMAGE_LOOKUP.fullmatch(text):
            return LookupIntent(LookupKind.IMAGE_ONLY)
        if text in self._names:
            return LookupIntent(LookupKind.NAMED_BREEDS, (text,))
        for pattern in _NAMED_FORMS:
            match = pattern.fullmatch(text)
            if match is not None:
                name = match["name"].strip()
                if name in _UNNAMED or not name:
                    break
                # Match a verified alias whole before trying to split a comparison.
                mentions = (name,) if name in self._names else tuple(_CONJUNCTION.split(name))
                confirmed = (self._strip_generic_prefix(mention) for mention in mentions)
                return LookupIntent(LookupKind.NAMED_BREEDS, tuple(dict.fromkeys(confirmed)))
        if _BREED_TERMS.search(text) or self._name_in_text.search(text):
            return LookupIntent(LookupKind.UNRESOLVED)
        return LookupIntent(LookupKind.NOT_NEEDED)

    def _strip_generic_prefix(self, mention: str) -> str:
        shortened = mention.removeprefix("chó ")
        return shortened if mention not in self._names and shortened in self._names else mention
