"""Prompt tokenization for the H3 text encoder.

H3 does not chat-template its prompts: the conditioning is the raw prompt text
with reference materials spliced in as Qwen3-VL vision blocks. The presentation
is built as text:

  t2va:   <prompt>
  fl2va:  "<Picture 1>: " <vision block> ["<Picture 2>: " <vision block>] <prompt>
  ref2va: per item in request order (1-based ordinals per type):
            image -> "<Picture i>: " <vision block>
            audio -> "<Audio j>: "                       (audio never enters Qwen)
            video -> "<Video k>: " then per 2-frame block
                     "<T.T seconds>" <vision block>
          then <prompt>

A vision block is ``<|vision_start|>`` + the ViT's merged tokens +
``<|vision_end|>``; only the merged tokens carry features, so the plan expands
them once the ViT geometry is known.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

PAD_TOKEN = 151643
VISION_START = 151652
VISION_END = 151653
#: placeholders replaced by ViT features; the id itself is never read
IMAGE_PAD = 151655

# FL2VA/Ref2VA tokenizer extends the released Qwen vocabulary with these ids
EXTRA_TOKENS: dict[str, int] = {
    "<d>": 151669,
    "</d>": 151670,
    "<|cutoff|>": 151671,
    "<|lyrics_start|>": 151672,
    "<|lyrics_end|>": 151673,
    "<|caption_start|>": 151674,
    "<|caption_end|>": 151675,
}


def presentation_items(
    images: int = 0,
    videos: Sequence[tuple[Sequence[float], bool]] = (),
    audios: int = 0,
) -> list[dict]:
    """Build the ref2va presentation order from the material list.

    ``videos`` is ``(timestamps, has_soundtrack)`` per video: a soundtrack's
    ``<Audio j>`` label precedes its ``<Video k>`` label. Standalone audios
    come last, after every video.
    """
    items: list[dict] = [{"type": "image", "vision": 1} for _ in range(int(images))]
    for timestamps, has_audio in videos:
        if has_audio:
            items.append({"type": "audio", "vision": 0})
        stamps = list(timestamps)
        if len(stamps) % 2:  # repeat-pad to the temporal patch of 2, like the frames
            stamps = stamps + [stamps[-1]]
        items.append({"type": "video", "vision": len(stamps) // 2, "timestamps": stamps})
    items.extend({"type": "audio", "vision": 0} for _ in range(int(audios)))
    return items


class PromptPlan:
    """The prompt's text/vision layout, expanded once the ViT sizes are known."""

    def __init__(self, tokenizer: "PromptTokenizer", text: str, items: Sequence[dict]) -> None:
        self.tokenizer = tokenizer
        self.text = text
        self.items = [dict(item) for item in items]
        self.vision_count = sum(int(item.get("vision", 0)) for item in self.items)

    def expand(self, sizes: Sequence[int]) -> tuple[list[int], list[dict]]:
        """``(ids, spans)``: spans index the expanded ids' image-feature spans.

        Each span starts at the first merged token; the flanking vision tokens
        sit just outside it (the DiT tags cover them, the decoder's DeepStack
        mask does not).
        """
        if len(sizes) != self.vision_count:
            raise ValueError(f"plan expects {self.vision_count} vision sizes, got {len(sizes)}")
        ids: list[int] = []
        spans: list[dict] = []
        counters = {"image": 0, "audio": 0, "video": 0}
        cursor = 0

        def block(size: int) -> None:
            nonlocal cursor
            ids.append(VISION_START)
            start = len(ids)
            ids.extend([IMAGE_PAD] * int(size))
            ids.append(VISION_END)
            spans.append({"index": start, "size": int(size)})
            cursor += 1

        for item in self.items:
            kind = item["type"]
            counters[kind] += 1
            if kind == "image":
                ids.extend(self.tokenizer.text_ids(f"<Picture {counters['image']}>: "))
                block(sizes[cursor])
            elif kind == "audio":
                ids.extend(self.tokenizer.text_ids(f"<Audio {counters['audio']}>: "))
            elif kind == "video":
                ids.extend(self.tokenizer.text_ids(f"<Video {counters['video']}>: "))
                stamps = item["timestamps"]
                for k in range(0, len(stamps), 2):
                    ids.extend(self.tokenizer.text_ids(f"<{(stamps[k] + stamps[k + 1]) / 2.0:.1f} seconds>"))
                    block(sizes[cursor])
            else:
                raise ValueError(f"unsupported presentation item {kind!r}")
        ids.extend(self.tokenizer.text_ids(self.text))
        if not ids:
            ids = [PAD_TOKEN]
        return ids, spans


class PromptTokenizer:
    def __init__(self, tokenizer_dir: str | Path) -> None:
        from transformers import Qwen2Tokenizer

        self.tokenizer = Qwen2Tokenizer.from_pretrained(str(tokenizer_dir))
        self.tokenizer.add_special_tokens({"additional_special_tokens": list(EXTRA_TOKENS)})
        found = {token: self.tokenizer.convert_tokens_to_ids(token) for token in EXTRA_TOKENS}
        if found != EXTRA_TOKENS:
            raise ValueError(f"tokenizer vocabulary does not match the H3 checkpoint: {found}")

    def encode(self, text: str) -> list[int]:
        """Raw prompt text -> ids, with the pad id for an empty prompt."""
        return self.text_ids(text) or [PAD_TOKEN]

    def text_ids(self, text: str) -> list[int]:
        if not text:
            return []
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def plan(self, prompt: str, items: Sequence[dict] = ()) -> PromptPlan:
        return PromptPlan(self, prompt, items)


def token_tags(seq_len: int, spans: Sequence[dict]) -> list[int]:
    """Per-position DiT adaLN tag: 1 for text, 0 across each whole vision block."""
    tags = [1] * int(seq_len)
    for span in spans:
        start, size = int(span["index"]), int(span["size"])
        for position in range(max(0, start - 1), min(seq_len, start + size + 1)):
            tags[position] = 0
    return tags
