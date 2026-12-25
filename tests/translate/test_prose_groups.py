from translate.translation_implementation import (
    _assemble_prose_groups,
    _parse_tagged_translation,
    _translate_prose_groups,
)


def test_skipped_segment_breaks_prose_group():
    first = {"page": 1, "kind": "paragraph", "source_text": "Start of"}
    last = {**first, "source_text": "another paragraph."}
    pending = [(0, first), (2, last)]
    assert _assemble_prose_groups(pending) == [[pending[0]], [pending[1]]]


def test_batch_preserves_all_constraints_and_outer_context(tmp_path):
    pending = [
        (i, {"page": 1, "kind": "paragraph", "source_text": f"{term} {i}",
             "glossary_hits": {term: target}, "named_entities": [term],
             "protected_tokens": [{"kind": "number", "token": str(i)}],
             "adjacent_context": {"prev_segment_id": i - 1, "next_segment_id": i + 1}})
        for i, (term, target) in enumerate([("model", "modell"), ("layer", "réteg")])
    ]
    calls = []

    def translate(segment, glossary):
        calls.append(segment)
        return segment["source_text"]

    targets = [None, None]
    _translate_prose_groups(pending, targets, translate, {}, tmp_path, {})
    batch, = calls
    assert batch["glossary_hits"] == {"model": "modell", "layer": "réteg"}
    assert batch["named_entities"] == ["model", "layer"]
    assert [t["token"] for t in batch["protected_tokens"] if t["kind"] == "number"] == ["0", "1"]
    assert batch["adjacent_context"]["prev_segment_id"] == -1
    assert batch["adjacent_context"]["next_segment_id"] == 2
    assert targets == ["model 0", "layer 1"]


def test_invalid_tags_trigger_segment_fallback():
    for text in (
        "[[SEG0]]ok[[/SEG0]][[/SEG1]]",
        "[[SEG0]][[SEG1]]nested[[/SEG1]][[/SEG0]]",
        "[[SEG0]]  [[/SEG0]]",
        "[[SEG00]]wrong[[/SEG00]]",
    ):
        assert _parse_tagged_translation(text, 1) is None
    assert _parse_tagged_translation("[[SEG1]]b[[/SEG1]] [[SEG0]]a[[/SEG0]]", 2) == ["a", "b"]
