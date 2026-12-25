from translate.prose_groups import (
    assemble_prose_groups,
    parse_tagged_translation,
    translate_prose_groups,
)


def test_skipped_segment_breaks_prose_group():
    first = {"page": 1, "kind": "paragraph", "source_text": "Start of"}
    last = {**first, "source_text": "another paragraph."}
    pending = [(0, first), (2, last)]
    assert assemble_prose_groups(pending) == [[pending[0]], [pending[1]]]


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
    translate_prose_groups(pending, targets, translate, {}, tmp_path, {})
    batch, = calls
    assert batch["glossary_hits"] == {"model": "modell", "layer": "réteg"}
    assert batch["named_entities"] == ["model", "layer"]
    assert [t["token"] for t in batch["protected_tokens"] if t["kind"] == "number"] == ["0", "1"]
    assert batch["adjacent_context"]["prev_segment_id"] == -1
    assert batch["adjacent_context"]["next_segment_id"] == 2
    assert targets == ["model 0", "layer 1"]


def test_prose_translation_reports_group_progress(tmp_path):
    pending = [
        (0, {"page": 1, "kind": "paragraph", "source_text": "First one."}),
        (1, {"page": 2, "kind": "paragraph", "source_text": "Second two."}),
    ]

    def translate(segment, glossary):
        return f"HU: {segment['source_text']}"

    progress_events = []
    targets = [None, None]
    translate_prose_groups(
        pending, targets, translate, {}, tmp_path, {"provider_max_workers": 2},
        progress=progress_events.append,
    )
    assert progress_events[0] == "Prose translation started: 2 segment(s) in 2 group(s)"
    assert any("1/2 group(s), 1/2 segment(s) done" in line for line in progress_events)
    assert any("2/2 group(s), 2/2 segment(s) done" in line for line in progress_events)
    assert targets == ["HU: First one.", "HU: Second two."]


def test_invalid_tags_trigger_segment_fallback():
    for text in (
        "[[SEG0]]ok[[/SEG0]][[/SEG1]]",
        "[[SEG0]][[SEG1]]nested[[/SEG1]][[/SEG0]]",
        "[[SEG0]]  [[/SEG0]]",
        "[[SEG00]]wrong[[/SEG00]]",
    ):
        assert parse_tagged_translation(text, 1) is None
    assert parse_tagged_translation("[[SEG1]]b[[/SEG1]] [[SEG0]]a[[/SEG0]]", 2) == ["a", "b"]
