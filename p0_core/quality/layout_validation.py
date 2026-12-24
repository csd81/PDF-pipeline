"""Renderer-agnostic PDF release-gate validation (P0.12).

A renderer adapter produces a ``RenderedDocumentSnapshot`` (for example from
PyMuPDF, pdfplumber or LaTeX build logs). ``LayoutValidator`` evaluates it
deterministically and returns ``QualityIssue`` records, a release-gate
``LayoutAction`` and optional layout adjustment proposals for overflow defects.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum

from p0_core.quality.models import Category, Detector, QualityIssue, RepairState, Severity
from p0_core.quality.policy import QualityPolicy

# Common rendered PDF artifacts for broken cross-references and missing glyphs (tofu).
_UNRESOLVED_REF_RE = re.compile(
    r"(?:\?\?|\[[?]+\]|Error!\s*Reference source not found)", re.IGNORECASE
)
MISSING_GLYPH_CHARS = frozenset({"\ufffd", "\u25a1", "\u25af"})
_MISSING_GLYPH_CHARS = MISSING_GLYPH_CHARS


class LayoutAction(str, Enum):
    """Release-gate routing action for rendered PDFs."""

    RELEASE = "release"
    LAYOUT_ADJUSTMENT = "layout_adjustment"
    CONTENT_REVALIDATION = "content_revalidation"
    STRUCTURAL_REPAIR = "structural_repair"
    FONT_REPAIR = "font_repair"
    BLOCK_RELEASE = "block_release"
    MANUAL_REVIEW = "manual_review"


class BlockKind(str, Enum):
    PARAGRAPH = "paragraph"
    HEADING = "heading"
    EQUATION = "equation"
    FIGURE = "figure"
    TABLE = "table"
    CAPTION = "caption"


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """PDF page coordinates in points (x0, y0) top-left to (x1, y1) bottom-right."""

    x0: float
    y0: float
    x1: float
    y1: float

    def exceeds(self, container: BoundingBox, *, tolerance: float = 1.0) -> bool:
        return (
            self.x0 < container.x0 - tolerance
            or self.y0 < container.y0 - tolerance
            or self.x1 > container.x1 + tolerance
            or self.y1 > container.y1 + tolerance
        )

    def intersection_area(self, other: BoundingBox) -> float:
        ix0 = max(self.x0, other.x0)
        iy0 = max(self.y0, other.y0)
        ix1 = min(self.x1, other.x1)
        iy1 = min(self.y1, other.y1)
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        return (ix1 - ix0) * (iy1 - iy0)

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    def overflow_amounts(
        self, container: BoundingBox
    ) -> tuple[float, float, float, float]:
        """Return (left, top, right, bottom) overflow in points (clamped at 0)."""
        return (
            max(0.0, container.x0 - self.x0),
            max(0.0, container.y0 - self.y0),
            max(0.0, self.x1 - container.x1),
            max(0.0, self.y1 - container.y1),
        )


@dataclass(frozen=True, slots=True)
class RenderedBlock:
    """Single layout object extracted from a rendered PDF page."""

    block_id: str
    page_number: int
    kind: BlockKind
    bbox: BoundingBox
    text: str = ""
    segment_id: str | None = None
    figure_id: str | None = None
    owner_section_id: str | None = None
    has_missing_glyph: bool = False
    is_broken_table: bool = False
    is_stretched: bool = False
    missing_fonts: tuple[str, ...] = ()
    is_broken_figure: bool = False


@dataclass(frozen=True, slots=True)
class RenderedPage:
    """Single rendered PDF page with its printable content area and blocks."""

    page_number: int
    content_bbox: BoundingBox
    blocks: tuple[RenderedBlock, ...] = ()


@dataclass(frozen=True, slots=True)
class RenderedDocumentSnapshot:
    """Renderer-agnostic snapshot of a compiled PDF for release-gate validation."""

    document_id: str
    document_revision: str
    pages: tuple[RenderedPage, ...]
    expected_segment_ids: frozenset[str] = frozenset()
    expected_figure_owners: Mapping[str, str] = field(default_factory=dict)
    unresolved_cross_refs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LayoutAdjustmentProposal:
    """Concrete overflow/reflow suggestion emitted for adjustable layout defects."""

    page_number: int
    block_id: str
    segment_id: str
    rule_id: str
    overflow_left_pt: float = 0.0
    overflow_top_pt: float = 0.0
    overflow_right_pt: float = 0.0
    overflow_bottom_pt: float = 0.0
    suggestion: str = ""

    @property
    def total_overflow_pt(self) -> float:
        return (
            self.overflow_left_pt
            + self.overflow_top_pt
            + self.overflow_right_pt
            + self.overflow_bottom_pt
        )


@dataclass(frozen=True, slots=True)
class LayoutValidationResult:
    """Release-gate decision and layout defects for a rendered PDF."""

    issues: tuple[QualityIssue, ...]
    action: LayoutAction
    reasons: tuple[str, ...] = ()
    requires_content_revalidation: bool = False
    adjustments: tuple[LayoutAdjustmentProposal, ...] = ()


class LayoutValidator:
    """P0.12 rendered PDF release-gate validator."""

    def __init__(
        self,
        *,
        overflow_tolerance_pt: float = 1.0,
        overlap_area_threshold_pt2: float = 4.0,
        orphan_bottom_margin_ratio: float = 0.12,
    ) -> None:
        if overflow_tolerance_pt < 0:
            raise ValueError("overflow_tolerance_pt must be non-negative.")
        if overlap_area_threshold_pt2 < 0:
            raise ValueError("overlap_area_threshold_pt2 must be non-negative.")
        if not (0.0 <= orphan_bottom_margin_ratio <= 1.0):
            raise ValueError("orphan_bottom_margin_ratio must be within [0.0, 1.0].")
        self._overflow_tol = overflow_tolerance_pt
        self._overlap_area = overlap_area_threshold_pt2
        self._orphan_ratio = orphan_bottom_margin_ratio

    @staticmethod
    def _issue(
        *,
        segment_id: str,
        category: Category,
        subtype: str,
        severity: Severity,
        source_span: str,
        target_span: str,
        explanation: str,
        rule_id: str,
        document_revision: str,
        is_hard_gate: bool,
        is_repairable: bool,
    ) -> QualityIssue:
        return QualityIssue(
            segment_id=segment_id,
            category=category,
            subtype=subtype,
            severity=severity,
            detector=Detector.DETERMINISTIC_RULE,
            source_span=source_span,
            target_span=target_span,
            explanation=explanation,
            rule_id=rule_id,
            document_revision=document_revision,
            is_hard_gate=is_hard_gate,
            is_repairable=is_repairable,
        )

    @staticmethod
    def _proposal(
        *,
        block: RenderedBlock,
        container: BoundingBox,
        segment_id: str,
        rule_id: str,
        suggestion: str,
    ) -> LayoutAdjustmentProposal:
        left, top, right, bottom = block.bbox.overflow_amounts(container)
        return LayoutAdjustmentProposal(
            page_number=block.page_number,
            block_id=block.block_id,
            segment_id=segment_id,
            rule_id=rule_id,
            overflow_left_pt=left,
            overflow_top_pt=top,
            overflow_right_pt=right,
            overflow_bottom_pt=bottom,
            suggestion=suggestion,
        )

    def validate_snapshot(
        self,
        snapshot: RenderedDocumentSnapshot,
        policy: QualityPolicy,
        *,
        repair_state: RepairState | None = None,
    ) -> LayoutValidationResult:
        issues: list[QualityIssue] = []
        proposals: list[LayoutAdjustmentProposal] = []
        actions_needed: set[LayoutAction] = set()
        state = repair_state or RepairState()
        rendered_segment_ids: set[str] = set()
        rendered_figures: dict[str, RenderedBlock] = {}
        duplicate_figures: set[str] = set()

        for page in snapshot.pages:
            page_height = max(1.0, page.content_bbox.y1 - page.content_bbox.y0)
            orphan_cutoff_y = page.content_bbox.y1 - (
                page_height * self._orphan_ratio
            )

            # Sort blocks top-to-bottom for orphan heading detection.
            ordered_blocks = sorted(page.blocks, key=lambda b: (b.bbox.y0, b.bbox.x0))
            for idx, block in enumerate(ordered_blocks):
                seg_id = block.segment_id or f"page_{page.page_number}.{block.block_id}"
                if block.segment_id:
                    rendered_segment_ids.add(block.segment_id)
                if block.kind is BlockKind.FIGURE and block.figure_id:
                    if block.figure_id in rendered_figures:
                        duplicate_figures.add(block.figure_id)
                    else:
                        rendered_figures[block.figure_id] = block

                exceeds = block.bbox.exceeds(
                    page.content_bbox, tolerance=self._overflow_tol
                )

                # 1. Clipped / stretched equation -> Block release or layout adjustment.
                if block.kind is BlockKind.EQUATION and exceeds:
                    actions_needed.add(LayoutAction.BLOCK_RELEASE)
                    issues.append(
                        self._issue(
                            segment_id=seg_id,
                            category=Category.LAYOUT,
                            subtype="clipped_equation",
                            severity=Severity.CRITICAL,
                            source_span="",
                            target_span=block.text[:120],
                            explanation=(
                                f"Equation '{block.block_id}' is clipped on "
                                f"page {page.page_number}."
                            ),
                            rule_id="LAYOUT_CLIPPED_EQUATION",
                            document_revision=snapshot.document_revision,
                            is_hard_gate=True,
                            is_repairable=False,
                        )
                    )
                elif block.kind is BlockKind.EQUATION and block.is_stretched:
                    actions_needed.add(LayoutAction.LAYOUT_ADJUSTMENT)
                    issues.append(
                        self._issue(
                            segment_id=seg_id,
                            category=Category.LAYOUT,
                            subtype="stretched_equation",
                            severity=Severity.MAJOR,
                            source_span="",
                            target_span=block.text[:120],
                            explanation=(
                                f"Equation '{block.block_id}' is distorted "
                                f"(stretched) on page {page.page_number}."
                            ),
                            rule_id="LAYOUT_STRETCHED_EQUATION",
                            document_revision=snapshot.document_revision,
                            is_hard_gate=True,
                            is_repairable=True,
                        )
                    )
                    proposals.append(
                        self._proposal(
                            block=block,
                            container=page.content_bbox,
                            segment_id=seg_id,
                            rule_id="LAYOUT_STRETCHED_EQUATION",
                            suggestion=(
                                "Restore the equation's aspect ratio or regenerate "
                                "the equation with the correct bounding box."
                            ),
                        )
                    )

                # 2. Broken table -> Layout adjustment.
                elif block.kind is BlockKind.TABLE and (
                    block.is_broken_table or exceeds
                ):
                    actions_needed.add(LayoutAction.LAYOUT_ADJUSTMENT)
                    issues.append(
                        self._issue(
                            segment_id=seg_id,
                            category=Category.LAYOUT,
                            subtype="broken_table",
                            severity=Severity.MAJOR,
                            source_span="",
                            target_span=block.text[:120],
                            explanation=(
                                f"Table '{block.block_id}' overflows or is malformed "
                                f"on page {page.page_number}."
                            ),
                            rule_id="LAYOUT_BROKEN_TABLE",
                            document_revision=snapshot.document_revision,
                            is_hard_gate=True,
                            is_repairable=True,
                        )
                    )
                    proposals.append(
                        self._proposal(
                            block=block,
                            container=page.content_bbox,
                            segment_id=seg_id,
                            rule_id="LAYOUT_BROKEN_TABLE",
                            suggestion=(
                                "Resize or split the table across pages and reduce "
                                "column widths."
                            ),
                        )
                    )

                # 3. Text overflow -> Layout adjustment.
                elif block.kind in {
                    BlockKind.PARAGRAPH,
                    BlockKind.HEADING,
                    BlockKind.CAPTION,
                } and exceeds:
                    actions_needed.add(LayoutAction.LAYOUT_ADJUSTMENT)
                    issues.append(
                        self._issue(
                            segment_id=seg_id,
                            category=Category.LAYOUT,
                            subtype="text_overflow",
                            severity=Severity.MAJOR,
                            source_span="",
                            target_span=block.text[:120],
                            explanation=(
                                f"Text block '{block.block_id}' overflows margins "
                                f"on page {page.page_number}."
                            ),
                            rule_id="LAYOUT_TEXT_OVERFLOW",
                            document_revision=snapshot.document_revision,
                            is_hard_gate=True,
                            is_repairable=True,
                        )
                    )
                    proposals.append(
                        self._proposal(
                            block=block,
                            container=page.content_bbox,
                            segment_id=seg_id,
                            rule_id="LAYOUT_TEXT_OVERFLOW",
                            suggestion=(
                                "Reduce font size, widen the text block, reflow the "
                                "paragraph, or move it to the next page."
                            ),
                        )
                    )

                # 4. Orphaned heading -> Layout adjustment.
                if block.kind is BlockKind.HEADING:
                    has_following_content = any(
                        b.kind is not BlockKind.HEADING
                        for b in ordered_blocks[idx + 1 :]
                    )
                    if not has_following_content and block.bbox.y0 >= orphan_cutoff_y:
                        actions_needed.add(LayoutAction.LAYOUT_ADJUSTMENT)
                        issues.append(
                            self._issue(
                                segment_id=seg_id,
                                category=Category.LAYOUT,
                                subtype="orphaned_heading",
                                severity=Severity.MINOR,
                                source_span="",
                                target_span=block.text[:120],
                                explanation=(
                                    f"Orphaned heading '{block.block_id}' at bottom "
                                    f"of page {page.page_number}."
                                ),
                                rule_id="LAYOUT_ORPHANED_HEADING",
                                document_revision=snapshot.document_revision,
                                is_hard_gate=False,
                                is_repairable=True,
                            )
                        )
                        proposals.append(
                            self._proposal(
                                block=block,
                                container=page.content_bbox,
                                segment_id=seg_id,
                                rule_id="LAYOUT_ORPHANED_HEADING",
                                suggestion=(
                                    "Move the heading to the next page or keep it "
                                    "with following content (keep-with-next)."
                                ),
                            )
                        )

                # 5. Broken figure -> Block release.
                if block.kind is BlockKind.FIGURE and block.is_broken_figure:
                    actions_needed.add(LayoutAction.BLOCK_RELEASE)
                    issues.append(
                        self._issue(
                            segment_id=seg_id,
                            category=Category.LAYOUT,
                            subtype="broken_figure",
                            severity=Severity.CRITICAL,
                            source_span=block.figure_id or "",
                            target_span=block.text[:120],
                            explanation=(
                                f"Figure '{block.figure_id or block.block_id}' is "
                                f"broken on page {page.page_number}."
                            ),
                            rule_id="LAYOUT_BROKEN_FIGURE",
                            document_revision=snapshot.document_revision,
                            is_hard_gate=True,
                            is_repairable=False,
                        )
                    )

                # 6. Missing glyph -> Font or rendering repair.
                if block.has_missing_glyph or any(
                    char in _MISSING_GLYPH_CHARS for char in block.text
                ):
                    actions_needed.add(LayoutAction.FONT_REPAIR)
                    issues.append(
                        self._issue(
                            segment_id=seg_id,
                            category=Category.TYPOGRAPHY,
                            subtype="missing_glyph",
                            severity=Severity.MAJOR,
                            source_span="",
                            target_span=block.text[:120],
                            explanation=(
                                f"Missing glyph / tofu character detected in "
                                f"'{block.block_id}' on page {page.page_number}."
                            ),
                            rule_id="LAYOUT_MISSING_GLYPH",
                            document_revision=snapshot.document_revision,
                            is_hard_gate=True,
                            is_repairable=True,
                        )
                    )

                # 7. Missing font -> Font repair.
                if block.missing_fonts:
                    actions_needed.add(LayoutAction.FONT_REPAIR)
                    font_list = ", ".join(str(font) for font in block.missing_fonts)
                    issues.append(
                        self._issue(
                            segment_id=seg_id,
                            category=Category.TYPOGRAPHY,
                            subtype="missing_font",
                            severity=Severity.MAJOR,
                            source_span="",
                            target_span=block.text[:120],
                            explanation=(
                                f"Missing font(s) ({font_list}) detected in "
                                f"'{block.block_id}' on page {page.page_number}."
                            ),
                            rule_id="LAYOUT_MISSING_FONT",
                            document_revision=snapshot.document_revision,
                            is_hard_gate=True,
                            is_repairable=True,
                        )
                    )

                # 8. Broken cross-reference in rendered text -> Structural repair.
                if block.text and _UNRESOLVED_REF_RE.search(block.text):
                    actions_needed.add(LayoutAction.STRUCTURAL_REPAIR)
                    issues.append(
                        self._issue(
                            segment_id=seg_id,
                            category=Category.STRUCTURE,
                            subtype="broken_cross_reference",
                            severity=Severity.MAJOR,
                            source_span="",
                            target_span=block.text[:120],
                            explanation=(
                                f"Unresolved cross-reference marker rendered in "
                                f"'{block.block_id}' on page {page.page_number}."
                            ),
                            rule_id="LAYOUT_BROKEN_CROSS_REF",
                            document_revision=snapshot.document_revision,
                            is_hard_gate=True,
                            is_repairable=True,
                        )
                    )

            # 9. Overlapping objects on the same page -> Layout adjustment.
            for i in range(len(ordered_blocks)):
                for j in range(i + 1, len(ordered_blocks)):
                    a, b = ordered_blocks[i], ordered_blocks[j]
                    if a.kind is BlockKind.FIGURE or b.kind is BlockKind.FIGURE:
                        # Figures/images may intentionally overlap text (e.g. cover or background art).
                        continue
                    if a.bbox.intersection_area(b.bbox) >= self._overlap_area:
                        actions_needed.add(LayoutAction.LAYOUT_ADJUSTMENT)
                        overlap_seg_id = (
                            a.segment_id
                            or b.segment_id
                            or f"page_{page.page_number}.{a.block_id}"
                        )
                        issues.append(
                            self._issue(
                                segment_id=overlap_seg_id,
                                category=Category.LAYOUT,
                                subtype="overlapping_objects",
                                severity=Severity.MAJOR,
                                source_span="",
                                target_span=f"{a.block_id} <-> {b.block_id}",
                                explanation=(
                                    f"Objects '{a.block_id}' and '{b.block_id}' "
                                    f"overlap on page {page.page_number}."
                                ),
                                rule_id="LAYOUT_OVERLAPPING_OBJECTS",
                                document_revision=snapshot.document_revision,
                                is_hard_gate=True,
                                is_repairable=True,
                            )
                        )
                        proposals.append(
                            self._proposal(
                                block=a,
                                container=page.content_bbox,
                                segment_id=overlap_seg_id,
                                rule_id="LAYOUT_OVERLAPPING_OBJECTS",
                                suggestion=(
                                    f"Reposition or reflow '{a.block_id}' and "
                                    f"'{b.block_id}' so their bounding boxes do not overlap."
                                ),
                            )
                        )

        # 10. Missing figure & incorrect figure ownership -> Block release.
        for fig_id in sorted(duplicate_figures):
            actions_needed.add(LayoutAction.BLOCK_RELEASE)
            issues.append(
                self._issue(
                    segment_id=f"figure.{fig_id}",
                    category=Category.STRUCTURE,
                    subtype="incorrect_figure_association",
                    severity=Severity.CRITICAL,
                    source_span=fig_id,
                    target_span=fig_id,
                    explanation=(
                        f"Figure '{fig_id}' appears more than once in the rendered "
                        "document; ownership and associations are ambiguous."
                    ),
                    rule_id="LAYOUT_DUPLICATE_FIGURE",
                    document_revision=snapshot.document_revision,
                    is_hard_gate=True,
                    is_repairable=False,
                )
            )
        for fig_id, expected_owner in sorted(
            dict(snapshot.expected_figure_owners).items()
        ):
            rendered = rendered_figures.get(fig_id)
            if rendered is None:
                actions_needed.add(LayoutAction.BLOCK_RELEASE)
                issues.append(
                    self._issue(
                        segment_id=f"figure.{fig_id}",
                        category=Category.LAYOUT,
                        subtype="missing_figure",
                        severity=Severity.CRITICAL,
                        source_span=fig_id,
                        target_span="",
                        explanation=(
                            f"Expected figure '{fig_id}' is missing from rendered PDF."
                        ),
                        rule_id="LAYOUT_MISSING_FIGURE",
                        document_revision=snapshot.document_revision,
                        is_hard_gate=True,
                        is_repairable=False,
                    )
                )
            elif expected_owner and rendered.owner_section_id != expected_owner:
                actions_needed.add(LayoutAction.BLOCK_RELEASE)
                issues.append(
                    self._issue(
                        segment_id=rendered.segment_id or f"figure.{fig_id}",
                        category=Category.STRUCTURE,
                        subtype="incorrect_figure_ownership",
                        severity=Severity.CRITICAL,
                        source_span=expected_owner,
                        target_span=rendered.owner_section_id or "",
                        explanation=(
                            f"Figure '{fig_id}' belongs to '{expected_owner}', "
                            f"but rendered under '{rendered.owner_section_id}' on "
                            f"page {rendered.page_number}."
                        ),
                        rule_id="LAYOUT_FIGURE_OWNERSHIP",
                        document_revision=snapshot.document_revision,
                        is_hard_gate=True,
                        is_repairable=False,
                    )
                )

        # 11. Missing translated paragraph -> Content revalidation.
        missing_segments = sorted(
            snapshot.expected_segment_ids - rendered_segment_ids
        )
        for seg_id in missing_segments:
            actions_needed.add(LayoutAction.CONTENT_REVALIDATION)
            issues.append(
                self._issue(
                    segment_id=seg_id,
                    category=Category.STRUCTURE,
                    subtype="missing_translated_paragraph",
                    severity=Severity.CRITICAL,
                    source_span=seg_id,
                    target_span="",
                    explanation=(
                        f"Approved segment '{seg_id}' is missing from rendered PDF output."
                    ),
                    rule_id="LAYOUT_MISSING_PARAGRAPH",
                    document_revision=snapshot.document_revision,
                    is_hard_gate=True,
                    is_repairable=True,
                )
            )

        # 12. Explicit unresolved cross-references from compiler/renderer log.
        for ref_key in snapshot.unresolved_cross_refs:
            actions_needed.add(LayoutAction.STRUCTURAL_REPAIR)
            issues.append(
                self._issue(
                    segment_id=f"ref.{ref_key}",
                    category=Category.STRUCTURE,
                    subtype="broken_cross_reference",
                    severity=Severity.MAJOR,
                    source_span=ref_key,
                    target_span="",
                    explanation=(
                        f"Unresolved cross-reference '{ref_key}' reported by PDF compiler."
                    ),
                    rule_id="LAYOUT_UNRESOLVED_REF_LOG",
                    document_revision=snapshot.document_revision,
                    is_hard_gate=True,
                    is_repairable=True,
                )
            )

        action, reasons = self._resolve_action(actions_needed, policy, state)
        return LayoutValidationResult(
            issues=tuple(issues),
            action=action,
            reasons=reasons,
            requires_content_revalidation=(
                LayoutAction.CONTENT_REVALIDATION in actions_needed
            ),
            adjustments=tuple(proposals),
        )

    def _resolve_action(
        self,
        actions_needed: set[LayoutAction],
        policy: QualityPolicy,
        state: RepairState,
    ) -> tuple[LayoutAction, tuple[str, ...]]:
        if not actions_needed:
            return LayoutAction.RELEASE, ("All PDF layout release gates passed.",)
        # Precedence: Block release > Content revalidation > Structural > Font > Layout adjustment.
        if LayoutAction.BLOCK_RELEASE in actions_needed:
            return (
                LayoutAction.BLOCK_RELEASE,
                ("Critical non-adjustable PDF defect blocks release.",),
            )
        if LayoutAction.CONTENT_REVALIDATION in actions_needed:
            return (
                LayoutAction.CONTENT_REVALIDATION,
                ("Missing translated content in PDF requires content revalidation.",),
            )
        if LayoutAction.STRUCTURAL_REPAIR in actions_needed:
            return (
                LayoutAction.STRUCTURAL_REPAIR,
                ("Broken cross-reference(s) require structural repair.",),
            )
        if LayoutAction.FONT_REPAIR in actions_needed:
            return (
                LayoutAction.FONT_REPAIR,
                ("Missing glyph(s) require font or rendering repair.",),
            )
        if state.layout_attempts >= policy.max_layout_attempts:
            return (
                LayoutAction.MANUAL_REVIEW,
                (
                    f"Layout adjustment budget exhausted "
                    f"({state.layout_attempts}/{policy.max_layout_attempts}).",
                ),
            )
        return (
            LayoutAction.LAYOUT_ADJUSTMENT,
            ("Adjustable layout defect(s) detected; retry layout.",),
        )

    def propose_adjustments(
        self,
        snapshot: RenderedDocumentSnapshot,
        policy: QualityPolicy,
    ) -> tuple[LayoutAdjustmentProposal, ...]:
        """Return only the layout adjustment proposals for a snapshot."""
        return self.validate_snapshot(snapshot, policy).adjustments


__all__ = [
    "BlockKind",
    "BoundingBox",
    "LayoutAction",
    "LayoutAdjustmentProposal",
    "LayoutValidationResult",
    "LayoutValidator",
    "MISSING_GLYPH_CHARS",
    "RenderedBlock",
    "RenderedDocumentSnapshot",
    "RenderedPage",
]
