"""CallBuilder.share_mate_support: the weaker breakend of a breakpoint takes the assembly support of its mate."""

from types import SimpleNamespace

from ugbio_sv.annotate import CallBuilder


def _ann(call_id, mate_id, qual, assr, vf, *, is_breakpoint=True):
    return SimpleNamespace(
        call=SimpleNamespace(id=call_id, mate_id=mate_id, is_breakpoint=is_breakpoint),
        qual=qual,
        info={"ASSR": assr, "ASRP": 0, "VF": vf},
        fmt=[{"QUAL": qual, "ASSR": assr, "ASRP": 0, "VF": vf}, {"QUAL": 0.0, "ASSR": 0, "ASRP": 0, "VF": 0}],
        filters=["LOW_QUAL"] if qual == 0 else [],
    )


def _builder():
    b = CallBuilder.__new__(CallBuilder)
    b._filters = lambda ann, call: ann.filters.extend([] if ann.qual > 0 else ["LOW_QUAL"])  # noqa: SLF001
    return b


def test_weak_side_takes_mate_support():
    strong, weak = _ann("bp_o", "bp_h", 840.0, 14, 14), _ann("bp_h", "bp_o", 0.0, 0, 0)
    assert _builder().share_mate_support([strong, weak]) == 1
    assert weak.qual == 840.0
    assert weak.info == {"ASSR": 14, "ASRP": 0, "VF": 14}
    assert weak.fmt[0] == {"QUAL": 840.0, "ASSR": 14, "ASRP": 0, "VF": 14}
    assert weak.filters == []  # recomputed, not kept
    assert strong.qual == 840.0  # the stronger side is unchanged
    assert strong.info["ASSR"] == 14


def test_equal_sides_breakends_and_missing_mates_unchanged():
    a, b = _ann("x_o", "x_h", 300.0, 5, 5), _ann("x_h", "x_o", 300.0, 5, 5)
    single = _ann("y_b", None, 0.0, 0, 0, is_breakpoint=False)
    orphan = _ann("z_o", "z_h", 0.0, 0, 0)  # mate owned elsewhere / not in the list
    assert _builder().share_mate_support([a, b, single, orphan]) == 0
    assert orphan.qual == 0.0
    assert orphan.filters == ["LOW_QUAL"]
