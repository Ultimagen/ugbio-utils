"""CallBuilder.share_mate_support: per sample, both breakends of a breakpoint take the stronger side's support."""

from types import SimpleNamespace

from ugbio_sv.annotate import CallBuilder


def _ann(call_id, mate_id, qual, assr, vf, *, is_breakpoint=True):
    return SimpleNamespace(
        call=SimpleNamespace(id=call_id, mate_id=mate_id, is_breakpoint=is_breakpoint),
        qual=qual,
        info={"ASSR": assr, "ASRP": 0, "VF": vf},
        fmt=[{"QUAL": qual, "ASSR": assr, "ASRP": 0, "VF": vf}, {"QUAL": 0.0, "ASSR": 0, "ASRP": 0, "VF": 0}],
        filters=["LOW_QUAL"] if qual == 0 else [],
        support_names=[{f"{call_id}.{i}" for i in range(vf)}, set()],
    )


def _builder():
    b = CallBuilder.__new__(CallBuilder)
    b._filters = lambda ann, call: ann.filters.extend([] if ann.qual > 0 else ["LOW_QUAL"])
    return b


def test_weak_side_takes_mate_support():
    strong, weak = _ann("bp_o", "bp_h", 840.0, 14, 14), _ann("bp_h", "bp_o", 0.0, 0, 0)
    _builder().share_mate_support([strong, weak])
    assert weak.qual == 840.0
    assert weak.info == {"ASSR": 14, "ASRP": 0, "VF": 14}
    assert weak.fmt[0] == {"QUAL": 840.0, "ASSR": 14, "ASRP": 0, "VF": 14}
    assert weak.filters == []  # recomputed, not kept
    assert weak.support_names == strong.support_names  # the supporting fragments of AF come with the support
    assert strong.qual == 840.0  # the stronger side is unchanged
    assert strong.info["ASSR"] == 14


def test_equal_sides_breakends_and_missing_mates_unchanged():
    a, b = _ann("x_o", "x_h", 300.0, 5, 5), _ann("x_h", "x_o", 300.0, 5, 5)
    single = _ann("y_b", None, 0.0, 0, 0, is_breakpoint=False)
    orphan = _ann("z_o", "z_h", 0.0, 0, 0)  # mate owned elsewhere / not in the list
    _builder().share_mate_support([a, b, single, orphan])
    assert (a.qual, a.info, a.fmt[0]) == (
        300.0,
        {"ASSR": 5, "ASRP": 0, "VF": 5},
        {"QUAL": 300.0, "ASSR": 5, "ASRP": 0, "VF": 5},
    )
    assert single.qual == 0.0 and single.filters == ["LOW_QUAL"]
    assert orphan.qual == 0.0
    assert orphan.filters == ["LOW_QUAL"]


def _two_sample(call_id, mate_id, tumor, normal):
    """``tumor`` / ``normal``: (FORMAT QUAL, ASSR, VF)."""
    fmt = [{"QUAL": q, "ASSR": assr, "ASRP": 0, "VF": vf} for q, assr, vf in (tumor, normal)]
    return SimpleNamespace(
        call=SimpleNamespace(id=call_id, mate_id=mate_id, is_breakpoint=True),
        qual=sum(f["QUAL"] for f in fmt),
        info={key: sum(f[key] for f in fmt) for key in ("ASSR", "ASRP", "VF")},
        fmt=fmt,
        filters=[],
        support_names=[{f"{call_id}.{s}{i}" for i in range(f["VF"])} for s, f in zip("tn", fmt)],
    )


def test_each_sample_takes_its_stronger_side():
    # tumor assembled on the low side, normal on the high side: the normal support must not be dropped
    low = _two_sample("bp_o", "bp_h", tumor=(500.0, 10, 10), normal=(0.0, 0, 0))
    high = _two_sample("bp_h", "bp_o", tumor=(100.0, 2, 2), normal=(200.0, 4, 4))
    _builder().share_mate_support([low, high])
    for ann in (low, high):
        assert ann.fmt == [
            {"QUAL": 500.0, "ASSR": 10, "ASRP": 0, "VF": 10},
            {"QUAL": 200.0, "ASSR": 4, "ASRP": 0, "VF": 4},
        ]
        assert ann.info == {"ASSR": 14, "ASRP": 0, "VF": 14}
        assert ann.qual == 700.0
