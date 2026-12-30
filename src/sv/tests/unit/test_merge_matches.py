"""Merging the per-interval `sv_rematch` matches: best match per read, sorted by haplotype."""

import pytest
from ugbio_sv.merge_matches import MAX_LINES_IN_MEMORY, merge_matches, run


def _line(read, hap, score, area="chr1:1-100"):
    return f"{read}\t{hap}\t{score}\t0\t100\t0\t0\t150\t0\t{area}\n"


def _write(path, *lines):
    path.write_text("".join(lines))
    return str(path)


@pytest.mark.parametrize("max_lines_in_memory", [1, 2, MAX_LINES_IN_MEMORY])
def test_best_score_per_read_sorted_by_haplotype(tmp_path, max_lines_in_memory):
    # read1: the first area of a file is not the best one, and the other file has a lower score
    first = _write(
        tmp_path / "a.txt",
        _line("read1", "hap_c", 200, "chr1:1-100"),
        _line("read1", "hap_b", 900, "chr1:500-600"),
        _line("read3", "hap_a", 300),
    )
    second = _write(tmp_path / "b.txt", _line("read1", "hap_z", 500), _line("read2", "hap_b", 100))
    output = tmp_path / "out.txt"

    merge_matches([first, second], str(output), max_lines_in_memory)

    assert output.read_text() == (
        _line("read3", "hap_a", 300) + _line("read1", "hap_b", 900, "chr1:500-600") + _line("read2", "hap_b", 100)
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.txt", "b.txt", "out.txt"]


def test_equal_scores_go_to_the_smallest_line_whatever_the_file_order(tmp_path):
    first = _write(tmp_path / "a.txt", _line("read1", "hap_b", 200))
    second = _write(tmp_path / "b.txt", _line("read1", "hap_a", 200))
    output = tmp_path / "out.txt"

    run(["sv_merge_matches", "--input", first, second, "--output", str(output)])

    assert output.read_text() == _line("read1", "hap_a", 200)


def test_haplotypes_are_in_byte_order(tmp_path):
    matches = _write(tmp_path / "a.txt", _line("r1", "hap_10", 1), _line("r2", "hap_1", 1), _line("r3", "HAP_2", 1))
    output = tmp_path / "out.txt"

    merge_matches([matches], str(output))

    assert [line.split("\t")[1] for line in output.read_text().splitlines()] == ["HAP_2", "hap_1", "hap_10"]


def test_input_not_sorted_by_read_name_fails(tmp_path):
    matches = _write(tmp_path / "a.txt", _line("read2", "hap_a", 1), _line("read1", "hap_a", 1))

    with pytest.raises(ValueError, match="not sorted by read name"):
        merge_matches([matches], str(tmp_path / "out.txt"))


def test_empty_inputs_give_an_empty_output(tmp_path):
    output = tmp_path / "out.txt"

    merge_matches([_write(tmp_path / "a.txt")], str(output))

    assert output.read_text() == ""
