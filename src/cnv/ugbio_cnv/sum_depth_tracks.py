"""
Sum the binned depth of the files of one sample (sum_depth_tracks).

For a sample split over several BAM / CRAM files, e.g. several sequencing runs: mosdepth --by runs on each file, and
the sum of its regions.bed.gz files is the regions.bed.gz of the merged file (the mean of a 100 bp bin is exact in
mosdepth's two decimals).
"""

import argparse
import subprocess
import sys

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
from ugbio_core.logger import logger

COLUMNS = {"chrom": pa.string(), "start": pa.int64(), "end": pa.int64(), "depth": pa.decimal128(18, 2)}


def read_depth_track(path: str) -> pa.Table:
    """A mosdepth regions.bed.gz: chrom, start, end and depth, a decimal so that the sums are exact."""
    # not decompressed by pyarrow: on a truncated file it raises, but the process then never exits
    with subprocess.Popen(["bgzip", "-dc", path], stdout=subprocess.PIPE) as bgzip:  # noqa: S607
        try:
            track = pacsv.read_csv(
                bgzip.stdout,
                read_options=pacsv.ReadOptions(column_names=list(COLUMNS)),
                parse_options=pacsv.ParseOptions(delimiter="\t"),
                convert_options=pacsv.ConvertOptions(column_types=COLUMNS),
            )
        except pa.ArrowInvalid as e:
            raise ValueError(f"{path}: {e}") from e
    if bgzip.returncode:
        raise ValueError(f"{path}: bgzip failed (exit {bgzip.returncode})")
    return track


def sum_depth_tracks(depth_beds: list[str], output_bed: str, threads: int = 4) -> None:
    """
    Write the sum of the depths of depth_beds (mosdepth regions.bed.gz, the same bins in all of them) to output_bed
    (bgzip), with its .csi index.
    """
    bins, depth = None, None
    for path in depth_beds:
        track = read_depth_track(path)
        if bins is None:
            bins, depth = track.drop_columns("depth"), track["depth"]
        elif not track.drop_columns("depth").equals(bins):
            raise ValueError(f"{path} and {depth_beds[0]} do not have the same bins")
        else:
            depth = pc.add(depth, track["depth"]).cast(COLUMNS["depth"])
        logger.info(f"{path}: {len(track)} bins")
    with open(output_bed, "wb") as out:
        with subprocess.Popen(["bgzip", "-c", f"-@{threads}"], stdin=subprocess.PIPE, stdout=out) as bgzip:  # noqa: S607
            pacsv.write_csv(
                bins.append_column("depth", depth.cast(pa.string())),
                bgzip.stdin,
                pacsv.WriteOptions(include_header=False, delimiter="\t", quoting_style="none"),
            )
    if bgzip.returncode:
        raise subprocess.CalledProcessError(bgzip.returncode, bgzip.args)
    subprocess.run(["tabix", "-f", "-C", "-p", "bed", output_bed], check=True)  # noqa: S607


def run(argv: list[str]) -> None:
    """Entry point: argv[0] is the program name."""
    parser = argparse.ArgumentParser(prog="sum_depth_tracks", description=__doc__)
    parser.add_argument("--depth", nargs="+", required=True, help="mosdepth regions.bed.gz of the files of the sample")
    parser.add_argument("--output-bed", required=True, help="Output regions.bed.gz (its .csi index is written too)")
    parser.add_argument("--threads", type=int, default=4, help="Compression threads")
    a = parser.parse_args(argv[1:])
    sum_depth_tracks(a.depth, a.output_bed, a.threads)


def main():
    run(sys.argv)


if __name__ == "__main__":
    main()
