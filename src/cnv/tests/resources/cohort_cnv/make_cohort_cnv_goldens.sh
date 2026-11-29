#!/bin/bash
# Golden outputs of the R cn.mops path for the cohort CNV caller tests (src/cnv/tests/resources/cohort_cnv).
# Runs the commands of the single-sample cn.mops WDL tasks (RebinCohortReadsCount, ExtractGenomeWindows,
# ConvertBedGraphToGranges, AddCountsToCohortMatrix, RunCnmops, ExtractNormalizedReadCount) on the synthetic inputs
# of make_cohort_cnv_inputs.py, with and without --mod_cnv; the calls of every sample (cohort mode) too.
# The R scripts and R are no longer in this repository: run it in ugbio_cnv:1.36.1, the last image with them
# (/home/ugbio/src/cnv/cnmops), from the repository root:
#   uv run python src/cnv/tests/resources/cohort_cnv/make_cohort_cnv_inputs.py src/cnv/tests/resources/cohort_cnv
#   docker run --rm -u $(id -u):$(id -g) -v $PWD:/workdir -w /workdir --entrypoint bash ultimagenomics/ugbio_cnv:1.36.1 \
#       src/cnv/tests/resources/cohort_cnv/make_cohort_cnv_goldens.sh
set -euo pipefail
S=/home/ugbio/src/cnv/cnmops
R=/workdir/src/cnv/tests/resources/cohort_cnv
W=$(mktemp -d)
cd "$W"
Rscript --vanilla -e '
suppressPackageStartupMessages(library(GenomicRanges))
df <- read.csv(gzfile(file.path(commandArgs(TRUE)[1], "cohort.csv.gz")), check.names=FALSE)
saveRDS(makeGRangesFromDataFrame(df, keep.extra.columns=TRUE), "cohort.rds")' "$R"
Rscript --vanilla $S/rebin_cohort_reads_count.R --input_cohort_file cohort.rds --new_window_length 1000 \
    -o rebinned_cohort_reads_count.rds
Rscript --vanilla $S/export_cohort_matrix_to_bed.R rebinned_cohort_reads_count.rds --intervals_only
gzip -d -c "$R/sample.bedGraph.gz" > sample.bedgraph
bedtools map -g "$R/ref.fa.fai" -a intervals.bed -b sample.bedgraph -c 4 -o mean | \
    awk '{if($4=="."){print $1"\t"$2"\t"$3"\t"0}else{print $1"\t"$2"\t"$3"\t"$4}}' > sample.win.bedGraph
Rscript --vanilla $S/convert_bedGraph_to_Granges.R -i sample.win.bedGraph -sample_name TEST
Rscript --vanilla $S/merge_reads_count_sample_to_cohort.R -cohort_rc rebinned_cohort_reads_count.rds \
    -sample_rc TEST.ReadCounts.rds
Rscript --vanilla $S/normalize_reads_count.R --cohort_reads_count_file merged_cohort_reads_count.rds \
    --ploidy "$R/cohort_plus_sample.ploidy" --chrX_name chrX --chrY_name chrY
Rscript --vanilla -e '
suppressPackageStartupMessages(library(GenomicRanges))
write.csv(as.data.frame(readRDS("cohort_reads_count.norm.rds")), "norm.csv", row.names=FALSE, quote=FALSE)'
gzip -c norm.csv > "$R/expected_norm.csv.gz"
cp sample.win.bedGraph "$R/expected_sample.win.bedGraph"
for mode in mod nomod; do
    flag=""; [[ $mode == mod ]] && flag="--mod_cnv"
    Rscript --vanilla $S/cnv_calling_using_cnmops.R -cohort_rc cohort_reads_count.norm.rds -minWidth 2 -p 1 $flag
    grep -E "^seqnames|TEST" cohort.cnmops.cnvs.csv > "$R/expected_TEST.$mode.cnvs.csv"
    cp cohort.cnmops.cnvs.csv "$R/expected_cohort.$mode.cnvs.csv"  # every sample: the cohort mode
    # sINI and the segmentation of the test sample, for the unit tests
    Rscript --vanilla -e '
suppressPackageStartupMessages(library(cn.mops))
r <- readRDS("cohort.cnmops.resCNMOPS_Int.rds")
write.csv(data.frame(sini=r@localAssessments[, "TEST"]), "sini.csv", row.names=FALSE)
s <- as.data.frame(segmentation(r)); s <- s[s$sampleName == "TEST", ]
write.csv(s, "seg.csv", row.names=FALSE, quote=FALSE)'
    gzip -c sini.csv > "$R/expected_TEST.$mode.sini.csv.gz"
    cp seg.csv "$R/expected_TEST.$mode.segmentation.csv"
done
Rscript --vanilla $S/export_cohort_matrix_to_bed.R cohort_reads_count.norm.rds --sample TEST
Rscript --vanilla $S/export_cohort_matrix_to_bed.R cohort_reads_count.norm.rds --mean
Rscript --vanilla $S/export_cohort_matrix_to_bed.R cohort_reads_count.norm.rds --sample S03
cp TEST.cov.bed "$R/expected_TEST.cov.bed"
cp S03.cov.bed "$R/expected_S03.cov.bed"
cp coverage.cohort.bed "$R/expected_coverage.cohort.bed"
rm -rf "$W"
