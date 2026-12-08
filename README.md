# ambient-metrics

Metrics for the ambient RNA removal benchmark ([ambient-plan](https://github.com/omni-scrna/ambient-plan)).

An [omnibenchmark](https://omnibenchmark.org) module for the stage `AMBIENT_M`, which runs after `AMBIENT`, once per pool and ambient-removal method. It compares the method's output with the raw counts of the same cells and writes one flat JSON of numbers.

## Entrypoint `default` (`run.py`)

| flag | meaning |
|---|---|
| `--rawdata_h5ad` | raw droplets of one pool (h5ad, X = counts; `var['species']` for mixed-species pools) |
| `--filtered_h5ad` | output of one ambient-removal method for that pool |
| `--demultiplexed_tsv` | DEMUX output (`cell_id`, `species`, `multiplet`, ...) |
| `--output_dir`, `--name` | set by omnibenchmark (`--output ambient_metrics_json=PATH` with api 0.8) |
| `--seed` (0) | seed for the cell sample of the alignment check |
| `--min_site_depth` (100) | genotype metrics: minimum reads per SNP over all genotyped barcodes |

Output: `<name>_ambient_metrics.json`.

Cells and genes are matched **by name**, never by position. The `no_cleaning` method is the control: it must give 0 removed and 0 added counts.

### Count inflation (all datasets)
Ambient removal should only subtract counts.

| key | meaning |
|---|---|
| `n_cells_not_in_raw`, `n_genes_not_in_raw`, `is_integer`, `n_negative` | validity |
| `frac_counts_removed` | 1 − total out / total raw |
| `n_entries_above_raw`, `excess_counts`, `frac_excess_of_out`, `n_new_nonzeros` | counts the method **added** |
| `frac_cells_with_excess`, `cell_excess_frac_median` / `_p90` / `_max` | how the added counts spread over cells |
| `align_cell_corr_matched` / `_shifted`, `align_gene_corr_matched` / `_shifted` | name-independent alignment check (matched ≫ shifted) |

### Barnyard (mixed-species pools, e.g. HGMM)
In a human cell, counts on mouse genes can only be ambient RNA (and vice versa). Cell species come from DEMUX (run on the raw counts), gene species from the raw matrix. Multiplets and cells without a DEMUX label are left out. Keys exist for `all`, `human` and `mouse` cells:

| key | meaning | ideal |
|---|---|---|
| `<g>_xspecies_frac_raw` / `_out` | cross-species share of the counts, before / after | out → 0 |
| `<g>_xspecies_removed` | share of cross-species counts removed | 1 |
| `<g>_own_removed` | share of own-species counts removed | small (own-species ambient RNA exists, so not 0) |
| `<g>_cell_xspecies_frac_raw_median` / `_out_median` | per-cell median of the cross-species share | |

Pools without both species give `barnyard: false` and `None` for these keys.

### Genotype (mixed-strain pools, e.g. `janssen_kidney_2023`)
Port of the genotype-based background estimate of Janssen et al. 2023 ([Hellmann-Lab/scRNA-seq_Contamination](https://github.com/Hellmann-Lab/scRNA-seq_Contamination)). Needs the cellsnp-lite allele counts in the raw h5ad (`uns['genotype']` = `AD`, `DP`: genotyped barcodes × SNPs, sparse, with their `barcodes`) and `uns['snp_info']` (one row per SNP column: `gt_<strain>`, `alt_frac_all`, `dp_total`), plus a DEMUX `strain` column.

At a SNP where a cell's strain is homozygous, reads of the other allele are background. With `f` the share of that allele in the background pool (pseudobulk over all genotyped barcodes), the foreign reads are Binomial(n, ρ·f); ρ, the cell's background fraction, is fit per cell by maximum likelihood. Dividing by `f` corrects for background from same-genotype cells, which no SNP can see. Compared with the original: every homozygous site counts (not only strain-specific ones), sites with a non-0/0 call in BL6 (the reference strain, so any call there is an error) are dropped, and only SNPs with `dp_total ≥ --min_site_depth` (100) are used.

A method's per-cell estimate is the share of the cell's counts it removed, `1 − out / raw` (clipped to [0, 1]). Keys exist for `all` and each strain:

| key | meaning | ideal |
|---|---|---|
| `geno_<g>_cont_median` / `_umi_weighted` | genotype background fraction ρ (truth) | |
| `geno_<g>_xgt_frac_raw` | visible cross-genotype share of reads at informative SNPs (≤ ρ) | |
| `geno_<g>_removed_median` / `_umi_weighted` | fraction the method removed | ≈ ρ |
| `geno_<g>_kendall_tau` | rank agreement of removed fraction with ρ over cells | 1 |
| `geno_<g>_rmsle` | RMS of log1p(removed) − log1p(ρ) (Janssen et al.'s accuracy metric) | 0 |
| `geno_<g>_diff_median` | median removed − ρ (> 0: over-correction) | 0 |
| `geno_<g>_n_cells`, `_n_sites_median`, `geno_n_snps_used` | coverage | |

Pools without AD/DP give `genotype: false`.

Don't expect `kendall_tau` near 1: ρ is itself an estimate from a few hundred informative reads per cell, so its noise limits any agreement, and the cells' true background fractions lie close together, so small errors reorder them. The best method in Janssen et al. reached τ ≈ 0.4.

## Environment and tests
The plan's `py_metrics` env (`envs/py_metrics.yml`: anndata ≥ 0.11, which reads the anndataR string columns of the raw files).
Tests: `conda env create -f environment.yml`, then `python -m pytest tests`.

`src/common/cli.py` is copied from [boilerplate](https://github.com/omni-scrna/boilerplate) (`scripts/pull.py`); don't edit it by hand. The stage schema `src/common/schema/AMBIENT_M.json` is written here because ambient-plan has no `schema/` folder yet.
