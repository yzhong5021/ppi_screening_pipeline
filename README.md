# PPI screening workflow
**Yochen Zhong**


## 1. Setup

Requires Conda, Git and GCC/Make. From the project root, create and activate the environment:

```bash
conda env create -f environment.yml
conda activate ppi-screening
```

Install missing tools below, or set their existing paths in YAML. Keep Chainsaw
and ColabFold separate from the pipeline because their dependency versions differ.

Install [Chainsaw](https://github.com/JudeWells/chainsaw) and compile its bundled STRIDE:

```bash
mkdir -p tools
git clone --depth 1 https://github.com/JudeWells/chainsaw.git tools/chainsaw
conda create -y -n chainsaw python=3.11 pip
conda run -n chainsaw python -m pip install 'torch==2.0.1' --index-url https://download.pytorch.org/whl/cpu
conda run -n chainsaw python -m pip install -r tools/chainsaw/requirements.txt
tar -xzf tools/chainsaw/stride/stride.tgz -C tools/chainsaw/stride
make -C tools/chainsaw/stride
```

Install [ColabFold 1.6.3](https://github.com/sokrypton/ColabFold#installation)
separately; these commands use CUDA 12:

```bash
conda create -y -p ./tools/colabfold python=3.13 pip
conda run -p ./tools/colabfold python -m pip install 'colabfold[alphafold,openmm]==1.6.3' 'jax[cuda12]'
```

- Download the Linux FoldX executable from [FoldX](https://foldxsuite.crg.eu/); place it in `tools/foldx/foldx`; and make it executable (`chmod +x tools/foldx/foldx`).

## 2. Inputs and configuration

Edit [config/pipeline.yaml](config/pipeline.yaml) as the main input. Paths are relative to the project root.

- Most important parameters:
  -  `candidates_tsv`: main input; list of candidates to screen.
  -  `baits_json`: list of baits (typically NaV1.6) to screen candidates against
  - tool paths
  - `work_dir`, `results_dir` and `af3_results_dir`: use new paths for a new
    screen; keep the same paths when continuing it.

Batch size counts queries, independently of CPU threads.

- **Candidates:** a tab-separated file with unique UniProt `accession` values.
  Optional `group` is `test` (default) or `positive`; other columns are metadata.
  See [candidates.tsv](candidates.tsv).
- **Baits:** a JSON list as in [baits.json](baits.json), with unique
  `bait_id`, `uniprot_id`, `interval: [start, end]`, exact canonical `sequence`,
  `structure_type` (`domain` or `idr`) and `bait_topology`
  (`intracellular`, `extracellular` or `unknown`). Coordinates are **1-based, inclusive**.
- Optional `reference_pairs_tsv`: `bait_id`, `uniprot_id`, `label`, and optional
  `module_id`. Without a module ID, evidence applies to the protein, not every module.

UniProt sequences, parent structures, annotations and MSAs are obtained by the
pipeline. Existing cached work requires its referenced raw files to remain accessible.

## 3. Run

Use one coordinator per work directory. Obtain one GPU and at least the configured
CPU threads before running missing predictions; the pipeline uses that GPU directly.

```bash
ppi-pipeline run --config config/pipeline.yaml
```

Rerun the same command to continue; completed valid work is reused. Chain A is the
bait and chain B the candidate. All three initial AF-M settings must finish;
any actifpTM ≥0.3 advances the pair to follow-up analysis.

**AF3 is manual:** with `enable_af3: true`, submit the JSON requests written under
`work_dir/af3_submissions/` to AlphaFold Server. Extract downloads into
`af3_results_dir`, retaining filenames/subdirectories, then rerun `run` to import
and analyze them. Seeds are 101/202/303; Server controls the diffusion sample count.
Set `enable_af3: false` for an AF-M-only screen.

Final tables, `pair_summary.tsv`, `all_results.pdf` and summary plots are written
under `results_dir`. Regenerate reports from saved analyses without a GPU or network:

```bash
ppi-pipeline report --config config/pipeline.yaml
```

Check the installation with `python -m pytest -q`; tests use retained
inputs without GPU inference or remote searches. See
[regression_summary.md](regression_summary.md) for native-execution verification limits.
