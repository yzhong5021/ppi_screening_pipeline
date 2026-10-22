# PPI screening workflow

## 1. Setup

Create the pipeline environment with Python 3.11:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e '.[analysis,test]'
```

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

Download the Linux FoldX executable from [FoldX](https://foldxsuite.crg.eu/); place it in `tools/foldx/foldx`; and make it executable (`chmod +x tools/foldx/foldx`).

## 2. Inputs and configuration

Edit [config/pipeline.yaml](config/pipeline.yaml) as the main input. Paths are relative to the project root.
- Most important parameters:
  -  `candidates_tsv`: main input; list of candidates to screen.
      - Example: `config/candidates.tsv`
      - Tab-separated file, with `accession` and `group` columns (group can either be `test` or `positive`)
  -  `baits_json`: list of baits (typically NaV1.6) to screen candidates against
      - Example: `config/baits.json`
      - Specify `bait_id`, `uniprot_id`, `interval: [start, end]`, exact canonical `sequence`,`structure_type` (`domain` or `idr`) and `bait_topology`(`intracellular`, `extracellular` or `unknown`)
          - Intervals are 1-based inclusive.
  - Tool paths
  - `work_dir`, `results_dir` and `af3_results_dir`: change intermediate, output, and af3 directory


## 3. Run

Use one coordinator per work directory. The pipeline should be run on a device with at least one GPU.

```bash
.venv/bin/ppi-pipeline run --config config/pipeline.yaml
```

Rerun the same command to resume; completed work is cached and can be reused. 

As of now, AF3 is manual (`enable_af3: true`). I have automated writing the JSON requests; simply submit them to AlphaFold Server, then extract downloads into the specified `af3_results_dir`. Then, just rerun the `run` command. Alternatively, toggle `enable_af3: false` for an AF-M only run.

Final outputs are written into `results_dir`. If simply regenerating results, use:

```bash
.venv/bin/ppi-pipeline report --config config/pipeline.yaml
```
