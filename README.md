# Learning disordered spin-chain Hamiltonians from quench dynamics

Code, data and manuscript for the paper *Learning Disordered Spin-Chain Hamiltonians from Quench
Dynamics: Landscape Ruggedness, Local Information, and Short-Time Local Initialization*
(authors / venue: to be added).

**Scope (please read).** Exact-simulation numerical study, L <= 12, one model family, small samples
(8-40 instances per setting), noiseless apart from one small noise test. No claim about the MBL
transition is made; W is only a disorder label.

## Model
Open mixed-field Ising chain `H = J sum Z_i Z_{i+1} + sum h_i Z_i + g sum X_i`, J = 1, g = 0.9,
`h_i = 0.809 + W u_i`, `u_i ~ U[-1,1]`. Data: `<Z_j>(t)` after quenches from random product states.
Unknowns: `h_1..h_L, g` (g >= 0 imposed as a convention).

## Method (two stages + data-only retry)
1. Fit each site's field from a 5-spin window using only t <= 1 (12 random starts), flag and grid-refit outliers.
2. One global bounded least-squares polish on t <= 5 from that initialisation.
3. Accept if final cost < 1e-8, else redraw the random starts (max 4 attempts).

## Layout
| Folder | Content |
| --- | --- |
| `hamlearn/` | **Clean reference implementation** of the model, local initialisation, polish, retry loop and Fisher information. Start here. |
| `examples/demo.py` | One-command demo: `python examples/demo.py 8 4 0` (L, W, seed). |
| `code/` | The original research scripts that produced the numbers in the paper (flat, some `exec` each other). `loc8.py` is the final method. Command table: `code/README_scripts.md`. |
| `results/` | Raw JSON results and logs of those runs. |
| `paper/` | LaTeX sources (REVTeX 4.2 / Physical Review A format), `paper/analysis` (scripts producing every figure/table from `paper/data`), `paper/figs`, `paper/tables`, `paper/paper_preview.pdf`. |
| `figures/` | Early eigenstate / finance plots. |

## Quick start
The single integrated script is **`mbl_hl.py`** (model, method, and all main experiments in one file):
```
pip install -r requirements.txt
python mbl_hl.py demo --L 8 --W 4 --seed 0            # learn one chain (~5 s)
python mbl_hl.py fisher --L 6 --W 0.5 8 --tmax 2 5 10 --ninst 10
python mbl_hl.py randstart --L 6 --W 0.5 4 --tmax 2 5 --ninst 6
python mbl_hl.py endtoend --L 8 --W 4 8 --ninst 8      # random start vs local init vs retry
python mbl_hl.py endtoend --L 8 --W 4 8 --ninst 8 --sigma 0.01 --skip-random
python mbl_hl.py all --quick                           # ~6 min, tiny samples; drop --quick for larger ones
```
`mbl_hl.py` prints tables and writes JSON to `out/`. Larger L: `--L 10` or `--L 12` (minutes per instance).
Older multi-file route:
```
python examples/demo.py 8 4 0        # ~10-20 s; prints max field error and whether the retry test accepted
python examples/demo.py 10 8 5       # ~1 min
cd paper/analysis && python make_tables.py && python gen_figures.py   # regenerate tables and figures
cd .. && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Validation status of `hamlearn/`
`hamlearn` re-implements the logic of `code/loc3.py`/`loc8.py` and was checked on a few instances
(L=8, W=4, seeds 0-2: exact recovery, 1-3 attempts; L=10, W=8, seed 5: exact recovery, 2 attempts).
It is **not** the code that generated the paper's statistics (those come from `code/`), so counts
from re-runs will differ slightly because random numbers are consumed in a different order.
The method was validated only for L = 8, 10, 12 with the settings in `hamlearn.DEFAULTS`
(L=8 runs in the paper used n=16 inputs, 8 times and 200 evaluations in the polish).
At L = 6 (window covers almost the whole chain) the default settings can fail, and the
acceptance test then correctly reports `accepted=False`. The acceptance threshold 1e-8 is for noiseless data.

## Data availability
All numbers in the paper are generated from the JSON files in `paper/data/` (copies of `results/`).
S&P 500 returns used in the appendix finance experiment come from `arch.data.sp500`.

## Reproducibility notes
- Research scripts in `code/` are not a clean package; see `code/README_scripts.md`.
- `states_L12.npz` (48 MB) is not included; regenerate with `code/gen_states.py`.
- Success criterion: every fitted h_i within 0.05 of the truth (0.15 in the noise test).

## License and citation
Add a LICENSE of your choice (e.g. MIT for code, CC-BY for data/figures) before making the repository
public. `CITATION.cff` contains placeholders to complete.
