# Modified-equation-informed solution-discrepancy signatures detect hidden stabilization changes in convective heat-transfer solvers

*International Communications in Heat and Mass Transfer*, 2026 · [Paper](https://doi.org/10.1016/j.icheatmasstransfer.2026.112849) · Releases [v1.0.0](https://github.com/arnavgarg233/solver-forensics/releases/tag/v1.0.0), [v1.1.0](https://github.com/arnavgarg233/solver-forensics/releases/tag/v1.1.0)

Every consistent discretization solves a nearby modified equation whose leading correction terms are fixed by the scheme. The residual between a solver's output and a reference therefore carries a fingerprint of which scheme produced it. This repository recovers that fingerprint, attributes the scheme, and uses negative controls (initial condition and noise, grid resolution, physical dispersion) to show when the attribution is admissible as evidence. A single passive snapshot cannot separate a grid change from a scheme change; an active convergence-rate query removes that confound.

## Install

```bash
pip install -r requirements.txt
```

CPU-only, tested on macOS / Apple Silicon and Linux with Python 3.10.20 and the exact package versions in `requirements.txt`. Fixed in-script seeds make each pinned-environment run deterministic.

## Reproduce

```bash
python src/attribution/coefficient_attribution.py   # any experiment runs standalone
python src/audit/audit_2d.py                         # 2D audit
python scripts/make_figures.py                       # regenerate the paper figures

python src/audit/library_multires_audit.py                  # py-pde integrator audit
python src/thermal/thermal_mesh_sensitivity.py --cache      # working-mesh sensitivity
python src/thermal/structured_noise_extended.py --cache     # structured-noise limits
python src/battery/battery_coupling_sensitivity.py --cache  # conjugate-coupling map
python src/external/openfoam_3d_audit.py --mode full        # OpenFOAM 3D transient
python src/external/openfoam_turbulent_audit.py --mode full # OpenFOAM k-omega SST
```

Each script fixes its protocol and thresholds before computing any outcome and writes a table or JSON report. The two OpenFOAM audits need Docker: they pull a container pinned by image digest, stop if the image or solver version does not match, and parse the discretization scheme back out of each generated case.

## Use it on your own solver

```bash
pip install -e .          # or: pip install git+https://github.com/arnavgarg233/solver-forensics
```

```python
import solver_forensics as sf

# one field -> its modified-equation fingerprint (unit coefficient direction)
fp = sf.signature(u_solver, u_ref, dx=L/N)          # periodic fields on a uniform grid

# attribute a scheme across initial conditions, with a built-in permutation floor
result = sf.audit({
    "scheme_A": [(uA[i], uref[i]) for i in range(n_ic)],   # one (solver, reference) pair per IC
    "scheme_B": [(uB[i], uref[i]) for i in range(n_ic)],
}, dx=L/N)
# {'accuracy': 0.99, 'permutation_floor': 0.50, 'margin': 0.49, 'admissible': True}
```

`audit` reports cross-validated (GroupKFold by initial condition) attribution accuracy against its label-permutation floor.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/attribution`, `src/robustness` | the signature, and harder regimes (nonlinear, dispersive, production schemes) |
| `src/audit`, `src/limits` | 1D/2D, `py-pde`, SUPG audits; where attribution holds and the active-query repairs |
| `src/mechanics`, `src/baselines` | elastic wave and unstructured FEM; comparison with sparse (SITE-style) recovery |
| `figures/`, `results/tables/` | paper figures and run-of-record metrics (CSV) |

## Citation

```bibtex
@article{garg2026modified,
  title   = {Modified-equation-informed solution-discrepancy signatures detect hidden stabilization changes in convective heat-transfer solvers},
  author  = {Garg, Arnav},
  journal = {International Communications in Heat and Mass Transfer},
  year    = {2026},
  doi     = {10.1016/j.icheatmasstransfer.2026.112849},
  url     = {https://doi.org/10.1016/j.icheatmasstransfer.2026.112849},
}
```

## License

MIT, see [LICENSE](LICENSE).
