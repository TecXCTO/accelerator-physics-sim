! [Accelerator Physics & L1 Trigger Simulation Banner](./assets/banner.jpg)
[![CI Status](https://github.com)](https://github.com)
[![Streamlit App](https://streamlit.io)](https://streamlit.io)
[![Wiki Docs](https://shields.io)](https://github.com)

[![CI Status](https://github.com)](https://github.com)
[![Streamlit App](https://streamlit.io)](https://streamlit.app)
[![Wiki Docs](https://shields.io)](https://github.com)

# Accelerator Physics & L1 Trigger Simulation (`accelerator-physics-sim`)

A lightweight Python modeling suite for next-generation high-energy physics collider engineering:
1. **REBCO High-Temperature Superconducting (HTS) Quench Solver (`src/quench_solver.py`)**: Solves the coupled 1D adiabatic heat-balance and inductive current-decay ODEs to evaluate hotspot temperature evolution, MIITs limits, and CLIQ/dump-resistor protection thresholds.
2. **FPGA-Style Fixed-Point L1 Track Finder (`src/l1_track_finder.py`)**: Simulates hardware-level 40 MHz track reconstruction using a quantized 2D Hough Transform road-finder followed by a Q6.12 fixed-point linearized Kalman Filter with BRAM-equivalent inverse-covariance lookup.

## Quickstart
```bash
git clone https://github.com/TecXCTO/accelerator-physics-sim.git
cd accelerator-physics-sim
pip install -r requirements.txt

# Run simulations
python -m src.quench_solver
python -m src.l1_track_finder

# Run unit tests
pytest -v
# Run 
streamlit run app.py
```




# accelerator-physics-sim
This production-structured repository combines superconducting magnet quench modeling with an FPGA-style fixed-point L1 track-finder simulation.

```

accelerator-physics-sim/
├── README.md
├── requirements.txt
├── configs/
│   ├── magnet_rebco.yaml
│   └── tracker_geometry.yaml
├── src/
│   ├── __init__.py
│   ├── quench_solver.py       # 1D thermal-electromagnetic MIITs & CLIQ solver
│   └── l1_track_finder.py     # Quantized Hough Transform + 18-bit fixed-point Kalman Filter
└── tests/
    └── test_solvers.py
    
```
