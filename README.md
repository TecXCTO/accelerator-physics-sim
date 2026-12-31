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
