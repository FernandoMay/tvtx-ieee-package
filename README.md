# TVTX — Adaptive Signal Optimization for Next-Generation TV Transmission

**Author:** Fernando May Fuentes  
**Institutions:** IPN UPIITA Mexico / Beihang University, Beijing  
**Contact:** fmayf1500@alumno.ipn.mx  

## Overview

This package investigates adaptive signal optimization and protocol design for next-generation TV transmission systems (ATSC 3.0, DVB-T2) operating in dynamic interference environments. We propose a three-tier adaptive framework combining:

1. **Adaptive Modulation and Coding (AMC)** — dynamic selection of BPSK/QPSK/16QAM/64QAM/256QAM with LDPC coding rates
2. **Reinforcement Learning (RL)** — Q-learning agent that optimizes parameter selection for maximum QoE
3. **Dynamic Channel Modeling** — time-varying SNR with co-channel, adjacent, impulsive, and malicious jamming interference

## Key Results

| Metric | Static (64QAM 3/4) | Adaptive AMC | Adaptive + RL |
|---|---|---|---|
| **Average MOS** | 3.13 | 3.10 | **4.16** |
| **Throughput** | 26.5 Mbps | **32.1 Mbps** | 9.5 Mbps |
| **BER** | 1.0e-3 | 1.1e-3 | **2.5e-4** |

The RL-based approach achieves **33% higher MOS** compared to static configuration, with 4x lower BER, at the cost of reduced throughput — demonstrating the fundamental trade-off between reliability and spectral efficiency in dynamic interference environments.

## Repository Structure

```
tvtx_ieee_package/
├── simulator/
│   └── tvtx_simulator.py    # NumPy-only simulation framework
├── figures/
│   └── metrics.json          # Simulation results (JSON)
├── paper/
│   ├── en/                   # English IEEE paper (LaTeX)
│   └── zh/                   # Chinese IEEE paper (LaTeX)
├── pres/
│   ├── en/                   # English presentation
│   └── zh/                   # Chinese presentation
└── README.md
```

## Courses Applied

- **Sistema moderno de comunicación de imágenes** (Liu Rongke)
- **Tecnología moderna de procesamiento de señales** (Sun Guoliang)
- **Principios de comunicación y redes de comunicación** (Liu Kai)
- **Seguridad de la red de comunicaciones** (Wang Jingjing)
- **Métodos de optimización inteligentes** (Lu Hui)

## Running the Simulator

```bash
cd simulator
python tvtx_simulator.py
```

Requires: Python 3.8+ with NumPy (no other dependencies).
