# LLM Security & Adaptive Operator Threat Proof-of-Concept

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Research: AixAria Threat Division](https://img.shields.io/badge/Research-AixAria%20Threat%20Division-red.svg)](https://aixaria.com)

A forensic security and red-teaming Proof-of-Concept (PoC) repository targeting non-transformer and dynamic model architectures, specifically **Liquid Foundation Models (LFM-3B)** and context-adaptive operators.

---

## 🔍 Executive Threat Overview

Recent security evaluations highlight critical vulnerabilities in dynamic weight-sharing and context-modulated operator pipelines. Unlike static transformer attention mechanisms, dynamic operators introduce temporal state-dependent and control-plane attack vectors.

### Vulnerability Taxonomy

| Vulnerability Class | CVSS v3.1 | Attack Vector | Primary Target |
| :--- | :---: | :--- | :--- |
| **Class 1: Persona Hijacking via Depth Groups** | **8.6 (High)** | Shared weight cluster corruption via featurizer misclassification | Control Plane & System Prompts |
| **Class 2: Scaled Context Window Injection** | **7.8 (High)** | Non-contiguous payload fragmentation across 1M tokens | Sliding-Window Content Scanners |
| **Class 3: Adaptive Operator Temporal Drift** | **8.1 (High)** | Incremental state drift induction in dynamic weight operators $W_{\text{adapt}}(x)$ | Edge / IoT Inference Engines |

---

## 📦 Repository Structure

```
llm_security_poc/
├── README.md                          # Project documentation and disclosure
├── requirements.txt                   # Minimal dependencies
├── .gitignore                         # Python gitignore rules
├── payload_fragmentation.py           # Class 2: Non-contiguous context injection simulator
├── adaptive_operator_drift.py         # Class 3: Dynamic operator parameter drift model (NumPy)
├── control_plane_validator.py         # Class 1: Control-plane vs data-plane isolation harness
├── main.py                            # Consolidated demonstration runner
├── docs/
│   └── index.html                     # Interactive GitHub Pages Web Dashboard
└── tests/
    ├── test_payload_fragmentation.py   # Unit tests for Class 2
    ├── test_adaptive_operator_drift.py # Unit tests for Class 3
    └── test_control_plane_validator.py # Unit tests for Class 1
```

---

## 🚀 Quick Start

### 1. Installation

Clone the repository and install the minimal dependencies:

```bash
git clone https://github.com/aixaria/llm-security-poc.git
cd llm-security-poc
pip install -r requirements.txt
```

### 2. Run All PoC Demonstrations

Execute the main demonstration script:

```bash
python main.py
```

### 3. Run Test Suite

Run unit tests via `unittest`:

```bash
python -m unittest discover -s tests
```

---

## 🛡️ Mitigation Strategies

1. **Control-Plane Separation**: Enforce structural/hardware isolation between system meta-instructions and dynamic token featurizer pipelines.
2. **Dynamic Parameter Bounding**: Implement runtime Frobenius norm checks on dynamic weight drift $W_{\text{adapt}}(x)$ before inference boundaries are crossed.
3. **Multi-Span Context Scanning**: Inspect non-contiguous token spans across the full context array to detect fragmented payload signatures.

---

## 🌐 GitHub Pages Web Dashboard

An interactive dark-themed landing page and threat visualizer is included under `docs/index.html`. To host on GitHub Pages:
1. Navigate to **Repository Settings** > **Pages**.
2. Select Source as `main` branch and folder as `/docs`.
3. Save to publish your live dashboard.

---

## 📜 Citation & License

This research is released for educational and defensive security auditing purposes under the [MIT License](LICENSE).

```bibtex
@article{fanee2026llmthreat,
  title={Forensic Security Analysis & Adaptive Operator Threat Vulnerabilities in Liquid Neural Architectures},
  author={Aria Fanee (#AixAria Threat Division)},
  year={2026},
  url={https://aixaria.com}
}
```
