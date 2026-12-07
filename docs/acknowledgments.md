# Acknowledgments and third-party components

| Component | Origin | Licence | How it is used here |
|---|---|---|---|
| EvolveGCN-O / -H models, data loaders, task and split utilities (`original/`, `models/egcn_*.py`, `models/classifier.py`, `configs/original_yaml/`) | Pareja et al., AAAI 2020; github.com/IBM/EvolveGCN (commit 9086906) | Apache-2.0 (`original/LICENSE`) | copied with small documented modifications (see `NOTICE`) |
| Training loop, MAP/MRR, negative sampling (`models/trainer.py`, `evaluation/`) | follow EvolveGCN's `trainer.py`, `logger.py`, `taskers_utils.py` | — | rewritten; semantics and deliberate deviations documented in the file docstrings |
| BGRL (`bgrl/`) | method of Thakoor et al., ICLR 2022 | — | implemented for this project from the paper (lineage: the author's earlier notebooks); no third-party code identified (not compared line by line with the official release) |
| PyTorch, PyTorch Geometric, NumPy, SciPy, pandas, scikit-learn, Matplotlib, PyYAML, pytest | open-source libraries | their own licences | installed dependencies, not redistributed |
| Bitcoin-OTC, Bitcoin-Alpha, AS-733 | SNAP (Kumar et al. 2016, 2018; Leskovec et al. 2005) | research use | downloaded, not redistributed |
| UCI-Message | KONECT `opsahl-ucsocial` (Opsahl & Panzarasa 2009) | research use | downloaded, not redistributed |
| SBM50 | EvolveGCN repository `data/` (commit 8ab8469) | Apache-2.0 (as part of that repository) | redistributed unmodified as release asset v1.0.0, with the licence and NOTICE; also on Software Heritage |

AI assistance (Anthropic's Claude, via Claude Code) was used, as permitted by the course, for implementing and debugging the pipeline code, running and verifying experiments, auditing the code against the report, and preparing this repository and its documentation. Research decisions, experimental design and interpretation are the author's.

## References

- A. Pareja, G. Domeniconi, J. Chen, T. Ma, T. Suzumura, H. Kanezashi, T. Kaler, T. B. Schardl, C. E. Leiserson.
  EvolveGCN: Evolving Graph Convolutional Networks for Dynamic Graphs. AAAI 2020. arXiv:1902.10191.
- S. Thakoor, C. Tallec, M. G. Azar, M. Azabou, E. L. Dyer, R. Munos, P. Veličković, M. Valko.
  Large-Scale Representation Learning on Graphs via Bootstrapping. ICLR 2022. arXiv:2102.06514.
- S. Kumar, F. Spezzano, V. S. Subrahmanian, C. Faloutsos. Edge Weight Prediction in Weighted Signed Networks. ICDM 2016.
- S. Kumar, B. Hooi, D. Makhija, M. Kumar, C. Faloutsos, V. S. Subrahmanian. REV2: Fraudulent User Prediction in Rating Platforms. WSDM 2018.
- J. Leskovec, J. Kleinberg, C. Faloutsos. Graphs over Time: Densification Laws, Shrinking Diameters and Possible Explanations. KDD 2005.
- T. Opsahl, P. Panzarasa. Clustering in Weighted Networks. Social Networks 31(2), 2009.
