# Attribution and model naming

The faculty advisor suggested studying the Mamba sequence-model family, and the student team designed a simplified recurrent state-space-inspired block for the competition dataset.

The conceptual reference is:

> Gu, A., & Dao, T. (2023). Mamba: Linear-Time Sequence Modeling with Selective State Spaces. arXiv:2312.00752. https://arxiv.org/abs/2312.00752

This repository does not include or claim to implement the official `mamba_ssm` package. `MambaInspiredBlock` combines a depthwise temporal convolution, a learned recurrent decay, gating, normalization, and residual connections. Descriptions deliberately use “Mamba-inspired” rather than “Mamba implementation.”

Competition task and rules: <https://imbd2025.thu.edu.tw/>
