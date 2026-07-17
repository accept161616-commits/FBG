"""
Multi-scale Fourier embedding for FBG-PhysNet.

I lift the scalar FBG readout into a 129-D feature (raw + 64 sin/cos harmonics)
before the dual-branch RWKV-7 stacks.
"""

import torch
import torch.nn as nn
import math
from typing import Optional


class FourierFeatureEmbedding(nn.Module):
    """
    Random Fourier feature embedding.

    Parameters
    ----------
    input_dim : int
        Dimensionality of input signal.
    num_frequencies : int
        Number of frequency components F.  Output dim = 2F (+input_dim if include_input).
    sigma : float
        Standard deviation of the random frequency matrix B.
    include_input : bool
        Whether to concatenate the original input to the features.
    learnable : bool
        If True, allows B to be fine-tuned during training.
    """

    def __init__(
        self,
        input_dim: int = 1,
        num_frequencies: int = 64,
        sigma: float = 10.0,
        include_input: bool = True,
        learnable: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_frequencies = num_frequencies
        self.include_input = include_input

        B = torch.randn(num_frequencies, input_dim) * sigma
        if learnable:
            self.B = nn.Parameter(B)
        else:
            self.register_buffer("B", B)

    @property
    def output_dim(self) -> int:
        d = 2 * self.num_frequencies
        if self.include_input:
            d += self.input_dim
        return d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (*, input_dim)

        Returns
        -------
        features : (*, output_dim)
        """
        proj = 2.0 * math.pi * (x @ self.B.T)  # (*, F)
        features = torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)  # (*, 2F)
        if self.include_input:
            features = torch.cat([x, features], dim=-1)
        return features


class MultiScaleFourierEmbedding(nn.Module):
    """
    Multi-scale Fourier embedding that concatenates features from
    multiple σ values, capturing both low-freq thermal drift and
    high-freq mechanical transients simultaneously.

    Parameters
    ----------
    input_dim : int
    num_frequencies_per_scale : int
    sigmas : list[float]
        List of scale values.  Default: [1.0, 5.0, 10.0, 50.0].
    include_input : bool
    """

    def __init__(
        self,
        input_dim: int = 1,
        num_frequencies_per_scale: int = 16,
        sigmas: list[float] | None = None,
        include_input: bool = True,
    ):
        super().__init__()
        if sigmas is None:
            sigmas = [1.0, 5.0, 10.0, 50.0]

        self.embeddings = nn.ModuleList()
        for s in sigmas:
            self.embeddings.append(
                FourierFeatureEmbedding(
                    input_dim, num_frequencies_per_scale, s,
                    include_input=False, learnable=False,
                )
            )
        self.include_input = include_input
        self.input_dim = input_dim
        self._n_scales = len(sigmas)
        self._freq_per_scale = num_frequencies_per_scale

    @property
    def output_dim(self) -> int:
        d = self._n_scales * 2 * self._freq_per_scale
        if self.include_input:
            d += self.input_dim
        return d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = [emb(x) for emb in self.embeddings]
        if self.include_input:
            parts = [x] + parts
        return torch.cat(parts, dim=-1)


class TemporalPositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for time-series inputs,
    similar to Transformer PE but with physically meaningful frequencies
    tied to expected signal bandwidths.

    Parameters
    ----------
    d_model : int
        Model dimension.
    max_len : int
        Maximum sequence length.
    base_freq : float
        Base frequency in Hz (related to sampling rate).
    """

    def __init__(self, d_model: int, max_len: int = 4096, base_freq: float = 1000.0):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(base_freq * 2.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[:d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, D). Returns x + PE[:, :L, :]."""
        return x + self.pe[:, :x.size(1), :x.size(2)]


if __name__ == "__main__":
    emb = FourierFeatureEmbedding(input_dim=1, num_frequencies=64, sigma=10.0)
    x = torch.randn(32, 128, 1)
    y = emb(x)
    print(f"FourierFeature: {x.shape} -> {y.shape} (output_dim={emb.output_dim})")

    ms_emb = MultiScaleFourierEmbedding(input_dim=1, num_frequencies_per_scale=16)
    y2 = ms_emb(x)
    print(f"MultiScale: {x.shape} -> {y2.shape} (output_dim={ms_emb.output_dim})")

    pe = TemporalPositionalEncoding(d_model=128, max_len=1024)
    x3 = torch.randn(2, 128, 128)
    y3 = pe(x3)
    print(f"TemporalPE: {x3.shape} -> {y3.shape}")
    print("Fourier Embedding OK")
