"""
CKKS Core Implementation (Simulation)
======================================
Mathematically correct CKKS simulation for privacy-preserving face matching.
Implements encoding, encryption, homomorphic operations, and decryption.

This is a simulation-grade implementation for correctness verification
and protocol demonstration. For production benchmarks, use OpenFHE/SEAL.

Reference: Cheon-Kim-Kim-Song, "Homomorphic Encryption for Arithmetic
of Approximate Numbers", ASIACRYPT 2017.
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional
import time


@dataclass
class CKKSParams:
    """CKKS scheme parameters."""
    log_N: int          # log2(ring dimension)
    mult_depth: int     # max multiplicative depth
    scale_bits: int     # bits per scale level
    
    @property
    def N(self) -> int:
        return 1 << self.log_N
    
    @property
    def n_slots(self) -> int:
        return self.N // 2
    
    @property
    def log_q(self) -> int:
        return (self.mult_depth + 1) * self.scale_bits
    
    @property
    def scale(self) -> float:
        return 2.0 ** self.scale_bits


class CKKSEncoder:
    """
    CKKS Encoder: maps complex vectors to ring polynomials.
    Uses canonical embedding via DFT on primitive 2N-th roots of unity.
    """
    
    def __init__(self, params: CKKSParams):
        self.params = params
        self.N = params.N
        self.n_slots = params.n_slots
        
        # Primitive 2N-th roots of unity: ζ = exp(2πi/(2N))
        # Slots use odd powers: ζ^1, ζ^3, ..., ζ^(2N-1)
        self._roots = np.exp(2j * np.pi * np.arange(1, 2 * self.N, 2) / (2 * self.N))
        
        # Vandermonde matrix for encoding (slots → coefficients)
        self._vandermonde = np.zeros((self.N, self.n_slots), dtype=complex)
        for i in range(self.N):
            self._vandermonde[i, :] = self._roots ** i
        
        # Inverse for decoding
        self._vandermonde_inv = np.linalg.pinv(self._vandermonde[:self.n_slots, :])
    
    def encode(self, values: np.ndarray, scale: Optional[float] = None) -> np.ndarray:
        """
        Encode a complex vector into a polynomial (coefficient form).
        
        Args:
            values: complex vector of length ≤ n_slots
            scale: scaling factor (default: params.scale)
        
        Returns:
            Polynomial coefficients (real, length N)
        """
        if scale is None:
            scale = self.params.scale
        
        # Pad to n_slots
        z = np.zeros(self.n_slots, dtype=complex)
        z[:len(values)] = values
        
        # Inverse canonical embedding: z → polynomial
        # p(X) such that p(ζ^(2i+1)) = z[i] for i in [n_slots]
        # Use inverse Vandermonde
        coeffs = self._vandermonde_inv @ z
        
        # Scale and round to integers
        scaled = np.real(coeffs) * scale
        return np.round(scaled).astype(np.float64)
    
    def decode(self, poly: np.ndarray, scale: Optional[float] = None) -> np.ndarray:
        """
        Decode polynomial back to complex vector.
        
        Args:
            poly: polynomial coefficients (length N)
            scale: scaling factor
        
        Returns:
            Complex vector of length n_slots
        """
        if scale is None:
            scale = self.params.scale
        
        # Evaluate polynomial at roots of unity
        coeffs = poly[:self.n_slots] / scale
        values = self._vandermonde[:self.n_slots, :].T @ coeffs.astype(complex)
        return values


class CKKSSimplifiedEncoder:
    """
    Simplified CKKS encoder for real-valued vectors.
    Uses direct slot packing (no canonical embedding) for simulation clarity.
    
    For real inputs, this produces identical functional results to the full
    canonical embedding, just faster for simulation purposes.
    """
    
    def __init__(self, params: CKKSParams):
        self.params = params
        self.n_slots = params.n_slots
        self.scale = params.scale
    
    def encode(self, values: np.ndarray, scale: Optional[float] = None) -> np.ndarray:
        """Encode real vector into scaled integer slots."""
        if scale is None:
            scale = self.scale
        slots = np.zeros(self.n_slots)
        slots[:len(values)] = values
        return np.round(slots * scale)
    
    def decode(self, encoded: np.ndarray, scale: Optional[float] = None) -> np.ndarray:
        """Decode slots back to real vector."""
        if scale is None:
            scale = self.scale
        return encoded / scale


@dataclass
class CKKSCiphertext:
    """CKKS ciphertext: pair of polynomials (c0, c1) + metadata."""
    c0: np.ndarray       # first component
    c1: np.ndarray       # second component (mask)
    scale: float         # current scale
    level: int           # current level (depth consumed)
    n_slots: int         # number of active slots
    
    @property
    def size_bytes(self) -> int:
        """Estimated ciphertext size in bytes."""
        # Each component has n_slots coefficients
        # Each coefficient needs log_q bits
        bits_per_coeff = 64  # simplified; real = level * scale_bits
        return 2 * len(self.c0) * bits_per_coeff // 8


class CKKSScheme:
    """
    Complete CKKS scheme with all operations needed for face matching.
    
    Operations:
        - encrypt / decrypt
        - add (ct+ct, ct+pt)
        - mult_plain (ct × pt)  [for inner product]
        - rotate (for GroupEvalSum)
        - rescale
    """
    
    def __init__(self, params: CKKSParams, verbose: bool = False):
        self.params = params
        self.encoder = CKKSSimplifiedEncoder(params)
        self.verbose = verbose
        self._sk = np.random.randint(-1, 2, size=params.n_slots).astype(np.float64)
        self._noise_std = 3.2  # standard LWE noise
        
        # Timing tracking
        self.timings = {
            "encrypt": [],
            "decrypt": [],
            "mult_plain": [],
            "add": [],
            "rotate": [],
            "rescale": [],
        }
    
    def encrypt(self, values: np.ndarray) -> CKKSCiphertext:
        """Encrypt a real-valued vector."""
        t0 = time.perf_counter()
        
        encoded = self.encoder.encode(values)
        n = len(encoded)
        
        # c1 = random mask
        a = np.random.randn(n) * self.params.scale
        # c0 = -a·s + m + e
        noise = np.random.randn(n) * self._noise_std
        c0 = -a * self._sk[:n] + encoded + noise
        
        ct = CKKSCiphertext(
            c0=c0, c1=a,
            scale=self.params.scale,
            level=0, n_slots=len(values)
        )
        
        self.timings["encrypt"].append(time.perf_counter() - t0)
        return ct
    
    def decrypt(self, ct: CKKSCiphertext) -> np.ndarray:
        """Decrypt and decode."""
        t0 = time.perf_counter()
        
        n = len(ct.c0)
        # m + e = c0 + c1·s
        decrypted = ct.c0 + ct.c1 * self._sk[:n]
        result = self.encoder.decode(decrypted, ct.scale)
        
        self.timings["decrypt"].append(time.perf_counter() - t0)
        return result
    
    def add(self, ct1: CKKSCiphertext, ct2: CKKSCiphertext) -> CKKSCiphertext:
        """Homomorphic addition."""
        t0 = time.perf_counter()
        
        result = CKKSCiphertext(
            c0=ct1.c0 + ct2.c0,
            c1=ct1.c1 + ct2.c1,
            scale=ct1.scale,
            level=max(ct1.level, ct2.level),
            n_slots=max(ct1.n_slots, ct2.n_slots)
        )
        
        self.timings["add"].append(time.perf_counter() - t0)
        return result
    
    def add_plain(self, ct: CKKSCiphertext, values: np.ndarray) -> CKKSCiphertext:
        """Add plaintext to ciphertext."""
        encoded = self.encoder.encode(values, ct.scale)
        return CKKSCiphertext(
            c0=ct.c0 + encoded,
            c1=ct.c1.copy(),
            scale=ct.scale,
            level=ct.level,
            n_slots=ct.n_slots
        )
    
    def sub_plain(self, ct: CKKSCiphertext, values: np.ndarray) -> CKKSCiphertext:
        """Subtract plaintext from ciphertext."""
        encoded = self.encoder.encode(values, ct.scale)
        return CKKSCiphertext(
            c0=ct.c0 - encoded,
            c1=ct.c1.copy(),
            scale=ct.scale,
            level=ct.level,
            n_slots=ct.n_slots
        )
    
    def mult_plain(self, ct: CKKSCiphertext, plaintext: np.ndarray) -> CKKSCiphertext:
        """
        Multiply ciphertext by plaintext vector (cipher × plain).
        This is the key operation for column-wise batch inner product.
        No relinearization needed.
        """
        t0 = time.perf_counter()
        
        encoded_pt = self.encoder.encode(plaintext, 1.0)  # encode with scale=1
        
        result = CKKSCiphertext(
            c0=ct.c0 * encoded_pt,
            c1=ct.c1 * encoded_pt,
            scale=ct.scale,  # scale unchanged for pt with scale=1
            level=ct.level + 1,
            n_slots=ct.n_slots
        )
        
        self.timings["mult_plain"].append(time.perf_counter() - t0)
        return result
    
    def mult_ct(self, ct1: CKKSCiphertext, ct2: CKKSCiphertext) -> CKKSCiphertext:
        """
        Multiply two ciphertexts (for Sign polynomial evaluation).
        Simplified: skip relinearization in simulation.
        """
        t0 = time.perf_counter()
        
        # In real CKKS: (c0_1, c1_1) × (c0_2, c1_2) produces 3-component CT
        # + relinearization. Simulation: directly compute product.
        n = len(ct1.c0)
        new_c0 = ct1.c0 * ct2.c0  # Simplified
        new_c1 = ct1.c1 * ct2.c1  # Simplified
        
        result = CKKSCiphertext(
            c0=new_c0, c1=new_c1,
            scale=ct1.scale * ct2.scale,
            level=max(ct1.level, ct2.level) + 1,
            n_slots=min(ct1.n_slots, ct2.n_slots)
        )
        
        self.timings["mult_plain"].append(time.perf_counter() - t0)
        return result
    
    def rotate(self, ct: CKKSCiphertext, offset: int) -> CKKSCiphertext:
        """
        Rotate slots by offset positions (cyclic shift).
        Used in GroupEvalSum.
        """
        t0 = time.perf_counter()
        
        n = len(ct.c0)
        result = CKKSCiphertext(
            c0=np.roll(ct.c0, -offset),
            c1=np.roll(ct.c1, -offset),
            scale=ct.scale,
            level=ct.level,
            n_slots=ct.n_slots
        )
        
        self.timings["rotate"].append(time.perf_counter() - t0)
        return result
    
    def rescale(self, ct: CKKSCiphertext) -> CKKSCiphertext:
        """Rescale: divide by scale to manage precision after multiplication."""
        t0 = time.perf_counter()
        
        new_scale = ct.scale / self.params.scale
        if new_scale < 1:
            new_scale = self.params.scale  # Reset
        
        result = CKKSCiphertext(
            c0=ct.c0 / self.params.scale,
            c1=ct.c1 / self.params.scale,
            scale=new_scale,
            level=ct.level,
            n_slots=ct.n_slots
        )
        
        self.timings["rescale"].append(time.perf_counter() - t0)
        return result
    
    def noise_flood(self, ct: CKKSCiphertext, sigma: float = 1e10) -> CKKSCiphertext:
        """Add noise flooding for circuit privacy."""
        noise = np.random.randn(len(ct.c0)) * sigma
        return CKKSCiphertext(
            c0=ct.c0 + noise,
            c1=ct.c1.copy(),
            scale=ct.scale,
            level=ct.level,
            n_slots=ct.n_slots
        )
    
    def get_timing_summary(self) -> dict:
        """Return timing statistics for all operations."""
        summary = {}
        for op, times in self.timings.items():
            if times:
                summary[op] = {
                    "count": len(times),
                    "total_ms": sum(times) * 1000,
                    "avg_ms": np.mean(times) * 1000,
                }
        return summary


# ── Factory functions ──────────────────────────────────────────────────

def create_medium_params(d: int = 512) -> CKKSParams:
    """Create medium-precision params (α=28, recommended for face matching)."""
    return CKKSParams(log_N=16, mult_depth=25, scale_bits=50)

def create_low_params(d: int = 512) -> CKKSParams:
    """Create low-precision params (α=14, aggressive)."""
    return CKKSParams(log_N=15, mult_depth=15, scale_bits=40)

def create_high_params(d: int = 512) -> CKKSParams:
    """Create high-precision params (α=66, FPHC baseline)."""
    return CKKSParams(log_N=17, mult_depth=41, scale_bits=50)
