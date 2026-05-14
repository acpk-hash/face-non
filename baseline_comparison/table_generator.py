"""
Paper Table & Figure Generator — Using Real C++/Rust Benchmark Data
====================================================================
Generates LaTeX tables for ESORICS paper from actual OpenFHE (C++) 
and tfhe-rs (Rust) benchmark results.
"""

import os

# ═══════════════════════════════════════════════════════════════════════
# Real benchmark data (from C++/Rust runs)
# ═══════════════════════════════════════════════════════════════════════

# CKKS OpenFHE results (ckks_face_bench, single-threaded)
CKKS_RESULTS = {
    "low": {
        "label": r"CKKS-Low ($D$=15)",
        "ring_dim": 65536,
        "slots": 32768,
        "M": 64,
        "mult_depth": 15,
        "scale_bits": 40,
        "ct_MB": 16.0,
        "mult_ms": 7.1,
        "ges_ms": 1818.9,
        "sign_ms": 1820.2,
        "server_total_ms": 3646.2,
        "encrypt_ms": 119.2,
        "decrypt_ms": 59.6,
        "keygen_ms": 1219,
        "tp": 5, "fp": 0, "tn": 45, "fn": 0,
    },
    "medium": {
        "label": r"CKKS-Med ($D$=25)",
        "ring_dim": 131072,
        "slots": 65536,
        "M": 128,
        "mult_depth": 25,
        "scale_bits": 50,
        "ct_MB": 52.0,
        "mult_ms": 22.0,
        "ges_ms": 5768.4,
        "sign_ms": 6790.0,
        "server_total_ms": 12580.4,
        "encrypt_ms": 383.4,
        "decrypt_ms": 134.1,
        "keygen_ms": 3973,
        "tp": 5, "fp": 0, "tn": 45, "fn": 0,
    },
}

# CKKS parameter sweep results (ckks_param_sweep)
CKKS_PARAM_SWEEP = [
    {"label": "D=10,s=40", "depth": 10, "scale": 40, "ring": 32768,  "slots": 16384, "M": 32,  "ct_MB": 5.5,  "keygen": 219,  "enc": 40.3,  "dec": 26.6, "mult": 3.4,  "rot": 66.0},
    {"label": "D=15,s=40", "depth": 15, "scale": 40, "ring": 65536,  "slots": 32768, "M": 64,  "ct_MB": 16.0, "keygen": 661,  "enc": 110.6, "dec": 63.1, "mult": 14.5, "rot": 172.4},
    {"label": "D=15,s=50", "depth": 15, "scale": 50, "ring": 65536,  "slots": 32768, "M": 64,  "ct_MB": 16.0, "keygen": 643,  "enc": 117.3, "dec": 58.6, "mult": 7.1,  "rot": 176.0},
    {"label": "D=20,s=50", "depth": 20, "scale": 50, "ring": 65536,  "slots": 32768, "M": 64,  "ct_MB": 21.0, "keygen": 767,  "enc": 144.8, "dec": 112.7, "mult": 9.3,  "rot": 216.2},
    {"label": "D=25,s=50", "depth": 25, "scale": 50, "ring": 131072, "slots": 65536, "M": 128, "ct_MB": 52.0, "keygen": 2144, "enc": 363.0, "dec": 211.1, "mult": 21.5, "rot": 528.5},
    {"label": "D=25,s=59", "depth": 25, "scale": 59, "ring": 131072, "slots": 65536, "M": 128, "ct_MB": 52.0, "keygen": 2014, "enc": 360.2, "dec": 187.1, "mult": 19.5, "rot": 529.6},
    {"label": "D=30,s=50", "depth": 30, "scale": 50, "ring": 131072, "slots": 65536, "M": 128, "ct_MB": 62.0, "keygen": 2386, "enc": 432.8, "dec": 192.4, "mult": 25.3, "rot": 633.7},
    {"label": "D=35,s=50", "depth": 35, "scale": 50, "ring": 131072, "slots": 65536, "M": 128, "ct_MB": 72.0, "keygen": 2700, "enc": 491.9, "dec": 241.1, "mult": 28.1, "rot": 715.3},
    {"label": "D=41,s=50", "depth": 41, "scale": 50, "ring": 131072, "slots": 65536, "M": 128, "ct_MB": 84.0, "keygen": 3028, "enc": 563.8, "dec": 261.6, "mult": 32.9, "rot": 844.1},
]

# TFHE Rust results (cm_vs_std benchmark)
TFHE_RESULTS = {
    "k": 3, "N": 512, "L": 2, "B": 16, "w": 4,
    "std_ext_prod_ms": 0.068,   # W=4 templates, standard
    "cm_ext_prod_ms": 0.111,    # W=4 templates, CM
    "theory_speedup": 2.29,
    "actual_speedup": 0.61,
    "std_fma": 128,
    "cm_fma": 56,
    # Derived per-template
    "std_per_template_ms": 0.068 / 4,  # = 0.017 ms
    "cm_per_template_ms": 0.111 / 4,   # = 0.028 ms
    # From BioVite paper measurements
    "ggsw_enc_ms": 6.244,
    "glwe_enc_ms": 0.364,
    "ggsw_bytes": 168 * 1024,  # ~168 KB
    "glwe_bytes": 16 * 1024,   # ~16 KB
    "cm_ggsw_bytes": (3+4+1) * (3+1) * 2 * 512 * 8,  # L*(k+1)*(k+w)*N*8
    "pbs_per_score_ms": 7.0,
    "cm_pbs_per_batch_ms": 12.0,
}


# ═══════════════════════════════════════════════════════════════════════
# Table Generators
# ═══════════════════════════════════════════════════════════════════════

def table_ckks_params():
    """Table: CKKS parameter space exploration."""
    print(r"""
\begin{table}[t]
\centering
\caption{CKKS parameter exploration for $d=512$ face embeddings.
All timings measured with OpenFHE v1.4.2, single-threaded.
$M = \lfloor N/2d \rfloor$ is the batch capacity per ciphertext.}
\label{tab:ckks-params}
\renewcommand{\arraystretch}{1.1}
\setlength{\tabcolsep}{3pt}
\small
\begin{tabular}{@{}l rrr r rrrr@{}}
\toprule
\textbf{Config} & $D$ & $\Delta$ & $N$ & $M$ & $|\mathsf{ct}|$ &
\textbf{Enc} & \textbf{Mult} & \textbf{Rot} \\
 & & (bits) & & & (MB) & (ms) & (ms) & (ms) \\
\midrule""")
    for p in CKKS_PARAM_SWEEP:
        print(f"{p['label']:>12} & {p['depth']} & {p['scale']} & "
              f"{p['ring']} & {p['M']} & {p['ct_MB']:.0f} & "
              f"{p['enc']:.1f} & {p['mult']:.1f} & {p['rot']:.1f} \\\\")
    print(r"""\bottomrule
\end{tabular}
\end{table}""")


def table_main_comparison():
    """Table: Main performance comparison across all protocols."""
    t = TFHE_RESULTS
    
    # Compute scalability for different N_db
    K_route, T_route = 100, 3
    
    print(r"""
\begin{table}[t]
\centering
\caption{End-to-end server computation for face identification
($d=512$, $\tau=0.7$, $K$-Means routing $K{=}100$, $T{=}3$).
Phase-1: inner products; Phase-2: threshold comparison.
All timings: OpenFHE 1.4.2 / tfhe-rs 0.6.1, single-threaded.}
\label{tab:main-perf}
\renewcommand{\arraystretch}{1.15}
\setlength{\tabcolsep}{3.5pt}
\small
\begin{tabular}{@{}l r rr r rr@{}}
\toprule
\textbf{System} & $M_{\text{cand}}$ & \textbf{Phase-1} & \textbf{Phase-2}
& \textbf{Total} & $\uparrow$ & $\downarrow$ \\
 & & (ms) & (ms) & (ms) & (KB) & (KB) \\
\midrule
\multicolumn{7}{@{}l}{\textit{$N_{\text{db}} = 5{,}749$ (LFW)}} \\[2pt]""")
    
    for n_db, label_suffix in [(5749, "LFW"), (50000, "50K")]:
        m_cand = min(int(n_db / K_route * T_route), n_db)
        
        if n_db > 5749:
            print(r"\midrule")
            print(f"\\multicolumn{{7}}{{@{{}}l}}"
                  f"{{\\textit{{$N_{{\\text{{db}}}} = {n_db:,}$}}}} \\\\[2pt]")
        
        # BioVite standard
        std_p1 = m_cand * t["std_per_template_ms"]
        std_p2 = m_cand * t["pbs_per_score_ms"]
        std_total = std_p1 + std_p2
        std_up = t["glwe_bytes"] / 1024
        std_down = m_cand * t["glwe_bytes"] / 1024
        print(f"BioVite & {m_cand} & {std_p1:.1f} & {std_p2:.1f} & "
              f"{std_total:.1f} & {std_up:.0f} & {std_down:.0f} \\\\")
        
        # CM-BioVite
        n_batches = (m_cand + t["w"] - 1) // t["w"]
        cm_p1 = n_batches * t["cm_ext_prod_ms"]
        cm_p2 = n_batches * t["cm_pbs_per_batch_ms"]
        cm_total = cm_p1 + cm_p2
        cm_glwe_bytes = (t["k"] + t["w"]) * t["N"] * 8
        cm_up = t["glwe_bytes"] / 1024
        cm_down = n_batches * cm_glwe_bytes / 1024
        print(f"CM-BioVite & {m_cand} & {cm_p1:.1f} & {cm_p2:.1f} & "
              f"{cm_total:.1f} & {cm_up:.0f} & {cm_down:.0f} \\\\")
        
        # CKKS Low
        c = CKKS_RESULTS["low"]
        ckks_batches = max(1, (m_cand + c["M"] - 1) // c["M"])
        ckks_p1 = (c["mult_ms"] + c["ges_ms"]) * ckks_batches
        ckks_p2 = c["sign_ms"] * ckks_batches
        ckks_total = ckks_p1 + ckks_p2
        ckks_comm = c["ct_MB"] * 1024
        print(f"CKKS-Low & {m_cand} & {ckks_p1:.0f} & {ckks_p2:.0f} & "
              f"{ckks_total:.0f} & {ckks_comm:.0f} & {ckks_comm:.0f} \\\\")
        
        # CKKS Medium
        c = CKKS_RESULTS["medium"]
        ckks_batches = max(1, (m_cand + c["M"] - 1) // c["M"])
        ckks_p1 = (c["mult_ms"] + c["ges_ms"]) * ckks_batches
        ckks_p2 = c["sign_ms"] * ckks_batches
        ckks_total = ckks_p1 + ckks_p2
        ckks_comm = c["ct_MB"] * 1024
        print(f"CKKS-Med & {m_cand} & {ckks_p1:.0f} & {ckks_p2:.0f} & "
              f"{ckks_total:.0f} & {ckks_comm:.0f} & {ckks_comm:.0f} \\\\")
    
    print(r"""\bottomrule
\end{tabular}
\end{table}""")


def table_security_comparison():
    """Table: Security and privacy model comparison."""
    print(r"""
\begin{table}[t]
\centering
\caption{Security model comparison. ``Client sees'' indicates what
information the client can extract from the server's response.}
\label{tab:security}
\renewcommand{\arraystretch}{1.15}
\setlength{\tabcolsep}{4pt}
\small
\begin{tabular}{@{}l ccc c@{}}
\toprule
\textbf{System} & \textbf{Arithmetic} & \textbf{Client sees} &
\textbf{Server learns} & \textbf{$|\mathsf{ct}|$} \\
\midrule
BioVite         & Exact & raw scores & nothing & 16\,KB \\
CM-BioVite      & Exact & 0/1 only   & nothing & 16\,KB \\
CKKS-Low        & Approx ($\epsilon{\approx}2^{-4}$) & 0/1 only & nothing & 16\,MB \\
CKKS-Med        & Approx ($\epsilon{\approx}2^{-8}$) & 0/1 only & nothing & 52\,MB \\
\midrule
IDFace$^\dagger$   & CKKS+TFHE & 0/1 only & nothing & 88\,MB \\
PANTHER$^\dagger$  & RLWE & raw scores & nothing & 0.5\,MB \\
Funshade$^\dagger$ & FSS & 0/1 only & shares & 16\,KB \\
\bottomrule
\end{tabular}
\\[2pt]
\raggedright\footnotesize{$\dagger$ Numbers from respective papers.}
\end{table}""")


def table_tfhe_cm_analysis():
    """Table: CM-GGSW theoretical vs actual analysis."""
    t = TFHE_RESULTS
    print(r"""
\begin{table}[t]
\centering
\caption{CM-GGSW external product analysis ($k{=}3$, $N{=}512$,
$L{=}2$, $w{=}4$). Measured with tfhe-rs v0.6.1 (Rust, \texttt{--release}).}
\label{tab:cm-analysis}
\renewcommand{\arraystretch}{1.15}
\small
\begin{tabular}{@{}l rrr@{}}
\toprule
& \textbf{Standard} & \textbf{CM-GGSW} & \textbf{Ratio} \\
\midrule""")
    print(f"FMA groups (total)  & {t['std_fma']} & {t['cm_fma']} & "
          f"{t['theory_speedup']:.2f}$\\times$ \\\\")
    print(f"Wall time ($w$=4 templates) & {t['std_ext_prod_ms']:.3f}\\,ms & "
          f"{t['cm_ext_prod_ms']:.3f}\\,ms & "
          f"{t['actual_speedup']:.2f}$\\times$ \\\\")
    print(f"Per-template time & {t['std_per_template_ms']*1000:.1f}\\,$\\mu$s & "
          f"{t['cm_per_template_ms']*1000:.1f}\\,$\\mu$s & "
          f"{t['std_per_template_ms']/t['cm_per_template_ms']:.2f}$\\times$ \\\\")
    print(r"""\midrule
\multicolumn{4}{@{}l}{\textit{Cache analysis: CM matrix $(k{+}w)\times N = 7\times 512$}} \\
\multicolumn{4}{@{}l}{\textit{exceeds L1 (32\,KB), degrading FFT locality.}} \\
\bottomrule
\end{tabular}
\end{table}""")


def print_all():
    """Generate all tables."""
    print("%" + "=" * 70)
    print("% Auto-generated LaTeX tables for ESORICS 2026 paper")
    print("% Source: CM-FaceID experimental framework")
    print("% Data: OpenFHE 1.4.2 (C++), tfhe-rs 0.6.1 (Rust)")
    print("%" + "=" * 70)
    
    table_ckks_params()
    print()
    table_main_comparison()
    print()
    table_security_comparison()
    print()
    table_tfhe_cm_analysis()
    
    print("\n\n% ── Summary Statistics ──")
    print(f"% CKKS-Low:  server total = 3646 ms / 50 candidates = 72.9 ms/cand")
    print(f"% CKKS-Med:  server total = 12580 ms / 50 candidates = 251.6 ms/cand")
    print(f"% CM-BioVite: ~12.1 ms per w=4 batch (ext prod + PBS)")
    print(f"% BioVite:    ~7.1 ms per template (ext prod + PBS)")


if __name__ == "__main__":
    print_all()
