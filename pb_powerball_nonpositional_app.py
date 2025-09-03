# Powerball Winner Profiler (Non‑Positional)
# — derives digit tendencies from recent winners (no per‑position stats)
# You paste your recent Powerball winners; the app builds:
#   • Digit distributions (tens & ones) for white balls and the red Powerball
#   • Per‑number weights for 1..69 (white) and 1..26 (PB) using tens×ones independence
#   • Percentile bands for SUM and RANGE from the seed window
#   • Candidate 5‑number sets from the top‑K weighted whites (optional band filters)
#   • Top PB suggestions
# No external files needed.

import itertools as it
import io
import math
import re
from collections import Counter
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Powerball Winner Profiler (Non‑Positional)", layout="wide")
st.title("Powerball Winner Profiler — Non‑Positional")
st.caption("Paste your recent winners. We’ll learn digit tendencies (tens/ones) and build a weighted pool — no per‑position matrices required.")

# -------------------------
# Parsing helpers
# -------------------------
NumSet = Tuple[Tuple[int, int, int, int, int], Optional[int]]

NUM_RE = re.compile(r"\d+")


def parse_draws(text: str) -> List[NumSet]:
    """Parse flexible input of Powerball winners.
    Accepts lines like any of:
      01-16-21-47-60, Powerball: 05
      1 16 21 47 60 5
      1,16,21,47,60 | 5
    Returns list of (five_sorted, powerball_or_None)
    """
    rows: List[NumSet] = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        nums = [int(x) for x in NUM_RE.findall(line)]
        if len(nums) < 5:
            continue
        whites = tuple(sorted(nums[:5]))
        pb = nums[5] if len(nums) >= 6 else None
        # basic validation
        if any(n < 1 or n > 69 for n in whites):
            continue
        if pb is not None and not (1 <= pb <= 26):
            pb = None
        rows.append((whites, pb))
    return rows


def flatten_whites(rows: List[NumSet]) -> List[int]:
    out: List[int] = []
    for whites, _ in rows:
        out.extend(list(whites))
    return out


# -------------------------
# Digit models (non‑positional)
# -------------------------

def tens_digit(n: int) -> int:
    return n // 10


def ones_digit(n: int) -> int:
    return n % 10


def digit_weights_whites(whites: List[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Return (tens_w, ones_w) as probability vectors.
    Laplace smoothing to avoid zeros. Tens bins 0..6, ones bins 0..9.
    """
    tens_bins = np.zeros(7, dtype=float) + 1.0  # smoothing
    ones_bins = np.zeros(10, dtype=float) + 1.0
    for n in whites:
        tens_bins[tens_digit(n)] += 1
        ones_bins[ones_digit(n)] += 1
    tens_w = tens_bins / tens_bins.sum()
    ones_w = ones_bins / ones_bins.sum()
    return tens_w, ones_w


def per_number_weights_whites(tens_w: np.ndarray, ones_w: np.ndarray) -> np.ndarray:
    """Score each n in 1..69 as P(tens)×P(ones). Normalize to sum 1."""
    w = np.zeros(70, dtype=float)  # index by n
    for n in range(1, 70):
        w[n] = tens_w[tens_digit(n)] * ones_w[ones_digit(n)]
    if w.sum() > 0:
        w /= w.sum()
    return w


def digit_weights_pb(pbs: List[int]) -> Tuple[np.ndarray, np.ndarray]:
    """PB tens bins 0..2, ones bins 0..9 with smoothing."""
    tens_bins = np.zeros(3, dtype=float) + 1.0
    ones_bins = np.zeros(10, dtype=float) + 1.0
    for n in pbs:
        tens_bins[tens_digit(n)] += 1
        ones_bins[ones_digit(n)] += 1
    return tens_bins / tens_bins.sum(), ones_bins / ones_bins.sum()


def per_number_weights_pb(tens_w: np.ndarray, ones_w: np.ndarray) -> np.ndarray:
    w = np.zeros(27, dtype=float)
    for n in range(1, 27):
        w[n] = tens_w[tens_digit(n)] * ones_w[ones_digit(n)]
    if w.sum() > 0:
        w /= w.sum()
    return w


# -------------------------
# Bands from history window
# -------------------------

def sum_and_range(whites: Tuple[int, int, int, int, int]) -> Tuple[int, int]:
    s = sum(whites)
    r = whites[-1] - whites[0]
    return s, r


def percentile_band(series: np.ndarray, lo_q: float, hi_q: float) -> Tuple[int, int]:
    lo = int(np.floor(np.quantile(series, lo_q)))
    hi = int(np.ceil(np.quantile(series, hi_q)))
    return lo, hi


# -------------------------
# Candidate generation
# -------------------------

def top_numbers_from_weights(w: np.ndarray, k: int) -> List[int]:
    idxs = np.argsort(w[1:])[-k:][::-1]  # ignore index 0
    return [int(i) + 1 for i in idxs]


def combos_from_top_numbers(top_nums: List[int], w: np.ndarray, max_list: int,
                            band_sum: Optional[Tuple[int, int]] = None,
                            band_range: Optional[Tuple[int, int]] = None) -> List[Tuple[Tuple[int, ...], float]]:
    """Enumerate combinations from a small top set (e.g., 12–22 numbers).
       Returns top `max_list` by multiplicative weight, optionally band‑filtered.
    """
    cand: List[Tuple[Tuple[int, ...], float]] = []
    for comb in it.combinations(top_nums, 5):
        s, r = sum_and_range(tuple(sorted(comb)))
        if band_sum and not (band_sum[0] <= s <= band_sum[1]):
            continue
        if band_range and not (band_range[0] <= r <= band_range[1]):
            continue
        score = 1.0
        for n in comb:
            score *= w[n]
        cand.append((tuple(sorted(comb)), score))
    cand.sort(key=lambda x: x[1], reverse=True)
    return cand[:max_list]


# -------------------------
# Sidebar — inputs
# -------------------------
with st.sidebar:
    st.subheader("Seed winners")
    seed_text = st.text_area(
        "Paste recent Powerball winners (oldest → newest)",
        height=220,
        placeholder=(
            "Examples (any mix allowed):\n"
            "01-16-21-47-60, Powerball: 05\n"
            "07 10 21 33 59 20\n"
            "8,42,46,48,53 | 22\n"
        ),
    )
    lookback = st.number_input("Use last N draws", min_value=5, max_value=60, value=14, step=1)

    st.markdown("---")
    st.subheader("Percentile bands")
    band_choice = st.selectbox("Band window", ["P10–P90", "P15–P85", "P20–P80"], index=0)
    lo_q, hi_q = {"P10–P90": (0.10, 0.90), "P15–P85": (0.15, 0.85), "P20–P80": (0.20, 0.80)}[band_choice]
    use_sum_band = st.checkbox("Keep SUM in band", value=True)
    use_range_band = st.checkbox("Keep RANGE in band", value=True)

    st.markdown("---")
    st.subheader("Candidate pool size")
    top_k_nums = st.slider("Top‑K whites to consider", min_value=10, max_value=30, value=18, step=1)
    list_top = st.slider("List top N candidate sets", min_value=50, max_value=500, value=200, step=50)

# -------------------------
# Build model from seeds
# -------------------------
rows = parse_draws(seed_text)
if not rows:
    st.info("Paste winners in the sidebar to begin.")
    st.stop()

rows = rows[-int(lookback):]
white_flat = flatten_whites(rows)
pb_list = [pb for _, pb in rows if pb is not None]

st.success(f"Loaded {len(rows)} draw(s) → {len(white_flat)} white numbers, {len(pb_list)} PB values.")

# Digit weights and per‑number weights (whites)
t_w, o_w = digit_weights_whites(white_flat)
white_w = per_number_weights_whites(t_w, o_w)

# PB weights
if pb_list:
    pt_w, po_w = digit_weights_pb(pb_list)
    pb_w = per_number_weights_pb(pt_w, po_w)
else:
    pt_w = np.ones(3) / 3.0
    po_w = np.ones(10) / 10.0
    pb_w = np.ones(27) / 26.0

# Bands from window
sums = np.array([sum_and_range(w)[0] for w, _ in rows], dtype=int)
rngs = np.array([sum_and_range(w)[1] for w, _ in rows], dtype=int)

sum_band = percentile_band(sums, lo_q, hi_q)
range_band = percentile_band(rngs, lo_q, hi_q)

# -------------------------
# Display — diagnostics
# -------------------------
colA, colB = st.columns(2)
with colA:
    st.markdown("### White‑ball digit weights")
    st.write({"tens 0..6": [round(x, 4) for x in t_w.tolist()]})
    st.write({"ones 0..9": [round(x, 4) for x in o_w.tolist()]})
with colB:
    st.markdown("### Powerball digit weights")
    st.write({"tens 0..2": [round(x, 4) for x in pt_w.tolist()]})
    st.write({"ones 0..9": [round(x, 4) for x in po_w.tolist()]})

colC, colD = st.columns(2)
with colC:
    st.markdown("### Bands (from window)")
    st.write({"SUM": sum_band, "RANGE": range_band})
with colD:
    st.markdown("### Top‑weighted white numbers")
    top_whites = top_numbers_from_weights(white_w, top_k_nums)
    st.write(
        ", ".join([f"{n:02d}({white_w[n]*100:.2f}%)" for n in top_whites])
    )

# -------------------------
# Candidate enumeration (white sets) + PB suggestions
# -------------------------
apply_sum = sum_band if use_sum_band else None
apply_rng = range_band if use_range_band else None

cands = combos_from_top_numbers(top_whites, white_w, list_top, band_sum=apply_sum, band_range=apply_rng)

st.markdown("---")
st.markdown("## Candidate 5‑number white‑ball sets (weighted by digit model)")
if not cands:
    st.warning("No candidates after band filters. Loosen bands or increase Top‑K.")
else:
    for comb, score in cands:
        st.write(f"**{'-'.join(f'{n:02d}' for n in comb)}** — weight {score*100:.4f}%")

# PB suggestions
st.markdown("---")
st.markdown("## Top Powerball suggestions")
order_pb = np.argsort(pb_w[1:])[::-1]
show_n_pb = 15
st.write(
    ", ".join([f"{int(i)+1:02d}({pb_w[int(i)+1]*100:.2f}%)" for i in order_pb[:show_n_pb]])
)

# -------------------------
# Downloads
# -------------------------
def df_candidates() -> pd.DataFrame:
    rows = []
    for comb, score in cands:
        rows.append({
            "white_set": "-".join(f"{n:02d}" for n in comb),
            "weight": score,
            "sum": sum(comb),
            "range": comb[-1] - comb[0],
        })
    return pd.DataFrame(rows)

if cands:
    df = df_candidates()
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download candidates (CSV)", csv_bytes, file_name="pb_nonpos_candidates.csv", mime="text/csv")

    txt = "\n".join(df["white_set"].tolist())
    st.download_button("Download white sets (TXT)", txt, file_name="pb_nonpos_whites.txt", mime="text/plain")

# Notes
st.markdown("---")
st.caption(
    "Notes: We assume tens×ones independence to weight each number. Candidate enumeration uses the top‑K weighted whites and optional SUM/RANGE bands from your lookback window."
)
