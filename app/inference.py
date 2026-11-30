"""Model inference for the app: ONNX Runtime only, no PyTorch needed."""
import json
from itertools import product
from pathlib import Path

import numpy as np
import onnxruntime as ort
import streamlit as st

ASSETS = Path(__file__).resolve().parent / "assets"
MODEL_FILES = {"FP32": "minesense_fp32.onnx", "INT8 (quantised)": "minesense_int8.onnx"}
INPUTS = ["Voltage", "Height", "Soil"]


@st.cache_resource(show_spinner=False)
def meta() -> dict:
    return json.loads((ASSETS / "meta.json").read_text())


@st.cache_resource(show_spinner=False)
def session(variant: str = "FP32") -> ort.InferenceSession:
    """Loaded once per server process and shared by all users and reruns."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.log_severity_level = 3
    return ort.InferenceSession(str(ASSETS / MODEL_FILES[variant]), opts,
                                providers=["CPUExecutionProvider"])


def predict(v, h, soil, variant: str = "FP32") -> np.ndarray:
    """Class probabilities for normalised voltage v, height h and soil index."""
    v, h = np.atleast_1d(v), np.atleast_1d(h)
    x = np.column_stack([v, h]).astype(np.float32)
    s = np.broadcast_to(np.atleast_1d(soil), (len(x),)).astype(np.int64)
    return session(variant).run(None, {"x": x, "soil": s})[0]


def entropy(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(-1)


def flagged(p: np.ndarray) -> np.ndarray:
    """'Uncertain - inspect manually': entropy above the validation threshold."""
    return entropy(p) > meta()["flag_entropy_threshold"]


@st.cache_resource(show_spinner=False)
def background() -> np.ndarray:
    """'Typical readings' to compare against: the noise-free inverse-cube fit of
    every (mine type, soil) series at all 12 heights, i.e. 30 x 12 = 360 rows of
    (voltage, height, soil). Built from meta.json, so no dataset is needed."""
    sim = meta()["simulator"]
    rows = [(np.clip(s["a"] + s["b"] * (h + sim["d0"]) ** -3.0, 0, 1), h, s["soil"])
            for s in sim["series"] for h in sim["h_levels"]]
    return np.array(rows)


@st.cache_data(show_spinner=False, max_entries=256)
def explain(v: float, h: float, soil: int, cls: int, variant: str = "FP32") -> tuple[np.ndarray, float]:
    """Exact Shapley values of voltage, height and soil for P(class `cls`).

    With 3 inputs there are only 2^3 = 8 combinations of 'use the real value' or
    'use a typical value from background()'. All 8 x 360 rows go through the
    ONNX model in one batch (a few milliseconds). Each input's Shapley value is
    its average effect on the probability over all orders of adding the inputs.
    Returns (values for [voltage, height, soil], probability for typical readings);
    the values add up exactly to P(cls | this reading) minus that baseline.
    """
    bg = background()
    real = np.array([v, h, soil])
    masks = list(product([0, 1], repeat=3))           # 1 = use the real value
    x = np.concatenate([np.where(m, real, bg) for m in masks])
    p = predict(x[:, 0], x[:, 1], x[:, 2].astype(int), variant)[:, cls]
    value = dict(zip(masks, p.reshape(len(masks), len(bg)).mean(1)))
    weight = {0: 1 / 3, 1: 1 / 6, 2: 1 / 3}           # |S|!(3-|S|-1)!/3! for subset size |S|
    phi = np.zeros(3)
    for m in masks:
        for i in range(3):
            if not m[i]:
                with_i = tuple(1 if j == i else m[j] for j in range(3))
                phi[i] += weight[sum(m)] * (value[with_i] - value[m])
    return phi, float(value[(0, 0, 0)])
