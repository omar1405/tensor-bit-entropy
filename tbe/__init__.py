"""tbe: tensor bit entropy.

Measure how much information each bit field (sign, exponent, mantissa) of a
floating-point tensor carries. Supports FP32, FP16 and bfloat16 words.

    python -m tbe analyze model.safetensors --as bf16 --csv out.csv

Only numpy is required. matplotlib is imported when plots are requested.
"""
from .formats import (BF16, FORMATS, FP16, FP32, FloatFormat, bf16_to_fp32,
                      classify, fp32_to_bf16, join_fields, split_fields,
                      to_words)
from .entropy import (distinct, histogram, huffman_average_length,
                      huffman_lengths, min_entropy, shannon_entropy, topk_mass)
from .analyze import analyze_tensor, analyze_tensors, rollup

__version__ = "1.0.0"

__all__ = [
    "BF16", "FORMATS", "FP16", "FP32", "FloatFormat", "bf16_to_fp32", "classify",
    "fp32_to_bf16", "join_fields", "split_fields", "to_words",
    "distinct", "histogram", "huffman_average_length", "huffman_lengths",
    "min_entropy", "shannon_entropy", "topk_mass",
    "analyze_tensor", "analyze_tensors", "rollup",
]
