"""arabic-ocr-nano v0.3.0: printed Arabic page OCR: 1.85M-parameter reader + 0.47M character LM."""
from .pipeline import Pipeline, Config, PageResult, ONNX, ONNX_INT8
__version__ = "0.3.0"
__all__ = ["Pipeline", "Config", "PageResult", "ONNX", "ONNX_INT8"]
