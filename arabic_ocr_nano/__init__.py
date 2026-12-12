"""arabic-ocr-nano v0.1.1: printed Arabic page OCR, 1.85M parameters."""
from .pipeline import Pipeline, Config, PageResult, ONNX, ONNX_INT8
__version__ = "0.1.1"
__all__ = ["Pipeline", "Config", "PageResult", "ONNX", "ONNX_INT8"]
