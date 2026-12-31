"""arabic-ocr-nano v0.4.0: printed Arabic page OCR. Book() is the v0.4 reading system (torch); Pipeline() reads as v0.3."""
from .pipeline import Pipeline, Config, PageResult, ONNX, ONNX_INT8
__version__ = "0.4.0"


def __getattr__(k):                  # Book needs torch: import it only when asked for
    if k == "Book":
        from .r035 import Book
        return Book
    raise AttributeError(k)
__all__ = ["Book", "Pipeline", "Config", "PageResult", "ONNX", "ONNX_INT8"]
