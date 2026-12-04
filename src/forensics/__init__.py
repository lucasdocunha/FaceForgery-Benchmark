"""Módulos forenses avançados: SRM (Spatial Rich Models) e DTCWT (Dual-Tree Complex Wavelets)."""
from .srm import SRMConv2d, extract_srm_residuals

try:
    from .dtcwt_module import DTCWTExtractor, extract_dtcwt_features
except ImportError:
    DTCWTExtractor = None
    extract_dtcwt_features = None

__all__ = ["SRMConv2d", "extract_srm_residuals", "DTCWTExtractor", "extract_dtcwt_features"]
