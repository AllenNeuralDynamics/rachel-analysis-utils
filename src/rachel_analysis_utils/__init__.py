"""Init package"""
import warnings

__version__ = "0.0.0"

# NWB files embed their own copy of the ndx-events spec, which differs from the
# events definitions that pynwb now ships; hdmf keeps the built-in one and warns
# about it for every file. Harmless, and not fixable without re-exporting the data.
warnings.filterwarnings(
    "ignore", message=".*ndx-events defines a different specification.*"
)
