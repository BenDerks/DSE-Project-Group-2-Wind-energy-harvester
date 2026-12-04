"""windres: local wind-resource database and screening tool (GWA screening + ERA5 chronology)."""
from .api import WindResourceDatabase
from .version import METHOD_VERSION, SCHEMA_VERSION, __version__

__all__ = ["WindResourceDatabase", "__version__", "METHOD_VERSION", "SCHEMA_VERSION"]
