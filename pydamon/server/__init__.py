"""FastAPI live operator console (Slice 7).

The server is a pure reader of the pipeline's shared ``OperatorState`` and a
writer to the ``RiskEngine`` calibration scalars. The hot pipeline loop never
touches a socket; see ``pydamon/server/state.py`` for the drop-oldest store.
"""

from pydamon.server.api import WebServer, create_app, serve
from pydamon.server.state import OperatorState, StatusSnapshot

__all__ = ["OperatorState", "StatusSnapshot", "WebServer", "create_app", "serve"]
