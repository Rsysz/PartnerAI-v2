"""Skills. Each one can be tested on its own, and both sides load the same catalog."""

from ..core.catalog import Catalog
from .calendar import CALENDAR
from .companion import SAY
from .game import GAME

CATALOG = Catalog([CALENDAR, GAME, SAY])
