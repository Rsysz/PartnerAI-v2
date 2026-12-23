"""Skills. Each one can be tested on its own, and both sides load the same catalog."""

from ..core.catalog import Catalog
from .calendar import CALENDAR
from .companion import SAY
from .game import GAME
from .making import MAKE
from .watching import WATCH

CATALOG = Catalog([CALENDAR, GAME, SAY, WATCH, MAKE])
