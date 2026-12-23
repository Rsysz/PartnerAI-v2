"""Skills. Each one can be tested on its own, and both sides load the same catalog."""

from ..core.catalog import Catalog
from .calendar import CALENDAR
from .companion import SAY
from .condition import STATUS
from .game import GAME
from .making import MAKE
from .opening import OPEN
from .sound import MEDIA, VOLUME
from .watching import WATCH

CATALOG = Catalog([CALENDAR, GAME, SAY, WATCH, OPEN, VOLUME, MEDIA, STATUS, MAKE])
