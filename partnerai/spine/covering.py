from .mesh import Mesh
from .weights import Document, _place

THIGHS = ("thigh_r", "thigh_l")
KNEES = ("leg_r1", "leg_l1")


def cover_thighs_with_long_skirts(skeleton: Document, sets: Document) -> None:
    bones = [bone["name"] for bone in skeleton.get("bones", [])]
    slots = {slot["name"]: slot for slot in skeleton.get("slots", [])}
    thighs = [name for name in THIGHS if name in slots]
    if not thighs or "bottomwear" not in slots or not {*KNEES} <= {*bones}:
        return
    places = _place(skeleton["bones"])
    knee = min(places[bones.index(name)].y for name in KNEES)
    skin = next(some for some in skeleton["skins"] if some["name"] == "default")
    pictures = skin["attachments"]["bottomwear"]
    for group in sets.values():
        skirt = pictures.get(group.get("slots", {}).get("bottomwear"))
        if skirt is None:
            continue
        hem = Mesh(skirt, bones.index(slots["bottomwear"]["bone"]), places).at[:, 1].min()
        if hem < knee:
            group["covers"] = thighs
