import pytest

from partnerai.spine.covering import cover_thighs_with_long_skirts


def region(height, middle):
    return {"width": 100, "height": height, "y": middle}


def rig():
    return {
        "bones": [
            {"name": "root"},
            {"name": "hip", "parent": "root", "y": 200},
            {"name": "leg_r1", "parent": "root", "x": -20, "y": 100},
            {"name": "leg_l1", "parent": "root", "x": 20, "y": 104},
        ],
        "slots": [
            {"name": "thigh_r", "bone": "root"},
            {"name": "thigh_l", "bone": "root"},
            {"name": "bottomwear", "bone": "hip"},
        ],
        "skins": [
            {
                "name": "default",
                "attachments": {
                    "bottomwear": {"long": region(120, -60), "to the knee": region(98, -49)}
                },
            }
        ],
    }


@pytest.mark.parametrize(
    ("slots", "covers"),
    [
        ({"bottomwear": "long"}, ["thigh_r", "thigh_l"]),
        ({"bottomwear": "to the knee"}, None),
        ({"topwear": "coat"}, None),
    ],
)
def test_only_a_skirt_that_ends_below_both_knees_covers_the_thighs(slots, covers):
    sets = {"clothes": {"slots": slots}}
    cover_thighs_with_long_skirts(rig(), sets)
    assert sets["clothes"].get("covers") == covers


def test_a_figure_without_knees_keeps_its_sets():
    skeleton, sets = rig(), {"clothes": {"slots": {"bottomwear": "long"}}}
    skeleton["bones"] = skeleton["bones"][:2]
    cover_thighs_with_long_skirts(skeleton, sets)
    assert sets == {"clothes": {"slots": {"bottomwear": "long"}}}
