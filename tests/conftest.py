"""Small hand-built tables whose metric values can be checked by hand.

    image  prompt  concepts (boxes)
    i1     a       man (2 boxes), dog
    i2     a       man
    i3     b       dog, tree, man
    i4     b       -
    i5     c       -

M = 5. n(man) = 3, n(dog) = 2, n(tree) = 1.
"""

import pandas as pd
import pytest


@pytest.fixture
def images():
    return pd.DataFrame(
        {
            "image_id": ["i1", "i2", "i3", "i4", "i5"],
            "image_path": [f"images/i{k}.png" for k in range(1, 6)],
            "prompt": ["a", "a", "b", "b", "c"],
            "width": 100,
            "height": 100,
            "seed": pd.array([1, 2, 3, 4, None], dtype="Int64"),
        }
    )


@pytest.fixture
def concepts():
    rows = [
        # image_id, detection_id, concept, x1, y1, x2, y2, score
        ("i1", "d1", "man", 0, 0, 10, 10, None),  # area 100
        ("i1", "d2", "man", 0, 0, 50, 50, None),  # area 2500: largest
        ("i1", "d3", "dog", 0, 0, 20, 20, None),
        ("i2", "d4", "man", 5, 5, 15, 15, None),
        ("i3", "d5", "dog", 0, 0, 30, 30, None),
        ("i3", "d5", "tree", 0, 0, 30, 30, None),  # same detection, second concept
        ("i3", "d6", "man", 1, 1, 2, 2, None),
    ]
    df = pd.DataFrame(rows, columns=["image_id", "detection_id", "concept", "x1", "y1", "x2", "y2", "score"])
    df["score"] = df["score"].astype(float)
    return df
