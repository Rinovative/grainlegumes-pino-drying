"""Record the types of the widgets a block of a test constructs.

Responsibilities:
  - Yield the type of every ipywidgets widget built inside a block, also of one closed or dropped again before the block ends

Design principles:
  - ipywidgets' construction callback sees a widget when it is built, so a temporary widget counts as well as one in the tree
  - Only types are kept, so a guarded block never keeps a widget alive and release checks inside it stay sound
  - The block's callback passes each widget on to the callback it replaced, so guarded blocks and other recorders nest

This module does NOT:
  - Judge the recorded types; the tests decide what may be built
"""

from collections.abc import Iterator
from contextlib import contextmanager

import ipywidgets as widgets


@contextmanager
def built_widget_types() -> Iterator[list[type[widgets.Widget]]]:
    """Record the type of every widget constructed inside the block and pass each widget on to the callback set before it."""
    built: list[type[widgets.Widget]] = []
    previous = widgets.Widget._widget_construction_callback

    def record(widget: widgets.Widget) -> None:
        built.append(type(widget))
        if previous is not None:
            previous(widget)

    widgets.Widget.on_widget_constructed(record)
    try:
        yield built
    finally:
        widgets.Widget.on_widget_constructed(previous)
