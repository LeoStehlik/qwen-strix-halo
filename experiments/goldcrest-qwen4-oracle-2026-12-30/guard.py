"""Only admit wide guesses when they have recently paid for themselves.

No lookahead. Each transition sees only what Goldcrest just accepted.
"""


class Controller:
    def __init__(self):
        self.width = 16
        self.last_empty = False
        self.clean7 = False

    def accept(self, k):
        width = self.width
        assert 0 <= k < width
        clean7 = width == 7 and k == 6
        # 16 rows cost 72 ms, at a 120 tok/s target at least 9 committed tokens pay for them.
        if (width == 16 and k >= 8) or (self.clean7 and clean7):
            self.width = 16
        elif k == 0 and self.last_empty:
            self.width = 2
        else:
            self.width = 7
        self.clean7 = clean7
        self.last_empty = k == 0
        return self.width


def schedule(length, bad, controller=None):
    if controller is None:
        controller = Controller()
    trace = []
    offset = 1
    while offset < length:
        width = controller.width
        matches = 0
        while (
            matches < width - 1
            and offset + matches < length - 1
            and offset + matches not in bad
        ):
            matches += 1
        trace.append((width, matches))
        offset += matches + 1
        controller.accept(matches)
    return trace


class Escape(Controller):
    """Offer one wide window after two uninterrupted clean/partial pairs at seven."""

    def __init__(self):
        super().__init__()
        self.progress = 0
        self.probe = False

    def accept(self, k):
        current = self.width
        super().accept(k)
        self.probe = False
        if current == 7 and k == 6:
            # One clean seven can start a new pair. A second clean seven normally promotes.
            self.progress = 3 if self.progress == 2 else 1
        elif current == 7 and 0 < k < 6 and self.progress in (1, 3):
            self.progress += 1
        else:
            self.progress = 0
        if self.progress == 4:
            self.probe = True
            self.width = 16
            self.progress = 0
        return self.width


def orbit(length, start, escape=False):
    """One of ten rotations of the 51-error mask, with the same total at every offset."""
    assert length == 513 and 1 <= start <= 10
    bad = {start + 10 * i for i in range(51)}
    return schedule(length, bad, Escape() if escape else Controller())
