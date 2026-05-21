import time
import numpy as np

# ── Hand landmark indices ──────────────────────────────────────────────────────
WRIST = 0
THUMB_MCP, THUMB_IP, THUMB_TIP = 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

# ── Face landmark indices (MediaPipe 478-pt model, face mesh indices) ─────────
UPPER_LIP = 13   # upper lip center
LEFT_CHEEK = 234
RIGHT_CHEEK = 454

DISPLAY_SECONDS = 2.5
_AIDER_HOLD_FRAMES = 20   # ~0.7 s at 30 fps


def _d(a, b):
    return np.hypot(a.x - b.x, a.y - b.y)


def _flat(lm):
    """All four non-thumb fingers extended (tip above PIP in image coords)."""
    return (
        lm[INDEX_TIP].y < lm[INDEX_PIP].y
        and lm[MIDDLE_TIP].y < lm[MIDDLE_PIP].y
        and lm[RING_TIP].y < lm[RING_PIP].y
        and lm[PINKY_TIP].y < lm[PINKY_PIP].y
    )


def _thumbs_up(lm):
    """Thumb pointing up, all other fingers curled into fist."""
    return (
        lm[THUMB_TIP].y < lm[THUMB_MCP].y
        and lm[INDEX_TIP].y > lm[INDEX_PIP].y
        and lm[MIDDLE_TIP].y > lm[MIDDLE_PIP].y
        and lm[RING_TIP].y > lm[RING_PIP].y
        and lm[PINKY_TIP].y > lm[PINKY_PIP].y
    )


class GestureRecognizer:
    def __init__(self):
        self.sign = None
        self._expire = 0.0

        # Bonjour: main plate part de la bouche vers l'extérieur
        self._bj = "idle"       # idle | primed
        self._bj_start_x = 0.0

        # S'il te plaît: main plate caresse le côté du visage
        self._stp = "idle"      # idle | primed
        self._stp_start_x = 0.0

        # Aider: main faible plate + main dominante poing pouce levé posée dessus
        self._aider_n = 0

    # ── Public API ────────────────────────────────────────────────────────────

    def update(self, hand_result, face_result):
        """
        Call once per frame. Returns the currently displayed sign name, or None.
        State machines always update so stale primed-states don't accumulate.
        """
        hands = hand_result.hand_landmarks or []
        faces = face_result.face_landmarks

        if self.sign and time.time() > self._expire:
            self.sign = None

        detected = None

        if faces and hands:
            face = faces[0]
            detected = (
                self._check_bonjour(hands[0], face)
                or self._check_stp(hands[0], face)
            )

        if not detected and len(hands) >= 2:
            detected = self._check_aider(hands[0], hands[1])

        if detected and not self.sign:
            self.sign = detected
            self._expire = time.time() + DISPLAY_SECONDS

        return self.sign

    # ── Sign detectors ────────────────────────────────────────────────────────

    def _check_bonjour(self, lm, face):
        """
        Main à plat : poignet proche de la bouche, puis déplacement latéral vers l'extérieur.
        """
        wrist = lm[WRIST]
        mouth = face[UPPER_LIP]
        d = _d(wrist, mouth)

        if not _flat(lm):
            self._bj = "idle"
            return None

        if self._bj == "idle":
            if d < 0.13:
                self._bj = "primed"
                self._bj_start_x = wrist.x
        else:  # primed
            dx = abs(wrist.x - self._bj_start_x)
            if d > 0.22 and dx > 0.08:
                self._bj = "idle"
                return "BONJOUR"
            if d > 0.32:  # main éloignée sans déclencher → état périmé
                self._bj = "idle"

        return None

    def _check_stp(self, lm, face):
        """
        Main à plat : bout de l'index proche de la joue, puis retrait.
        """
        tip = lm[INDEX_TIP]
        d = min(_d(tip, face[LEFT_CHEEK]), _d(tip, face[RIGHT_CHEEK]))

        if not _flat(lm):
            self._stp = "idle"
            return None

        if self._stp == "idle":
            if d < 0.09:
                self._stp = "primed"
                self._stp_start_x = tip.x
        else:  # primed
            dx = abs(tip.x - self._stp_start_x)
            if d > 0.15 and dx > 0.05:
                self._stp = "idle"
                return "S'IL TE PLAÎT"
            if d > 0.28:
                self._stp = "idle"

        return None

    def _check_aider(self, lm0, lm1):
        """
        Main faible = plate paume vers le haut.
        Main dominante = pouce levé posée sur la paume de la main faible.
        Détection : formes correctes + main pouce-levé superposée à la main plate, tenue ~0.7 s.
        """
        f0, t0 = _flat(lm0), _thumbs_up(lm0)
        f1, t1 = _flat(lm1), _thumbs_up(lm1)

        if f0 and t1:
            flat_lm, thumb_lm = lm0, lm1
        elif f1 and t0:
            flat_lm, thumb_lm = lm1, lm0
        else:
            self._aider_n = 0
            return None

        flat_cx = (flat_lm[INDEX_MCP].x + flat_lm[PINKY_MCP].x) / 2
        flat_cy = (flat_lm[INDEX_MCP].y + flat_lm[PINKY_MCP].y) / 2
        thumb_cx = (thumb_lm[INDEX_MCP].x + thumb_lm[PINKY_MCP].x) / 2
        thumb_cy = (thumb_lm[INDEX_MCP].y + thumb_lm[PINKY_MCP].y) / 2

        horiz_ok = abs(thumb_cx - flat_cx) < 0.20
        # main dominante au-dessus ou au même niveau que la main faible
        vert_ok = thumb_cy <= flat_cy + 0.10

        if horiz_ok and vert_ok:
            self._aider_n += 1
        else:
            self._aider_n = 0

        if self._aider_n >= _AIDER_HOLD_FRAMES:
            self._aider_n = 0
            return "AIDER"

        return None
