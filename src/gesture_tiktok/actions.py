"""Action enum + the gesture→key mapping used by the dispatcher."""
from enum import Enum


class Action(Enum):
    SWIPE_UP = "swipe_up"
    SWIPE_DOWN = "swipe_down"
    LIKE = "like"
    PLAY_PAUSE = "play_pause"
    MUTE = "mute"


# TikTok web keyboard shortcuts.
# Swipe-up (finger moves up in front of camera) → "next video" → TikTok binds
# next video to the DOWN arrow, hence the inversion. Same for swipe-down.
ACTION_TO_KEY: dict[Action, str] = {
    Action.SWIPE_UP: "down",
    Action.SWIPE_DOWN: "up",
    Action.LIKE: "l",
    Action.PLAY_PAUSE: "space",
    Action.MUTE: "m",
}
