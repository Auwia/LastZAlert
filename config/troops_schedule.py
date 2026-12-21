
from core.game_calendar import game_time

TROOPS_SCHEDULE = {
    0: ((16, 20),),
    1: ((12, 16),),
    2: ((4, 8),),
    3: ((0, 4),),
    4: ((8, 12), (20, 21)),
    5: ((16, 20),),
    6: ((8, 12), (20, 21)),
}

def troops_schedule_active(now=None):
    clock = game_time(now)
    return any(
        start <= clock.hour < end
        for start, end in TROOPS_SCHEDULE.get(clock.weekday(), ())
    )
