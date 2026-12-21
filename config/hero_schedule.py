from core.game_calendar import game_time

HERO_START_WINDOW_MINUTES = 10

# Orari espressi rispetto al reset del gioco.
# Monday=0, Sunday=6.
HERO_SCHEDULE = {
    0: ((15, 45),),
    1: ((7, 45),),
    2: ((3, 45),),
    3: ((11, 45), (23, 45)),
    4: ((19, 45),),
    5: ((11, 45), (23, 45)),
    6: ((19, 45),),
}


def hero_slot_key(now=None):

    clock = game_time(now)

    current = clock.hour * 60 + clock.minute

    for hour, minute in HERO_SCHEDULE.get(clock.weekday(), ()):

        start = hour * 60 + minute

        if start <= current < start + HERO_START_WINDOW_MINUTES:

            return (
                f"{clock.date().isoformat()}"
                f"@{hour:02d}:{minute:02d}"
            )

    return None
