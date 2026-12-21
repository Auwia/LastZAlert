from datetime import datetime, timedelta, timezone, time

GAME_RESET_UTC_HOUR = 2


def _utc(now=None):
    if now is None:
        return datetime.now(timezone.utc)

    return now.astimezone(timezone.utc)


def game_time(now=None):
    """
    Clock del gioco: 00:00 corrisponde al reset giornaliero.
    """
    return _utc(now) - timedelta(hours=GAME_RESET_UTC_HOUR)


def game_day(now=None):
    return game_time(now).date()


def game_day_key(now=None):
    return game_day(now).isoformat()


def game_weekday(now=None):
    return game_day(now).weekday()


def game_hour(now=None):
    return game_time(now).hour


def current_game_reset(now=None):
    return datetime.combine(
        game_day(now),
        time(GAME_RESET_UTC_HOUR),
        tzinfo=timezone.utc
    )


def next_game_reset(now=None):
    return current_game_reset(now) + timedelta(days=1)


def next_game_reset_timestamp(now=None):
    return next_game_reset(now).timestamp()


def in_game_window(start_hour, end_hour, now=None):
    return start_hour <= game_hour(now) < end_hour


# Shared weekly schedule for TANK and KILL ZOMBIE.
# Hours relative to the daily game reset.

ZOMBIE_TANK_SCHEDULE = {
    0: (8, 12),
    1: (16, 20),
    2: (12, 16),
    3: (4, 8),
    4: (0, 4),
    5: (4, 8),
    6: (0, 4),
}


def zombie_tank_schedule_active(now=None):

    clock = game_time(now)

    start, end = ZOMBIE_TANK_SCHEDULE[clock.weekday()]

    return start <= clock.hour < end
