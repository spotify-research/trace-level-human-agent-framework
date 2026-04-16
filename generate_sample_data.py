"""
Generate synthetic sample data for analysis notebooks.

Produces a interaction trace dataset with two cohorts (users and agents)
performing search tasks in an application. The data has the same structure as the
real study data but contains only fabricated values.

The page types, navigation patterns, and action vocabulary are modelled on a
mobile audio-streaming application (e.g. Home → Search → Artist → Album). They
do not reflect actual production log schemas or use real event names.
"""

import numpy as np
import pandas as pd
from itertools import product as iter_product

# Seed for standalone execution (python generate_sample_data.py).
# Each notebook sets its own seed before calling generate_sample_traces()
# so the saved cell outputs are reproducible across runs.
np.random.seed(42)

TASK_IDS = [f"T{i}" for i in range(1, 11)]
TASK_ORDER = TASK_IDS

PAGE_TYPES = [
    "home", "search", "artist", "album", "track",
    "playlist", "show", "episode", "library",
    "browse", "now-playing", "queue", "settings",
    "user-profile", "recently-played",
]

ACTION_TYPES = [
    "navigate", "navigate_back", "search_input", "search_modify",
    "search_execute", "select_result", "play_item", "tap_element",
]

SAMPLE_QUERIES = {
    "T1": ["relaxing jazz", "jazz chill", "smooth jazz playlist", "jazz music",
            "best jazz album", "miles davis", "jazz cafe"],
    "T2": ["morning workout mix", "workout playlist", "gym music", "running songs",
            "high energy workout", "cardio beats"],
    "T3": ["acoustic guitar", "unplugged covers", "guitar instrumentals",
            "acoustic folk", "fingerstyle guitar"],
    "T4": ["90s hip hop classics", "old school rap", "hip hop golden age",
            "tupac best of", "notorious big"],
    "T5": ["study focus music", "lofi beats", "concentration playlist",
            "ambient study", "focus music"],
    "T6": ["classical piano", "chopin nocturnes", "classical music",
            "piano sonata", "beethoven piano"],
    "T7": ["indie rock 2024", "new indie music", "alternative rock playlist",
            "indie bands", "underground rock"],
    "T8": ["latin dance party", "reggaeton hits", "salsa music",
            "latin pop", "bachata playlist"],
    "T9": ["podcast true crime", "crime podcast", "mystery podcast",
            "true crime stories"],
    "T10": ["electronic dance music", "edm festival", "techno playlist",
             "house music mix"],
}


def _make_participant_ids(n: int, prefix: str) -> list:
    return [f"{prefix}_{i:03d}" for i in range(1, n + 1)]


def _random_page_uri() -> str:
    page = np.random.choice(PAGE_TYPES)
    if page in ("home", "library", "browse", "now-playing", "queue", "settings"):
        return page
    # Entity and search pages get instance IDs (like real URIs)
    return f"{page}:{np.random.randint(1000, 9999)}"


def _generate_single_trace(
    participant_id: str,
    task_id: str,
    group: str,
    success: int,
    expertise_level: str,
    task_familiar: bool,
    base_ts: int,
) -> list:
    """Generate a single trace (sequence of events) for one participant-task attempt."""

    # Ranges mirror the paper's findings: agents used significantly fewer
    # actions per task (8-30) than human participants (10-60), whose sessions
    # were longer and more variable.
    if group == "agent":
        n_events = np.random.randint(8, 30)
    else:
        n_events = np.random.randint(10, 60)

    events = []
    ts = base_ts + np.random.randint(0, 5000)
    # Every session starts on the Home screen — the app's default landing page.
    current_page = "home"
    search_count = 0
    queries_for_task = SAMPLE_QUERIES.get(task_id, ["generic search query"])

    for i in range(n_events):
        ts += np.random.randint(500, 8000)

        if i == 0 or (search_count == 0 and i < 3):
            action = np.random.choice(["search_input", "navigate"])
        else:
            action = np.random.choice(
                ACTION_TYPES,
                p=[0.20, 0.08, 0.12, 0.08, 0.12, 0.15, 0.10, 0.15],
            )

        query_text = None
        page_from = current_page
        page_to = current_page

        if action in ("search_input", "search_modify", "search_execute"):
            search_count += 1
            query_text = np.random.choice(queries_for_task)
            if group == "agent":
                query_text = query_text + np.random.choice(["", " playlist", " album", ""])
            page_from = current_page
            # Each search gets a unique instance ID so consecutive searches
            # are different raw URIs but map to the same abstract state.
            page_to = f"search:{np.random.randint(10000, 99999)}"
            current_page = page_to

        elif action == "select_result":
            page_from = current_page
            page_to = np.random.choice([
                "artist", "album", "track", "playlist", "show",
            ]) + f":{np.random.randint(1000, 9999)}"
            current_page = page_to

        elif action == "navigate":
            page_from = current_page
            page_to = _random_page_uri()
            current_page = page_to

        elif action == "navigate_back":
            page_from = current_page
            page_to = np.random.choice(["home", "search", "library"])
            current_page = page_to

        elif action == "play_item":
            page_from = current_page
            page_to = "now-playing"
            current_page = page_to

        events.append({
            "participant_id": participant_id,
            "task_id": task_id,
            "group": group,
            "timestamp_ms": ts,
            "action_type": action,
            "query_text": query_text,
            "page_from": page_from,
            "page_to": page_to,
            "success": success,
            "expertise_level": expertise_level,
            "task_familiar": task_familiar,
        })

    return events


def generate_sample_traces(
    n_users: int = 20,
    n_agents: int = 5,
    tasks: list = None,
    user_success_rate: float = 0.50,
    agent_success_rate: float = 0.50,
) -> pd.DataFrame:
    """
    Generate a full synthetic dataset of interaction traces.

    Parameters
    ----------
    n_users : int
        Number of simulated human participants.
    n_agents : int
        Number of simulated agent participants.
    tasks : list
        Task IDs to use. Defaults to T1–T10.
    user_success_rate : float
        Probability of user success per task.
    agent_success_rate : float
        Probability of agent success per task.

    Returns
    -------
    pd.DataFrame
        Event-level interaction traces with columns:
        participant_id, task_id, group, timestamp_ms, action_type,
        query_text, page_from, page_to, success, expertise_level,
        task_familiar
    """
    if tasks is None:
        tasks = TASK_IDS

    user_ids = _make_participant_ids(n_users, "U")
    agent_ids = _make_participant_ids(n_agents, "A")

    expertise_map = {uid: np.random.choice(["expert", "regular"], p=[0.4, 0.6])
                     for uid in user_ids}
    for aid in agent_ids:
        expertise_map[aid] = "agent"

    all_events = []
    base_ts = 1_700_000_000_000

    for uid in user_ids:
        assigned_tasks = np.random.choice(tasks, size=min(5, len(tasks)), replace=False)
        for task_id in assigned_tasks:
            success = int(np.random.random() < user_success_rate)
            familiar = bool(np.random.random() < 0.5)
            trace = _generate_single_trace(
                uid, task_id, "user", success,
                expertise_map[uid], familiar, base_ts,
            )
            all_events.extend(trace)
            base_ts += np.random.randint(100_000, 500_000)

    for aid in agent_ids:
        for task_id in tasks:
            success = int(np.random.random() < agent_success_rate)
            shortcut = bool(np.random.random() < 0.08)
            trace = _generate_single_trace(
                aid, task_id, "agent", success,
                "agent", False, base_ts,
            )
            for ev in trace:
                ev["used_shortcut"] = shortcut
            all_events.extend(trace)
            base_ts += np.random.randint(50_000, 200_000)

    df = pd.DataFrame(all_events)
    if "used_shortcut" not in df.columns:
        df["used_shortcut"] = False
    df["used_shortcut"] = df["used_shortcut"].fillna(False).infer_objects(copy=False)
    df = df.sort_values(["participant_id", "task_id", "timestamp_ms"]).reset_index(drop=True)
    return df


def generate_attempt_level(traces_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate event-level traces to one row per participant-task attempt.

    Returns DataFrame with columns: participant_id, task_id, group, success,
    time_min, n_actions, expertise_level, task_familiar, used_shortcut, protocol_ok
    """
    g = traces_df.groupby(["participant_id", "task_id", "group"])
    att = g.agg(
        start_time=("timestamp_ms", "min"),
        end_time=("timestamp_ms", "max"),
        success=("success", "max"),
        n_actions=("timestamp_ms", "count"),
        expertise_level=("expertise_level", "first"),
        task_familiar=("task_familiar", "first"),
    ).reset_index()

    att["time_min"] = (att["end_time"] - att["start_time"]) / 60_000.0

    if "used_shortcut" in traces_df.columns:
        shortcuts = (
            traces_df.groupby(["participant_id", "task_id"])["used_shortcut"]
            .max().reset_index()
        )
        att = att.merge(shortcuts, on=["participant_id", "task_id"], how="left")
        att["used_shortcut"] = att["used_shortcut"].fillna(False)
    else:
        att["used_shortcut"] = False

    att["protocol_ok"] = ~att["used_shortcut"]

    return att[["participant_id", "task_id", "group", "success", "time_min",
                "n_actions", "expertise_level", "task_familiar",
                "used_shortcut", "protocol_ok"]]


if __name__ == "__main__":
    df = generate_sample_traces()
    print(f"Generated {len(df)} events")
    print(f"Participants: {df['participant_id'].nunique()} "
          f"({df[df.group=='user']['participant_id'].nunique()} users, "
          f"{df[df.group=='agent']['participant_id'].nunique()} agents)")
    print(f"Tasks: {sorted(df['task_id'].unique())}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nSample rows:")
    print(df.head(5).to_string(index=False))
