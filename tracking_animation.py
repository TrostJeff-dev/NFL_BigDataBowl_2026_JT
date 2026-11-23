import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, display
from matplotlib.animation import FuncAnimation
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


POSITION_GROUPS = {
    "QB": {"QB"},
    "RB": {"RB", "HB", "FB"},
    "WR": {"WR"},
    "TE": {"TE"},
    "OL": {"C", "G", "T", "OL"},
    "DL": {"DE", "DT", "NT", "DL"},
    "LB": {"LB", "ILB", "OLB"},
    "CB": {"CB"},
    "DB": {"S", "FS", "SS", "DB"},
    "Special teams": {"K", "P", "LS"},
}
SAMPLE_PER_POSITION = 10
FIELD_LENGTH = 120
FIELD_WIDTH = 53.3


def position_group(position):
    position = str(position).strip().upper()
    return next(
        (group for group, positions in POSITION_GROUPS.items() if position in positions),
        "Other",
    )


def draw_field(ax):
    ax.set_facecolor("#287a3b")
    ax.add_patch(Rectangle((0, 0), 10, FIELD_WIDTH, color="#174d2a", zorder=0))
    ax.add_patch(Rectangle((110, 0), 10, FIELD_WIDTH, color="#174d2a", zorder=0))
    for x in range(0, FIELD_LENGTH + 1, 5):
        ax.axvline(
            x,
            color="white",
            linewidth=1.0 if x % 10 == 0 else 0.45,
            alpha=0.8 if x % 10 == 0 else 0.45,
            zorder=1,
        )
    ax.axhline(0, color="white", linewidth=1.4, zorder=1)
    ax.axhline(FIELD_WIDTH, color="white", linewidth=1.4, zorder=1)
    hash_x = np.repeat(np.arange(10, 111), 2)
    hash_y = np.tile([23.6, 29.7], len(hash_x) // 2)
    ax.scatter(hash_x, hash_y, marker="|", color="white", s=12, alpha=0.7, zorder=2)
    for x in range(20, 101, 10):
        number = 50 - abs(60 - x)
        for y in (5.5, FIELD_WIDTH - 5.5):
            ax.text(
                x,
                y,
                str(number),
                color="white",
                fontsize=8,
                ha="center",
                va="center",
                alpha=0.85,
                zorder=2,
            )
    ax.set_xlim(0, FIELD_LENGTH)
    ax.set_ylim(0, FIELD_WIDTH)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Field length (yards)")
    ax.set_ylabel("Field width (yards)")
    ax.set_xticks(range(0, FIELD_LENGTH + 1, 10))
    ax.set_yticks([])


def animate_tracking(
    tracking_sources,
    dataset_name,
    selected_groups,
    game_id=None,
    play_id=None,
    draft_year=None,
    drill_name=None,
):
    data = tracking_sources[dataset_name]
    required = {"nfl_id", "nfl_position", "display_name", "time", "x", "y"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"{dataset_name} is missing required columns: {sorted(missing)}")

    if dataset_name == "Combine":
        required_combine = {"drill_name", "event_id", "draft_year"}
        missing_combine = required_combine.difference(data.columns)
        if missing_combine:
            raise ValueError(
                f"Combine tracking is missing required columns: {sorted(missing_combine)}"
            )
        base = data.loc[data["drill_name"].eq(drill_name)].copy()
        if draft_year is not None:
            base = base.loc[base["draft_year"].eq(draft_year)]
        if base.empty:
            raise ValueError("No combine tracking rows match the selected drill and year.")
    else:
        required_game = {"game_id", "play_id"}
        missing_game = required_game.difference(data.columns)
        if missing_game:
            raise ValueError(
                f"{dataset_name} is missing required columns: {sorted(missing_game)}"
            )
        if game_id is None or play_id is None:
            raise ValueError("Choose a game and play before animating game tracking.")
        base = data.loc[
            data["game_id"].eq(game_id) & data["play_id"].eq(play_id)
        ].copy()
        if base.empty:
            raise ValueError("No tracking rows match the selected game and play.")

    base["_position_group"] = base["nfl_position"].map(position_group)
    chosen_players = []
    for group in selected_groups:
        eligible = (
            base.loc[
                base["_position_group"].eq(group), ["nfl_id", "display_name"]
            ]
            .drop_duplicates("nfl_id")
            .sort_values("nfl_id")
        )
        count = min(SAMPLE_PER_POSITION, len(eligible))
        if count:
            chosen_players.append(eligible.sample(n=count, random_state=42))
            print(f"{group}: selected {count} of {len(eligible)} available player(s).")
        else:
            print(f"{group}: no players available in this sequence.")
    if not chosen_players:
        raise ValueError("No players match the selected position groups in this sequence.")

    roster = pd.concat(chosen_players, ignore_index=True).drop_duplicates("nfl_id")
    tracks = base.loc[base["nfl_id"].isin(roster["nfl_id"])].copy()
    tracks["time"] = pd.to_datetime(tracks["time"], errors="coerce", utc=True)
    tracks[["x", "y"]] = tracks[["x", "y"]].apply(pd.to_numeric, errors="coerce")

    sequence_keys = []
    if dataset_name == "Combine":
        tracks = tracks.sort_values("time")
        first_events = tracks.drop_duplicates("nfl_id")[["nfl_id", "event_id"]]
        tracks = tracks.merge(first_events, on=["nfl_id", "event_id"], how="inner")
        sequence_keys = ["nfl_id", "event_id"]

    invalid = tracks[["time", "x", "y"]].isna().any(axis=1)
    if invalid.any():
        print(f"Skipped {int(invalid.sum())} row(s) with missing time or coordinates.")
        tracks = tracks.loc[~invalid].copy()
    if tracks.empty:
        raise ValueError("The selected sequence has no valid time and coordinate rows.")

    if sequence_keys:
        start_times = tracks.groupby(sequence_keys)["time"].transform("min")
    else:
        start_times = tracks["time"].min()
    tracks["_frame"] = (
        (tracks["time"] - start_times).dt.total_seconds().mul(10).round().astype(int)
    )
    tracks = tracks.drop_duplicates(["nfl_id", "_frame"], keep="first")
    frame_values = np.sort(tracks["_frame"].unique())
    if len(frame_values) > 600:
        frame_values = frame_values[
            np.linspace(0, len(frame_values) - 1, 600, dtype=int)
        ]

    player_ids = sorted(tracks["nfl_id"].unique())
    palette = plt.get_cmap("turbo")(
        np.linspace(0.05, 0.95, max(len(player_ids), 1))
    )
    player_colors = {
        nfl_id: palette[index] for index, nfl_id in enumerate(player_ids)
    }
    fig, ax = plt.subplots(figsize=(14, 6))
    draw_field(ax)
    player_lines = {}
    player_tracks = {}
    for nfl_id, player_data in tracks.groupby("nfl_id", sort=False):
        player_data = player_data.sort_values("_frame")
        player_tracks[nfl_id] = player_data
        color = player_colors[nfl_id]
        line, = ax.plot(
            [], [], color=color, alpha=0.55, linewidth=1.5, zorder=3
        )
        player_lines[nfl_id] = line

    player_scatters = {
        nfl_id: ax.scatter(
            [],
            [],
            s=48,
            color=[player_colors[nfl_id]],
            edgecolors="black",
            linewidths=0.45,
            zorder=4,
        )
        for nfl_id in player_tracks
    }
    title = dataset_name
    if dataset_name == "Combine":
        title += f" | {drill_name} | first attempt per player"
        if draft_year is not None:
            title += f" | {draft_year}"
    else:
        title += f" | game {game_id} | play {play_id}"
    title_artist = ax.set_title(title)
    roster = roster.copy()
    roster["nfl_position"] = roster["nfl_id"].map(
        tracks.drop_duplicates("nfl_id").set_index("nfl_id")["nfl_position"]
    )
    roster["color"] = roster["nfl_id"].map(
        {nfl_id: to_hex(color) for nfl_id, color in player_colors.items()}
    )
    handles = []
    for nfl_id in player_tracks:
        player = roster.loc[roster["nfl_id"].eq(nfl_id)].iloc[0]
        handles.append(
            Line2D(
                [0],
                [0],
                color=player_colors[nfl_id],
                marker="o",
                label=f"{player['display_name']} ({player['nfl_position']})",
                linewidth=1.5,
            )
        )
    ax.legend(
        handles=handles,
        title="Players",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=min(5, max(1, len(handles))),
        fontsize="small",
    )

    def update(frame):
        for nfl_id, player_data in player_tracks.items():
            visible = player_data.loc[player_data["_frame"].le(frame)]
            line = player_lines[nfl_id]
            scatter = player_scatters[nfl_id]
            if visible.empty:
                line.set_data([], [])
                scatter.set_offsets(np.empty((0, 2)))
                continue
            line.set_data(visible["x"], visible["y"])
            last = visible.iloc[-1]
            scatter.set_offsets(np.asarray([[last["x"], last["y"]]]))
        title_artist.set_text(f"{title} | {frame / 10:.1f} s")
        return [*player_lines.values(), *player_scatters.values(), title_artist]

    animation = FuncAnimation(
        fig, update, frames=frame_values, interval=100, blit=False, repeat=True
    )
    display(HTML(animation.to_jshtml()))
    plt.close(fig)
    roster_display = roster.sort_values("nfl_id").reset_index(drop=True)
    roster_html = roster_display.to_html(index=False, escape=True)
    for color in roster_display["color"].unique():
        swatch = (
            f'<span style="display:inline-block;width:2em;height:1em;'
            f'background-color:{color};border:1px solid #333;"></span>'
        )
        roster_html = roster_html.replace(f">{color}</td>", f">{swatch}</td>")
    display(HTML(roster_html))


def _unique_options(series):
    return sorted(series.dropna().unique().tolist())


def show_tracking_visualizer(tracking_sources):
    dataset_selector = widgets.Dropdown(
        options=list(tracking_sources), value="Combine", description="Dataset:"
    )
    position_groups = [*POSITION_GROUPS, "Other"]
    position_selector = widgets.SelectMultiple(
        options=position_groups,
        value=tuple(position_groups),
        description="Positions:",
        rows=len(position_groups),
    )
    game_selector = widgets.Dropdown(
        description="Game:", layout=widgets.Layout(width="380px")
    )
    play_selector = widgets.Dropdown(
        description="Play:", layout=widgets.Layout(width="260px")
    )
    year_selector = widgets.Dropdown(
        description="Draft year:", layout=widgets.Layout(width="220px")
    )
    drill_selector = widgets.Dropdown(
        description="Drill:", layout=widgets.Layout(width="500px")
    )
    run_button = widgets.Button(
        description="Animate movement", button_style="success"
    )
    animation_output = widgets.Output()

    def update_play_options(*_):
        dataset_name = dataset_selector.value
        if dataset_name == "Combine" or game_selector.value is None:
            return
        data = tracking_sources[dataset_name]
        plays = _unique_options(
            data.loc[data["game_id"].eq(game_selector.value), "play_id"]
        )
        play_selector.options = plays
        if plays:
            play_selector.value = plays[0]

    def update_combine_drills(*_):
        data = tracking_sources["Combine"]
        if year_selector.value is not None:
            data = data.loc[data["draft_year"].eq(year_selector.value)]
        selected_groups = position_selector.value
        if selected_groups:
            matching = data.loc[
                data["nfl_position"].map(position_group).isin(selected_groups)
            ]
        else:
            matching = data.iloc[0:0]
        player_counts = matching.groupby("drill_name")["nfl_id"].nunique()
        available_drills = [
            drill
            for drill in _unique_options(data["drill_name"])
            if player_counts.get(drill, 0) > 0
        ]
        drill_selector.options = [
            (f"{drill} ({player_counts[drill]} players)", drill)
            for drill in available_drills
        ]
        if available_drills:
            current = drill_selector.value
            drill_selector.value = (
                current
                if current in available_drills
                else max(available_drills, key=lambda drill: player_counts[drill])
            )

    def update_sequence_options(*_):
        dataset_name = dataset_selector.value
        is_combine = dataset_name == "Combine"
        year_selector.layout.display = "" if is_combine else "none"
        drill_selector.layout.display = "" if is_combine else "none"
        game_selector.layout.display = "none" if is_combine else ""
        play_selector.layout.display = "none" if is_combine else ""
        if is_combine:
            data = tracking_sources["Combine"]
            years = _unique_options(data["draft_year"])
            year_selector.options = [
                ("All years", None),
                *[(str(year), year) for year in years],
            ]
            year_selector.value = None
            update_combine_drills()
            return

        data = tracking_sources[dataset_name]
        games = _unique_options(data["game_id"])
        game_selector.options = games
        if games:
            game_selector.value = games[0]
            update_play_options()

    def run_animation(_):
        with animation_output:
            animation_output.clear_output(wait=True)
            try:
                kwargs = {"selected_groups": list(position_selector.value)}
                if dataset_selector.value == "Combine":
                    kwargs.update(
                        {
                            "draft_year": year_selector.value,
                            "drill_name": drill_selector.value,
                        }
                    )
                else:
                    kwargs.update(
                        {
                            "game_id": game_selector.value,
                            "play_id": play_selector.value,
                        }
                    )
                animate_tracking(
                    tracking_sources, dataset_selector.value, **kwargs
                )
            except (KeyError, TypeError, ValueError) as error:
                print(f"Unable to create animation: {error}")

    dataset_selector.observe(update_sequence_options, names="value")
    game_selector.observe(update_play_options, names="value")
    year_selector.observe(update_combine_drills, names="value")
    position_selector.observe(update_combine_drills, names="value")
    run_button.on_click(run_animation)
    update_sequence_options()
    display(
        widgets.VBox(
            [
                widgets.HTML(
                    "<b>Choose a tracking source and sequence.</b> "
                    "Game tracking uses one game/play; combine tracking uses "
                    "one drill and each player's first attempt."
                ),
                dataset_selector,
                widgets.HBox([game_selector, play_selector]),
                widgets.HBox([year_selector, drill_selector]),
                position_selector,
                widgets.HTML(
                    "All position groups are selected by default. Up to 10 "
                    "players are sampled per selected group; each player has a "
                    "distinct color shown in the legend and roster."
                ),
                run_button,
                animation_output,
            ]
        )
    )
