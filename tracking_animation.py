import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, display
from matplotlib.animation import FuncAnimation
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle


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
DIRECTION_ARROW_SCALE = 5
ORIENTATION_ARROW_LENGTH = 2
GAME_POSITION_GROUPS = ("WR", "CB", "DB")


def position_group(position):
    position = str(position).strip().upper()
    return next(
        (group for group, positions in POSITION_GROUPS.items() if position in positions),
        "Other",
    )


def tracking_angle_components(angle_degrees):
    angle = np.deg2rad(angle_degrees)
    # Tracking angles are clockwise from the positive y-axis.
    return np.sin(angle), np.cos(angle)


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
    drill_type=None,
    include_all_players=False,
    player_play=None,
):
    data = tracking_sources[dataset_name]
    required = {"nfl_id", "nfl_position", "display_name", "time", "x", "y"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"{dataset_name} is missing required columns: {sorted(missing)}")

    ball_base = data.iloc[0:0].copy()
    play_context_rows = None
    if dataset_name == "Combine":
        required_combine = {"drill_name", "event_id", "draft_year"}
        if drill_type is not None:
            required_combine.add("drill_type")
        missing_combine = required_combine.difference(data.columns)
        if missing_combine:
            raise ValueError(
                f"Combine tracking is missing required columns: {sorted(missing_combine)}"
            )
        base = data.loc[data["drill_name"].eq(drill_name)].copy()
        if drill_type is not None:
            base = base.loc[base["drill_type"].eq(drill_type)]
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
        ball_mask = base["nfl_id"].isna()
        if "entity_type" in base.columns:
            ball_mask |= (
                base["entity_type"]
                .astype("string")
                .str.upper()
                .eq("BALL")
                .fillna(False)
            )
        ball_base = base.loc[ball_mask].copy()
        base = base.loc[~ball_mask].copy()
        if player_play is not None:
            required_play = {"game_id", "play_id", "nfl_id"}
            missing_play = required_play.difference(player_play.columns)
            if missing_play:
                raise ValueError(
                    "player_play is missing required columns: "
                    f"{sorted(missing_play)}"
                )
            play_context_rows = player_play.loc[
                player_play["game_id"].eq(game_id)
                & player_play["play_id"].eq(play_id)
            ].copy()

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
        count = len(eligible) if include_all_players else min(
            SAMPLE_PER_POSITION, len(eligible)
        )
        if count:
            chosen = eligible if include_all_players else eligible.sample(
                n=count, random_state=42
            )
            chosen_players.append(chosen)
            print(f"{group}: selected {count} of {len(eligible)} available player(s).")
        else:
            print(f"{group}: no players available in this sequence.")
    if not chosen_players:
        raise ValueError("No players match the selected position groups in this sequence.")

    roster = pd.concat(chosen_players, ignore_index=True).drop_duplicates("nfl_id")
    tracks = base.loc[base["nfl_id"].isin(roster["nfl_id"])].copy()
    tracks["time"] = pd.to_datetime(tracks["time"], errors="coerce", utc=True)
    numeric_columns = [
        column for column in ("x", "y", "dis", "o", "dir") if column in tracks.columns
    ]
    tracks[numeric_columns] = tracks[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    ball_tracks = ball_base.copy()
    if not ball_tracks.empty:
        ball_tracks["time"] = pd.to_datetime(
            ball_tracks["time"], errors="coerce", utc=True
        )
        ball_tracks[["x", "y"]] = ball_tracks[["x", "y"]].apply(
            pd.to_numeric, errors="coerce"
        )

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
    if not ball_tracks.empty:
        invalid_ball = ball_tracks[["time", "x", "y"]].isna().any(axis=1)
        if invalid_ball.any():
            print(
                f"Skipped {int(invalid_ball.sum())} ball row(s) with missing "
                "time or coordinates."
            )
            ball_tracks = ball_tracks.loc[~invalid_ball].copy()

    if sequence_keys:
        start_times = tracks.groupby(sequence_keys)["time"].transform("min")
    else:
        start_times = tracks["time"].min()
        if not ball_tracks.empty:
            start_times = min(start_times, ball_tracks["time"].min())
    tracks["_frame"] = (
        (tracks["time"] - start_times).dt.total_seconds().mul(10).round().astype(int)
    )
    tracks = tracks.drop_duplicates(["nfl_id", "_frame"], keep="first")
    frame_arrays = [tracks["_frame"].unique()]
    if not ball_tracks.empty:
        ball_tracks["_frame"] = (
            (ball_tracks["time"] - start_times)
            .dt.total_seconds()
            .mul(10)
            .round()
            .astype(int)
        )
        ball_tracks = ball_tracks.drop_duplicates("_frame", keep="last")
        frame_arrays.append(ball_tracks["_frame"].unique())
    frame_values = np.sort(np.concatenate(frame_arrays))
    event_labels_by_frame = {}
    if dataset_name != "Combine" and "event" in base.columns:
        event_rows = base.loc[base["event"].notna(), ["time", "event"]].copy()
        if not event_rows.empty:
            event_rows["time"] = pd.to_datetime(
                event_rows["time"], errors="coerce", utc=True
            )
            event_rows["event"] = event_rows["event"].astype("string").str.strip()
            event_rows = event_rows.loc[
                event_rows["time"].notna()
                & event_rows["event"].notna()
                & event_rows["event"].ne("")
                & ~event_rows["event"].str.upper().isin({"NA", "N/A"})
            ].copy()
            event_rows["_frame"] = (
                (event_rows["time"] - start_times)
                .dt.total_seconds()
                .mul(10)
                .round()
                .astype(int)
            )
            event_labels_by_frame = (
                event_rows.drop_duplicates(["_frame", "event"])
                .groupby("_frame")["event"]
                .apply(lambda events: " / ".join(events.astype(str)))
                .to_dict()
            )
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
    direction_arrows = {}
    orientation_arrows = {}
    for nfl_id, player_data in tracks.groupby("nfl_id", sort=False):
        player_data = player_data.sort_values("_frame")
        player_tracks[nfl_id] = player_data
        color = player_colors[nfl_id]
        line, = ax.plot(
            [], [], color=color, alpha=0.55, linewidth=1.5, zorder=3
        )
        player_lines[nfl_id] = line
        if {"dir", "dis"}.issubset(player_data.columns):
            arrow = FancyArrowPatch(
                (0, 0),
                (0, 0),
                arrowstyle="-|>",
                mutation_scale=8,
                color="#00e5ff",
                linewidth=1.2,
                zorder=5,
                visible=False,
            )
            ax.add_patch(arrow)
            direction_arrows[nfl_id] = arrow
        if "o" in player_data.columns:
            arrow = FancyArrowPatch(
                (0, 0),
                (0, 0),
                arrowstyle="-|>",
                mutation_scale=8,
                color="white",
                linewidth=1.2,
                zorder=5,
                visible=False,
            )
            ax.add_patch(arrow)
            orientation_arrows[nfl_id] = arrow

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
    ball_line = None
    ball_scatter = None
    if not ball_tracks.empty:
        ball_line, = ax.plot(
            [], [], color="#ffbf00", linewidth=1.8, zorder=5, label="Football path"
        )
        ball_scatter = ax.scatter(
            [],
            [],
            s=75,
            marker="D",
            color="#8b4513",
            edgecolors="white",
            linewidths=0.8,
            zorder=6,
            label="Football",
        )
    title = dataset_name
    if dataset_name == "Combine":
        title += f" | {drill_name}"
        if drill_type is not None:
            title += f" | {drill_type}"
        title += " | first attempt per player"
        if draft_year is not None:
            title += f" | {draft_year}"
    else:
        title += f" | Game ID {game_id} | Play ID {play_id}"
    title_artist = ax.set_title(title, pad=26)
    event_artist = None
    if event_labels_by_frame:
        event_artist = ax.text(
            0.5,
            0.96,
            "",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize="small",
            color="white",
            bbox={"facecolor": "black", "alpha": 0.55, "edgecolor": "none"},
            zorder=7,
        )
    arrow_labels = []
    if direction_arrows:
        arrow_labels.append(
            f"cyan: direction (length scaled {DIRECTION_ARROW_SCALE}x by dis)"
        )
    if orientation_arrows:
        arrow_labels.append("white: orientation")
    if arrow_labels:
        ax.text(
            0.01,
            0.98,
            " | ".join(arrow_labels),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize="small",
            color="white",
            bbox={"facecolor": "black", "alpha": 0.55, "edgecolor": "none"},
            zorder=7,
        )
    roster = roster.copy()
    if dataset_name != "Combine":
        roster.insert(0, "game_id", game_id)
        roster.insert(1, "play_id", play_id)
    roster["nfl_position"] = roster["nfl_id"].map(
        tracks.drop_duplicates("nfl_id").set_index("nfl_id")["nfl_position"]
    )
    roster["color"] = roster["nfl_id"].map(
        {nfl_id: to_hex(color) for nfl_id, color in player_colors.items()}
    )
    if "dis" in tracks.columns:
        distance_by_player = (
            tracks.groupby("nfl_id")["dis"]
            .sum(min_count=1)
            .rename("distance_traveled_yards")
        )
        roster = roster.merge(distance_by_player, on="nfl_id", how="left")
    if play_context_rows is not None and not play_context_rows.empty:
        player_context_columns = [
            "lined_up_position",
            "receiver_alignment",
            "route_ran",
            "coverage_assignment",
            "coverage_assignment_at_snap",
            "separation_at_pass_forward",
            "cushion",
            "target",
            "rec_yards",
        ]
        available_context = [
            column
            for column in player_context_columns
            if column in play_context_rows.columns
        ]
        if available_context:
            player_context = play_context_rows[
                ["nfl_id", *available_context]
            ].drop_duplicates("nfl_id")
            roster = roster.merge(player_context, on="nfl_id", how="left")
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
            direction_arrow = direction_arrows.get(nfl_id)
            orientation_arrow = orientation_arrows.get(nfl_id)
            if visible.empty:
                line.set_data([], [])
                scatter.set_offsets(np.empty((0, 2)))
                if direction_arrow is not None:
                    direction_arrow.set_visible(False)
                if orientation_arrow is not None:
                    orientation_arrow.set_visible(False)
                continue
            line.set_data(visible["x"], visible["y"])
            last = visible.iloc[-1]
            scatter.set_offsets(np.asarray([[last["x"], last["y"]]]))
            if direction_arrow is not None:
                if pd.notna(last["dir"]) and pd.notna(last["dis"]):
                    direction_x, direction_y = tracking_angle_components(last["dir"])
                    distance = max(float(last["dis"]), 0) * DIRECTION_ARROW_SCALE
                    direction_arrow.set_positions(
                        (last["x"], last["y"]),
                        (
                            last["x"] + distance * direction_x,
                            last["y"] + distance * direction_y,
                        ),
                    )
                    direction_arrow.set_visible(distance > 0)
                else:
                    direction_arrow.set_visible(False)
            if orientation_arrow is not None:
                if pd.notna(last["o"]):
                    orientation_x, orientation_y = tracking_angle_components(last["o"])
                    orientation_arrow.set_positions(
                        (last["x"], last["y"]),
                        (
                            last["x"]
                            + ORIENTATION_ARROW_LENGTH * orientation_x,
                            last["y"]
                            + ORIENTATION_ARROW_LENGTH * orientation_y,
                        ),
                    )
                    orientation_arrow.set_visible(True)
                else:
                    orientation_arrow.set_visible(False)
        if ball_line is not None and ball_scatter is not None:
            visible_ball = ball_tracks.loc[ball_tracks["_frame"].le(frame)]
            if visible_ball.empty:
                ball_line.set_data([], [])
                ball_scatter.set_offsets(np.empty((0, 2)))
            else:
                ball_line.set_data(visible_ball["x"], visible_ball["y"])
                last_ball = visible_ball.iloc[-1]
                ball_scatter.set_offsets(
                    np.asarray([[last_ball["x"], last_ball["y"]]])
                )
        title_artist.set_text(f"{title} | {frame / 10:.1f} s")
        if event_artist is not None:
            previous_events = [
                event_frame
                for event_frame in event_labels_by_frame
                if event_frame <= frame
            ]
            event_label = (
                event_labels_by_frame[max(previous_events)]
                if previous_events
                else ""
            )
            event_artist.set_text(
                f"Event: {event_label}" if event_label else ""
            )
        artists = [
            *player_lines.values(),
            *player_scatters.values(),
            *direction_arrows.values(),
            *orientation_arrows.values(),
            title_artist,
        ]
        if event_artist is not None:
            artists.append(event_artist)
        if ball_line is not None and ball_scatter is not None:
            artists.extend([ball_line, ball_scatter])
        return artists

    animation = FuncAnimation(
        fig, update, frames=frame_values, interval=100, blit=False, repeat=True
    )
    if dataset_name != "Combine" and ball_tracks.empty:
        print("No identifiable football tracking rows are available for this play.")
    if dataset_name != "Combine":
        context_columns = [
            "play_description",
            "quarter",
            "down",
            "yards_to_go",
            "possession_team",
            "offense_formation",
            "team_coverage_man_zone",
            "team_coverage_type",
        ]
        context_values = [
            {"Play detail": "Game ID", "Value": str(game_id)},
            {"Play detail": "Play ID", "Value": str(play_id)},
        ]
        if play_context_rows is not None:
            for column in context_columns:
                if column not in play_context_rows.columns:
                    continue
                values = play_context_rows[column].dropna().astype(str).unique()
                if len(values):
                    context_values.append(
                        {
                            "Play detail": column.replace("_", " "),
                            "Value": ", ".join(values),
                        }
                    )
        display(
            HTML(
                pd.DataFrame(context_values).to_html(
                    index=False, escape=True
                )
            )
        )
    display(HTML(animation.to_jshtml()))
    if ball_scatter is not None:
        display(
            HTML(
                "<small>Football marker and trail are shown when the selected "
                "tracking rows contain identifiable ball coordinates.</small>"
            )
        )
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


def show_tracking_visualizer(tracking_sources, player_play=None):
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
        description="Game ID:", layout=widgets.Layout(width="380px")
    )
    play_selector = widgets.Dropdown(
        description="Play ID:", layout=widgets.Layout(width="260px")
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
        data = data.loc[
            data["nfl_position"].map(position_group).isin(position_selector.value)
        ]
        plays = _unique_options(
            data.loc[data["game_id"].eq(game_selector.value), "play_id"]
        )
        play_selector.options = plays
        if plays:
            current = play_selector.value
            play_selector.value = current if current in plays else plays[0]
        else:
            play_selector.value = None

    def update_game_options(*_):
        dataset_name = dataset_selector.value
        if dataset_name == "Combine":
            return
        data = tracking_sources[dataset_name]
        matching = data.loc[
            data["nfl_position"].map(position_group).isin(position_selector.value)
        ]
        games = _unique_options(matching["game_id"])
        current = game_selector.value
        game_selector.options = games
        if games:
            game_selector.value = current if current in games else games[0]
            update_play_options()
        else:
            game_selector.value = None
            play_selector.options = []
            play_selector.value = None

    def update_combine_drills(*_):
        if dataset_selector.value != "Combine":
            return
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
        available_groups = (
            position_groups if is_combine else list(GAME_POSITION_GROUPS)
        )
        position_selector.options = available_groups
        position_selector.value = tuple(available_groups)
        position_selector.rows = len(available_groups)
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

        update_game_options()

    def run_animation(_):
        with animation_output:
            animation_output.clear_output(wait=True)
            try:
                if dataset_selector.value == "Combine":
                    animate_tracking(
                        tracking_sources,
                        dataset_selector.value,
                        selected_groups=list(position_selector.value),
                        draft_year=year_selector.value,
                        drill_name=drill_selector.value,
                        player_play=player_play,
                    )
                else:
                    animate_tracking(
                        tracking_sources,
                        dataset_selector.value,
                        selected_groups=list(position_selector.value),
                        game_id=game_selector.value,
                        play_id=play_selector.value,
                        include_all_players=True,
                        player_play=player_play,
                    )
            except (KeyError, TypeError, ValueError) as error:
                print(f"Unable to create animation: {error}")

    dataset_selector.observe(update_sequence_options, names="value")
    game_selector.observe(update_play_options, names="value")
    year_selector.observe(update_combine_drills, names="value")
    position_selector.observe(update_combine_drills, names="value")
    position_selector.observe(update_game_options, names="value")
    run_button.on_click(run_animation)
    update_sequence_options()
    display(
        widgets.VBox(
            [
                widgets.HTML(
                    "<b>Choose a tracking source and sequence.</b> "
                    "Game tracking uses one game/play; combine tracking uses "
                    "one drill and each player's first attempt. Game tracking "
                    "is limited to WR, CB, and DB position groups."
                ),
                dataset_selector,
                widgets.HBox([game_selector, play_selector]),
                widgets.HBox([year_selector, drill_selector]),
                position_selector,
                widgets.HTML(
                    "Game selectors include every game and play with the "
                    "selected WR, CB, and DB groups in the chosen season. "
                    "Game animations include all matching players; combine "
                    "animations sample up to 10 players per selected group. "
                    "Each player has a distinct color shown in the legend and roster."
                ),
                run_button,
                animation_output,
            ]
        )
    )
