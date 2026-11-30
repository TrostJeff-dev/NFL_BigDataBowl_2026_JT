import ipywidgets as widgets
from IPython.display import display

from tracking_animation import animate_tracking, position_group


SKILL_DRILL_GROUPS = {
    "SKILL_DRILLS_WR": ("WR",),
    "SKILL_DRILLS_DB": ("CB", "DB"),
}


def show_skill_position_visualizer(combine_tracking):
    """Animate every WR, CB, or DB player in the selected skill drill."""
    required = {
        "draft_year",
        "drill_type",
        "drill_name",
        "event_id",
        "nfl_id",
        "nfl_position",
        "display_name",
        "time",
        "x",
        "y",
    }
    missing = required.difference(combine_tracking.columns)
    if missing:
        raise ValueError(
            f"Combine tracking is missing required columns: {sorted(missing)}"
        )

    drill_type_selector = widgets.Dropdown(
        options=[
            ("Wide receiver drills", "SKILL_DRILLS_WR"),
            ("Defensive back drills (CB and DB)", "SKILL_DRILLS_DB"),
        ],
        value="SKILL_DRILLS_WR",
        description="Drill group:",
        layout=widgets.Layout(width="380px"),
    )
    year_selector = widgets.Dropdown(
        description="Draft year:",
        layout=widgets.Layout(width="220px"),
    )
    drill_selector = widgets.Dropdown(
        description="Drill:",
        layout=widgets.Layout(width="550px"),
    )
    run_button = widgets.Button(
        description="Animate all players",
        button_style="success",
    )
    animation_output = widgets.Output()

    def update_drill_options(*_):
        drill_type = drill_type_selector.value
        groups = SKILL_DRILL_GROUPS[drill_type]
        data = combine_tracking.loc[
            combine_tracking["drill_type"].eq(drill_type)
        ]
        if year_selector.value is not None:
            data = data.loc[data["draft_year"].eq(year_selector.value)]

        matching = data.loc[data["nfl_position"].map(position_group).isin(groups)]
        player_counts = matching.groupby("drill_name")["nfl_id"].nunique()
        available_drills = sorted(
            player_counts[player_counts.gt(0)].index.tolist()
        )
        drill_selector.options = [
            (f"{drill} ({player_counts[drill]} players)", drill)
            for drill in available_drills
        ]
        if available_drills:
            current = drill_selector.value
            drill_selector.value = (
                current if current in available_drills else available_drills[0]
            )
        else:
            drill_selector.value = None

    def update_year_options(*_):
        years = sorted(
            combine_tracking.loc[
                combine_tracking["drill_type"].isin(SKILL_DRILL_GROUPS),
                "draft_year",
            ]
            .dropna()
            .unique()
            .tolist()
        )
        year_selector.options = [
            ("All years", None),
            *[(str(year), year) for year in years],
        ]
        year_selector.value = None
        update_drill_options()

    def run_animation(_):
        with animation_output:
            animation_output.clear_output(wait=True)
            if drill_selector.value is None:
                print("No players are available for the selected drill group and year.")
                return

            animate_tracking(
                {"Combine": combine_tracking},
                "Combine",
                selected_groups=SKILL_DRILL_GROUPS[drill_type_selector.value],
                draft_year=year_selector.value,
                drill_name=drill_selector.value,
                drill_type=drill_type_selector.value,
                include_all_players=True,
            )

    drill_type_selector.observe(update_drill_options, names="value")
    year_selector.observe(update_drill_options, names="value")
    run_button.on_click(run_animation)
    update_year_options()

    display(
        widgets.VBox(
            [
                widgets.HTML(
                    "<b>All eligible players are included.</b> "
                    "WR drills show WRs; DB drills show CBs and DBs. "
                    "Each player is animated on their first attempt."
                ),
                drill_type_selector,
                year_selector,
                drill_selector,
                run_button,
                animation_output,
            ]
        )
    )
