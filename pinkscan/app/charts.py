"""Plotly figures for the performance page, in the PinkScan palette (light or dark)."""

import plotly.graph_objects as go

PALETTES = {
    False: {
        "text": "#1D1D1F",
        "grid": "#F7D3E3",
        "line": "#E0106F",
        "line_soft": "#6E0A3C",
        "muted": "#9C7F8B",
        "scale": [[0, "#FFE0EE"], [0.5, "#FF8CC0"], [1, "#E0106F"]],
    },
    True: {
        "text": "#F5F5F7",
        "grid": "rgba(255,255,255,0.08)",
        "line": "#FF4F9E",
        "line_soft": "#FFC2DD",
        "muted": "#C9A3B4",
        "scale": [[0, "#3D1429"], [0.5, "#A8004F"], [1, "#F0217F"]],
    },
}


def _style(fig: go.Figure, dark: bool, **layout) -> go.Figure:
    colors = PALETTES[dark]
    axis = {key: colors["grid"] for key in ("gridcolor", "zerolinecolor", "linecolor")}
    axis["automargin"] = True
    axis["title_standoff"] = 14
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": colors["text"], "size": 14},
        margin={"t": 24, "b": 10, "l": 10, "r": 10},
        **layout,
    )
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def confusion_matrix(
    confusion: dict, class_labels: tuple[str, str], axis_titles: tuple[str, str], dark: bool
) -> go.Figure:
    """2x2 heatmap; rows are dataset labels, columns model outputs (benign, malignant)."""
    counts = [[confusion["tn"], confusion["fp"]], [confusion["fn"], confusion["tp"]]]
    fig = go.Figure(
        go.Heatmap(
            z=counts,
            x=list(class_labels),
            y=list(class_labels),
            text=counts,
            texttemplate="%{text}",
            textfont={"size": 22, "family": "Inter, sans-serif"},
            colorscale=PALETTES[dark]["scale"],
            showscale=False,
            hoverinfo="skip",
        )
    )
    return _style(
        fig,
        dark,
        xaxis_title=axis_titles[1],
        yaxis_title=axis_titles[0],
        yaxis_autorange="reversed",
        height=360,
    )


def roc_curve(
    fpr: list[float],
    tpr: list[float],
    operating_point: tuple[float, float],
    labels: dict[str, str],
    dark: bool,
) -> go.Figure:
    colors = PALETTES[dark]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line={"dash": "dot", "color": colors["muted"]},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=labels["curve"],
            line={"shape": "hv", "color": colors["line"], "width": 2.5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[operating_point[0]],
            y=[operating_point[1]],
            mode="markers",
            marker={"size": 12, "symbol": "x", "color": colors["line_soft"]},
            name=labels["operating_point"],
        )
    )
    return _style(
        fig,
        dark,
        xaxis_title=labels["x"],
        yaxis_title=labels["y"],
        height=360,
        xaxis_range=[0, 1],
        yaxis_range=[0, 1.02],
        legend={"orientation": "h", "y": -0.32},
    )


def training_curves(history: dict, metric: str, labels: dict[str, str], dark: bool) -> go.Figure:
    """Train and validation ``metric`` across head training then fine-tuning."""
    colors = PALETTES[dark]
    head_epochs = len(history["head"][metric])
    fig = go.Figure()
    series = (
        (metric, labels["train"], {"color": colors["line"], "width": 2.5}),
        (f"val_{metric}", labels["validation"], {"color": colors["line_soft"], "dash": "dot"}),
    )
    for key, name, line in series:
        values = history["head"][key] + history["finetune"][key]
        x = list(range(1, len(values) + 1))
        fig.add_trace(go.Scatter(x=x, y=values, name=name, mode="lines+markers", line=line))
    fig.add_vline(x=head_epochs + 0.5, line_dash="dash", line_color=colors["muted"])
    fig.add_annotation(
        x=head_epochs + 0.5,
        y=1,
        yref="paper",
        text=labels["finetune"],
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
    )
    return _style(
        fig,
        dark,
        xaxis_title=labels["x"],
        yaxis_title=labels["y"],
        height=340,
        legend={"orientation": "h", "y": -0.36},
    )
