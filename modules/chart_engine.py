"""
Chart Engine Module.

Creates Plotly visualizations from validated chart intents.
"""

from typing import Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def create_bar_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str) -> go.Figure:
    """Create a bar chart."""
    if x_col not in df.columns or y_col not in df.columns:
        raise ValueError(f"Columns '{x_col}' or '{y_col}' not found in DataFrame")

    colors = ["#10b981", "#059669", "#047857", "#34d399", "#6ee7b7", "#065f46", "#a7f3d0"]
    return px.bar(df, x=x_col, y=y_col, title=title, color_discrete_sequence=colors)


def create_line_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str) -> go.Figure:
    """Create a line chart."""
    if x_col not in df.columns or y_col not in df.columns:
        raise ValueError(f"Columns '{x_col}' or '{y_col}' not found in DataFrame")

    line_df = df.copy()
    if pd.api.types.is_datetime64_any_dtype(line_df[x_col]) or line_df[x_col].dtype == object:
        try:
            parsed = pd.to_datetime(line_df[x_col], errors="coerce")
            if parsed.notna().any():
                line_df[x_col] = parsed
        except Exception:
            pass
    line_df = line_df.sort_values(x_col)

    colors = ["#10b981", "#059669", "#047857", "#34d399", "#6ee7b7", "#065f46", "#a7f3d0"]
    fig = px.line(line_df, x=x_col, y=y_col, title=title, markers=True, color_discrete_sequence=colors)
    fig.update_traces(
        line=dict(width=3, shape="spline"),
        marker=dict(size=8, symbol="circle", line=dict(width=2, color="#0a0a0a")),
    )
    return fig


def create_pie_chart(df: pd.DataFrame, names_col: str, values_col: str, title: str) -> go.Figure:
    """Create a donut chart."""
    if names_col not in df.columns or values_col not in df.columns:
        raise ValueError(f"Columns '{names_col}' or '{values_col}' not found in DataFrame")

    pie_df = df.copy()
    colors = ["#10b981", "#059669", "#047857", "#34d399", "#6ee7b7", "#065f46", "#a7f3d0", "#022c22", "#d1fae5"]

    if len(pie_df) > 8:
        top_df = pie_df.nlargest(7, values_col)
        other_val = pie_df.loc[~pie_df.index.isin(top_df.index), values_col].sum()
        other_df = pd.DataFrame([{names_col: "Other", values_col: other_val}])
        pie_df = pd.concat([top_df, other_df], ignore_index=True)

    return px.pie(
        pie_df,
        names=names_col,
        values=values_col,
        title=title,
        color_discrete_sequence=colors,
        hole=0.4,
    )


def create_scatter_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str) -> go.Figure:
    """Create a scatter chart."""
    if x_col not in df.columns or y_col not in df.columns:
        raise ValueError(f"Columns '{x_col}' or '{y_col}' not found in DataFrame")

    colors = ["#10b981", "#059669", "#047857", "#34d399"]
    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        title=title,
        color_discrete_sequence=colors,
        opacity=0.7,
    )
    fig.update_traces(marker=dict(size=10, line=dict(width=1, color="#0a0a0a")))
    return fig


def create_histogram(df: pd.DataFrame, x_col: str, title: str) -> go.Figure:
    """Create a histogram for a numeric distribution."""
    if x_col not in df.columns:
        raise ValueError(f"Column '{x_col}' not found in DataFrame")
    if not pd.api.types.is_numeric_dtype(df[x_col]):
        raise ValueError(f"Histogram requires a numeric x-axis column, got '{x_col}'.")

    fig = px.histogram(
        df,
        x=x_col,
        title=title,
        color_discrete_sequence=["#10b981"],
        nbins=min(25, max(10, int(df[x_col].nunique()))),
    )
    return fig


def create_radar_chart(df: pd.DataFrame, names_col: str, values_col: str, title: str) -> go.Figure:
    """Create a radar chart."""
    if names_col not in df.columns or values_col not in df.columns:
        raise ValueError(f"Columns '{names_col}' or '{values_col}' not found in DataFrame")
    
    radar_df = df.groupby(names_col, as_index=False)[values_col].sum()
    if len(radar_df) > 8:
        radar_df = radar_df.nlargest(8, values_col)
        
    fig = px.line_polar(
        radar_df, r=values_col, theta=names_col, line_close=True, title=title,
        color_discrete_sequence=["#10b981"]
    )
    fig.update_traces(fill='toself', opacity=0.6)
    return fig


def create_dot_plot(df: pd.DataFrame, x_col: str, y_col: str, title: str) -> go.Figure:
    """Create a categorical dot plot."""
    if x_col not in df.columns or y_col not in df.columns:
        raise ValueError(f"Columns missing in DataFrame")
    
    fig = px.scatter(
        df, x=x_col, y=y_col, title=title, 
        color_discrete_sequence=["#34d399"]
    )
    fig.update_traces(marker=dict(size=12, line=dict(width=2, color="#059669")))
    # Make them stand out by adding stem lines down to zero
    for idx, row in df.iterrows():
        fig.add_shape(
            type="line", x0=row[x_col], y0=0, x1=row[x_col], y1=row[y_col],
            line=dict(color="#059669", width=2, dash="dot")
        )
    return fig


def create_area_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str) -> go.Figure:
    """Create a filled area chart."""
    if x_col not in df.columns or y_col not in df.columns:
        raise ValueError(f"Columns missing in DataFrame")
    
    area_df = df.sort_values(x_col)
    fig = px.area(
        area_df, x=x_col, y=y_col, title=title,
        color_discrete_sequence=["#10b981"]
    )
    fig.update_traces(mode="lines+markers", marker=dict(size=6))
    return fig


def create_step_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str) -> go.Figure:
    """Create a step line chart."""
    if x_col not in df.columns or y_col not in df.columns:
        raise ValueError(f"Columns missing in DataFrame")
    
    step_df = df.sort_values(x_col)
    fig = px.line(
        step_df, x=x_col, y=y_col, title=title,
        color_discrete_sequence=["#34d399"]
    )
    fig.update_traces(line_shape="hv", line=dict(width=3))
    return fig


def create_sparkline(df: pd.DataFrame, x_col: str, y_col: str, title: str) -> go.Figure:
    """Create a minimalist sparkline."""
    if x_col not in df.columns or y_col not in df.columns:
        raise ValueError(f"Columns missing in DataFrame")

    spark_df = df.sort_values(x_col)
    fig = px.line(spark_df, x=x_col, y=y_col, title=title, color_discrete_sequence=["#6ee7b7"])
    fig.update_traces(line=dict(width=4, shape="spline"))
    # Sparklines typically hide axes
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def create_box_plot(df: pd.DataFrame, x_col: str, y_col: str, title: str) -> go.Figure:
    """Create a box plot for distribution analysis."""
    if x_col not in df.columns or y_col not in df.columns:
        raise ValueError(f"Columns missing in DataFrame")

    fig = px.box(
        df, x=x_col, y=y_col, title=title,
        color_discrete_sequence=["#059669"]
    )
    fig.update_traces(marker=dict(color="#10b981", outliercolor="#34d399", line=dict(outliercolor="#34d399")))
    return fig


def create_bubble_chart(df: pd.DataFrame, x_col: str, y_col: str, size_col: str, title: str) -> go.Figure:
    """Create a bubble chart (scatter with size dimension)."""
    if x_col not in df.columns or y_col not in df.columns or size_col not in df.columns:
        raise ValueError(f"Columns missing in DataFrame")
        
    fig = px.scatter(
        df, x=x_col, y=y_col, size=size_col, title=title,
        color_discrete_sequence=["#10b981"], size_max=40, opacity=0.7
    )
    fig.update_traces(marker=dict(line=dict(width=2, color="#0a0a0a")))
    return fig


def create_violin_plot(df: pd.DataFrame, x_col: str, y_col: str, title: str) -> go.Figure:
    """Create a violin plot."""
    if x_col not in df.columns or y_col not in df.columns:
        raise ValueError(f"Columns missing in DataFrame")

    fig = px.violin(
        df, x=x_col, y=y_col, title=title, box=True, points="all",
        color_discrete_sequence=["#059669"]
    )
    return fig


def create_treemap(df: pd.DataFrame, path_cols: list, values_col: str, title: str) -> go.Figure:
    """Create a hierarchical treemap."""
    valid_paths = [c for c in path_cols if c in df.columns]
    if not valid_paths or values_col not in df.columns:
        raise ValueError(f"Path or Value columns missing in DataFrame")

    # Replace negatives/zeros for treemap which only accepts positive values
    tree_df = df.copy()
    tree_df = tree_df[tree_df[values_col] > 0]
    
    if tree_df.empty:
        raise ValueError("No positive values available for treemap.")

    fig = px.treemap(
        tree_df, path=valid_paths, values=values_col, title=title,
        color_discrete_sequence=["#10b981", "#059669", "#047857", "#065f46", "#34d399"]
    )
    fig.update_traces(root_color="rgba(0,0,0,0)", marker=dict(line=dict(width=2, color="#0a0a0a")))
    return fig


def _resolve_axis_columns(chart_type: str, df: pd.DataFrame, params: dict) -> Tuple[str, Optional[str]]:
    """Resolve only safe axis defaults derived from validated chart intent fields."""
    x_col = params.get("x_axis")
    y_col = params.get("y_axis")
    group_by = params.get("group_by")
    metrics = params.get("metrics") or []

    if not x_col and group_by and group_by in df.columns:
        x_col = group_by

    if chart_type == "histogram":
        if not x_col and metrics:
            candidate = metrics[0].get("column")
            if candidate in df.columns:
                x_col = candidate
        if not x_col or x_col not in df.columns:
            raise ValueError("Histogram x-axis is missing or invalid.")
        return x_col, None

    if not y_col and metrics:
        candidate = metrics[0].get("column")
        if candidate in df.columns:
            y_col = candidate

    if not x_col or x_col not in df.columns:
        raise ValueError("x-axis is missing or invalid for this chart.")
    if not y_col or y_col not in df.columns:
        raise ValueError("y-axis is missing or invalid for this chart.")

    return x_col, y_col


def render_chart(chart_type: str, df: pd.DataFrame, params: dict) -> go.Figure:
    """Render a chart based on type and parameters."""
    if df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data available to display", showarrow=False, font=dict(size=16))
        return fig

    chart_type = str(chart_type or "bar").lower()
    title = params.get("title", f"{chart_type.capitalize()} Chart")
    x_col, y_col = _resolve_axis_columns(chart_type, df, params)

    if chart_type in ["pie", "donut", "radar"]:
        fig = create_pie_chart(df, x_col, y_col, title) if chart_type in ["pie", "donut"] else create_radar_chart(df, x_col, y_col, title)
    elif chart_type == "bar":
        fig = create_bar_chart(df, x_col, y_col, title)
    elif chart_type == "line":
        fig = create_line_chart(df, x_col, y_col, title)
    elif chart_type == "scatter":
        fig = create_scatter_chart(df, x_col, y_col, title)
    elif chart_type == "histogram":
        fig = create_histogram(df, x_col, title)
    elif chart_type == "dot":
        fig = create_dot_plot(df, x_col, y_col, title)
    elif chart_type == "area":
        fig = create_area_chart(df, x_col, y_col, title)
    elif chart_type == "step":
        fig = create_step_chart(df, x_col, y_col, title)
    elif chart_type == "sparkline":
        fig = create_sparkline(df, x_col, y_col, title)
    elif chart_type == "box":
        fig = create_box_plot(df, x_col, y_col, title)
    elif chart_type == "bubble":
        # we will use the numeric column for size as well if missing
        fig = create_bubble_chart(df, x_col, y_col, y_col, title)
    elif chart_type == "violin":
        fig = create_violin_plot(df, x_col, y_col, title)
    elif chart_type == "treemap":
        fig = create_treemap(df, [x_col], y_col, title)
    else:
        raise ValueError(f"Unsupported chart type '{chart_type}'.")

    currency_keywords = ["amount", "revenue", "price", "cost", "payment", "value", "salary"]
    metric_col = y_col or x_col
    is_currency = bool(metric_col) and any(keyword in metric_col.lower() for keyword in currency_keywords)

    tick_format = "$,.0f" if is_currency and chart_type != "histogram" else ",.0f"
    hover_format = "$,.2f" if is_currency and chart_type != "histogram" else ",.2f"

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12, color="#d1d5db"),
        title=dict(text=f"<b>{title}</b>", font=dict(size=16, color="#10b981"), x=0.02, y=0.95),
        margin=dict(l=40, r=40, t=60, b=40),
        hovermode="x unified" if chart_type not in ["pie", "donut", "treemap", "radar"] else "closest",
        hoverlabel=dict(
            bgcolor="rgba(10, 10, 10, 0.95)",
            font_size=13,
            font_family="Inter, sans-serif",
            bordercolor="rgba(16, 185, 129, 0.3)",
            font_color="#f3f4f6"
        ),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            showline=True,
            linecolor="rgba(255, 255, 255, 0.1)",
            tickangle=-45,
            tickfont=dict(color="#9ca3af"),
            title_font=dict(color="#d1d5db", size=13),
            automargin=True,
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(255, 255, 255, 0.05)",
            zeroline=False,
            showline=False,
            tickformat=tick_format,
            tickfont=dict(color="#9ca3af"),
            title_font=dict(color="#d1d5db", size=13),
            automargin=True,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#d1d5db"),
        ),
        transition_duration=500,
    )

    if chart_type == "bar":
        fig.update_traces(marker_line_width=0, marker_line_color="rgba(0,0,0,0)", opacity=0.9)
        fig.update_traces(hovertemplate=f"<b>%{{x}}</b><br>Value: %{{y:{hover_format}}}<extra></extra>")
    elif chart_type == "line":
        fig.update_traces(
            mode="lines+markers",
            line_shape="spline",
            marker=dict(size=6, line=dict(width=1, color="white")),
        )
        fig.update_traces(hovertemplate=f"<b>%{{x}}</b><br>Value: %{{y:{hover_format}}}<extra></extra>")
    elif chart_type in ["pie", "donut"]:
        is_donut = chart_type == "donut"
        fig.update_traces(
            textposition="inside",
            textinfo="percent+label",
            insidetextorientation="radial",
            marker=dict(line=dict(color="#000000", width=2)),
            pull=[0.05 if i == 0 else 0 for i in range(10)],
            hole=0.6 if is_donut else 0.4
        )
        fig.update_layout(margin=dict(l=20, r=20, t=60, b=20))
    elif chart_type in ["histogram", "area"]:
        fig.update_traces(hovertemplate="<b>%{x}</b><br>Value: %{y}<extra></extra>")
    elif chart_type == "radar":
        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, showline=False, gridcolor="rgba(16, 185, 129, 0.2)"),
                angularaxis=dict(gridcolor="rgba(16, 185, 129, 0.2)", linecolor="rgba(16, 185, 129, 0.2)")
            )
        )

    return fig
