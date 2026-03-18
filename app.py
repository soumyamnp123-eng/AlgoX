"""
Conversational BI Dashboard - Main Application.

AI-powered dashboard that converts natural language queries
into interactive multi-chart dashboards.
"""

import os
import platform
import sys
from datetime import datetime

# Monkeypatch the broken WMI subsystem call that hangs Python on Windows
platform.system = lambda: "Windows"
platform.release = lambda: "10"
platform.version = lambda: "10.0.19041"

import pandas as pd
import streamlit as st

import config
from modules import chart_engine
from modules import data_engine
from modules import fallback_engine
from modules import insight_engine
from modules import llm_engine
from modules import pdf_engine
from modules import query_validator
from utils import helpers


st.set_page_config(
    page_title="AlgoX Data Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css():
    """Load and inject custom CSS from the assets folder."""
    css_path = os.path.join(config.BASE_DIR, "assets", "style.css")
    try:
        with open(css_path, "r", encoding="utf-8") as css_file:
            css = css_file.read()
            st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning("Custom CSS file not found. Using default Streamlit theme.")


inject_custom_css()


@st.cache_data(show_spinner=False)
def get_base_data(uploaded_file=None) -> pd.DataFrame:
    """Load the base dataset or an uploaded custom dataset."""
    if uploaded_file is not None:
        try:
            return data_engine.prepare_dataframe(data_engine.read_csv_source(uploaded_file))
        except Exception as exc:
            st.sidebar.error(f"Error reading uploaded file: {str(exc)}")

    try:
        return data_engine.load_data(config.DATA_PATH)
    except FileNotFoundError:
        st.error(f"Fallback dataset not found at: {config.DATA_PATH}. Please upload a CSV.")
        return pd.DataFrame()


def get_data_schema(df: pd.DataFrame) -> dict:
    """Extract schema from dataframe for the LLM."""
    if df.empty:
        return {}

    schema = {}
    for col in df.columns:
        dtype = str(df[col].dtype)
        unique_vals = df[col].dropna().unique()

        col_type = "string/categorical"
        if "int" in dtype or "float" in dtype:
            col_type = "numeric"
        elif "datetime" in dtype:
            col_type = "datetime"

        sample = [helpers.convert_to_serializable(item) for item in list(unique_vals[:5])]

        schema[col] = {
            "type": col_type,
            "sample_values": sample,
        }

    return schema


def init_llm():
    """Initialize the LLM engine."""
    provider = config.LLM_PROVIDER or "groq"
    if provider == "nvidia":
        api_key = config.NVIDIA_API_KEY or os.getenv("NVIDIA_API_KEY", "")
        model_name = config.NVIDIA_MODEL_NAME or os.getenv("NVIDIA_MODEL_NAME", "")
        base_url = config.NVIDIA_API_BASE_URL or os.getenv("NVIDIA_API_BASE_URL", "")
    else:
        api_key = config.GROQ_API_KEY or os.getenv("GROQ_API_KEY", "")
        model_name = config.GROQ_MODEL_NAME or os.getenv("GROQ_MODEL_NAME", "")
        base_url = None

    if not api_key:
        st.warning(f"{provider.title()} API key not found. Please set the matching key in your .env file.")
        return False

    try:
        llm_engine.initialize_llm(
            api_key=api_key,
            provider=provider,
            model_name=model_name,
            base_url=base_url,
        )
        return True
    except Exception as exc:
        st.error(f"Failed to initialize {provider.title()} LLM: {str(exc)}")
        return False


def _render_filter_chips(chart_intent: dict):
    """Render active filter conditions as inline tags above the chart."""
    filters = chart_intent.get("filters", [])
    if not filters:
        return

    chips_html = ""
    op_labels = {"==": "=", "!=": "!=", ">": ">", "<": "<", ">=": ">=", "<=": "<=", "in": "in"}
    for filter_obj in filters:
        col = filter_obj.get("column", "")
        op = op_labels.get(filter_obj.get("operator", ""), filter_obj.get("operator", ""))
        val = filter_obj.get("value", "")
        chips_html += (
            '<span style="display:inline-block;background:rgba(88,101,242,0.2);'
            "border:1px solid rgba(88,101,242,0.5);border-radius:20px;padding:2px 10px;"
            'font-size:0.75rem;color:#a5b4fc;margin:2px 4px 6px 0;">'
            f"{col} {op} {val}</span>"
        )

    st.markdown(f"<div>{chips_html}</div>", unsafe_allow_html=True)


def render_dashboard_panel(chart_intent: dict, base_df: pd.DataFrame, panel_idx: int):
    """Render a single chart panel with title and chart."""
    try:
        processed_df = data_engine.process_query(base_df.copy(), chart_intent)
        if processed_df.empty:
            st.warning(f"No data matched the filters for: **{chart_intent.get('title', 'Chart')}**")
            return

        chart_type = chart_intent.get("chart_type", "bar")
        
        # Universal safeguard: prevent browser freeze from massive unaggregated raw point rendering
        is_aggregated = bool(chart_intent.get("group_by")) or chart_intent.get("metrics")
        if not is_aggregated and not chart_intent.get("limit"):
            chart_intent["limit"] = 300
            
        fig = chart_engine.render_chart(chart_type=chart_type, df=processed_df, params=chart_intent)
        
        # Ensure a static, stable key that does not change unecessarily to prevent rerender loops
        stable_key_hash = hash(f"{chart_type}_{chart_intent.get('x_axis')}_{chart_intent.get('y_axis')}_{panel_idx}")
        
        st.plotly_chart(
            fig,
            use_container_width=True,
            key=f"chart_{panel_idx}_{stable_key_hash}",
            config={
                "displayModeBar": True,
                "displaylogo": False,
                "toImageButtonOptions": {"format": "png", "filename": f"chart_{panel_idx}"},
            },
        )
    except ValueError as exc:
        err_msg = str(exc)
        if "not found in the dataset" in err_msg:
            bad_col = err_msg.split("'")[1] if "'" in err_msg else ""
            available = list(base_df.columns)
            close = [col for col in available if bad_col.lower()[:4] in col.lower()] if bad_col else []
            suggestion = f" Did you mean: `{'`, `'.join(close[:3])}`?" if close else ""
            st.error(f"Warning: {err_msg}{suggestion}")
        else:
            st.error(f"Warning: {err_msg}")
    except Exception as exc:
        st.error(f"Rendering error: {str(exc)}")


def _init_session_state():
    """Initialize session state keys used throughout the app."""
    defaults = {
        "query": "",
        "query_input": "",
        "dashboard_panels": [],
        "follow_ups": [],
        "query_history": [],
        "last_query": None,
        "ai_insight": None,
        "active_dataset": "default",
        "pinned_charts": [],
        "live_figures": [],
        "run_requested": False,
        "chat_history": [],
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def main():
    """Main application entry point."""
    header_path = r"C:\Users\Soumya\.gemini\antigravity\brain\19c59ad1-98ff-4f5a-bfe2-5578d160a945\algox_dashboard_hero_small_1773788925891.png"
    if os.path.exists(header_path):
        st.image(header_path, use_container_width=True)

    st.title("AlgoX Dashboard")
    st.markdown("Ask questions in natural language to generate instant data insights.")
    st.divider()

    llm_ready = init_llm()
    _init_session_state()

    def set_query(query_text, auto_run=False):
        sanitized = query_validator.sanitize_query(query_text)
        st.session_state.query = sanitized
        st.session_state.query_input = sanitized
        if auto_run:
            st.session_state.run_requested = True
            st.session_state.nav_radio = "Dashboard 📊"

    def handle_analyze():
        st.session_state.run_requested = True
        st.session_state.nav_radio = "Dashboard 📊"

    def clear_query():
        st.session_state.query = ""
        st.session_state.query_input = ""
        st.session_state.dashboard_panels = []
        st.session_state.follow_ups = []
        st.session_state.last_query = None
        st.session_state.ai_insight = None
        st.session_state.run_requested = False
        st.session_state.nav_radio = "Dashboard 📊"

    with st.sidebar:
        icon_path = os.path.join(config.BASE_DIR, "assets", "sidebar_icon.png")
        if os.path.exists(icon_path):
            c1, c2, c3 = st.columns([1, 2, 1])
            with c2:
                st.image(icon_path, use_container_width=True)
                
        st.divider()
        nav_selection = st.radio("Navigation", ["Dashboard 📊", "Deep Analytics Showcase 🌌", "Chat 💬", "Help ❓"], key="nav_radio")
        st.divider()
                
        st.header("📂 Data Source")
        uploaded_file = st.file_uploader("Upload your own dataset (CSV)", type=["csv"])
        base_df = get_base_data(uploaded_file)
        schema = get_data_schema(base_df)

        if base_df.empty:
            st.stop()

        if uploaded_file:
            current_dataset = uploaded_file.name
            st.success(f"Loaded: {uploaded_file.name} ({len(base_df):,} rows)")
        else:
            current_dataset = "default"
            st.caption(f"Using default dataset ({len(base_df):,} rows)")

        if current_dataset != st.session_state.active_dataset:
            st.session_state.active_dataset = current_dataset
            st.session_state.query = ""
            st.session_state.query_input = ""
            st.session_state.dashboard_panels = []
            st.session_state.follow_ups = []
            st.session_state.last_query = None
            st.session_state.ai_insight = None
            st.session_state.query_history = []
            st.session_state.pinned_charts = []
            st.session_state.run_requested = False

        st.divider()
        st.header("🎛️ Query")

        st.text_input(
            "Ask a business question",
            placeholder="e.g., Show me total claims by policy type",
            key="query_input",
        )
        st.session_state.query = st.session_state.query_input

        use_memory = st.toggle(
            "🧠 Conversational Memory",
            value=True,
            help="Pass your previous chart context for follow-up refinements.",
        )

        col_a, col_b = st.columns(2)
        with col_a:
            st.button("▶ Analyze", type="primary", use_container_width=True, on_click=handle_analyze)
        with col_b:
            if st.button("🗑 Clear", use_container_width=True, on_click=clear_query):
                st.rerun()

        st.divider()
        with st.expander("🎛️ What-If Scenarios"):
            st.markdown("Simulate changes to your data for forecasting.")
            numeric_cols = base_df.select_dtypes(include=["number"]).columns.tolist()
            sim_cols = [
                col
                for col in numeric_cols
                if "id" not in col.lower() and "year" not in col.lower() and "zip" not in col.lower()
            ]
            sim_adjustments = {}
            if sim_cols:
                for col in sim_cols[:2]:
                    sim_adjustments[col] = st.slider(
                        f"Adjust {col.replace('_', ' ').title()}",
                        min_value=-50,
                        max_value=50,
                        value=0,
                        step=5,
                        format="%d%%",
                    )
            else:
                st.caption("No valid numeric columns found for simulation.")

        if any(val != 0 for val in sim_adjustments.values()):
            base_df = base_df.copy()
            for col, pct in sim_adjustments.items():
                if pct != 0:
                    base_df[col] = base_df[col] * (1.0 + (pct / 100.0))

        st.divider()
        pinned_count = len(st.session_state.pinned_charts)
        if pinned_count > 0:
            st.caption(f"📌 {pinned_count} chart{'s' if pinned_count > 1 else ''} pinned to dashboard")

        st.divider()
        st.subheader("💡 Example Queries")
        
        # Dynamically generate robust example queries based on the exact dataset structure
        num_cols = base_df.select_dtypes(include=["number"]).columns.tolist()
        cat_cols = base_df.select_dtypes(exclude=["number", "datetime"]).columns.tolist()
        
        # Heuristics to isolate dates, metrics, and categories
        date_cols = [c for c in base_df.columns if pd.api.types.is_datetime64_any_dtype(base_df[c]) or any(k in c.lower() for k in ["date", "time", "year", "month", "timestamp"])]
        
        # Filter out IDs from metrics and categories for human-readable questions
        clean_num = [c for c in num_cols if "id" not in c.lower() and c not in date_cols]
        clean_cat = [c for c in cat_cols if "id" not in c.lower() and c not in date_cols and base_df[c].nunique() < 100] # Memory safe cardinality check
        
        # Fallbacks if filtering was too aggressive
        if not clean_num and num_cols: clean_num = num_cols
        if not clean_cat and cat_cols: clean_cat = cat_cols
        
        examples = []
        if clean_num and clean_cat:
            n1 = clean_num[0].replace('_', ' ').title()
            c1 = clean_cat[0].replace('_', ' ').title()
            
            examples.append(f"Show total {n1} by {c1}")
            examples.append(f"What are the top 5 {c1} by {n1}?")
            
            if len(clean_num) > 1:
                n2 = clean_num[1].replace('_', ' ').title()
                examples.append(f"Is there a relationship between {n1} and {n2}?")
                
            if len(clean_cat) > 1:
                c2 = clean_cat[1].replace('_', ' ').title()
                examples.append(f"Compare {n1} across different {c2}")
                
            examples.append(f"What is the distribution of {n1}?")
        elif clean_num:
            n1 = clean_num[0].replace('_', ' ').title()
            examples.append(f"What is the distribution of {n1}?")
            examples.append(f"What is the average {n1}?")
            if len(clean_num) > 1:
                n2 = clean_num[1].replace('_', ' ').title()
                examples.append(f"Compare {n1} vs {n2}")
        elif clean_cat:
            c1 = clean_cat[0].replace('_', ' ').title()
            examples.append(f"Count records by {c1}")
            
        # Ensure we only show exactly 5 well-formed unique examples
        examples = list(dict.fromkeys(examples))[:5]
        if not examples:
            examples = ["Show me a general data overview"]
        for example in examples:
            st.button(example, on_click=set_query, args=(example, True), use_container_width=True)

        st.divider()
        with st.expander("🕒 Query History"):
            if not st.session_state.query_history:
                st.caption("No queries yet.")
            else:
                for past_query in reversed(st.session_state.query_history[-10:]):
                    st.button(
                        past_query,
                        on_click=set_query,
                        args=(past_query, True),
                        use_container_width=True,
                        key=f"hist_{past_query[:30]}",
                    )

        st.divider()
        st.caption("powered by Llama 3 on Groq")

    if nav_selection == "Dashboard 📊":
        display_df = base_df
        
        # --- TOP KPI BANNER ---
        with st.container(border=True):
            st.subheader("📊 Dashboard Overview")
            
            numeric_cols = display_df.select_dtypes(include=["number"]).columns.tolist()
            categorical_cols = display_df.select_dtypes(exclude=["number"]).columns.tolist()
            
            kpi_row1 = st.columns(4)
            with kpi_row1[0]:
                st.metric("Total Records", f"{len(display_df):,}")
            with kpi_row1[1]:
                if "claim_amount" in numeric_cols:
                    st.metric("Total Claim Amount", f"${display_df['claim_amount'].sum():,.0f}")
                elif numeric_cols:
                    st.metric(f"Total {numeric_cols[0].replace('_', ' ').title()}", f"{display_df[numeric_cols[0]].sum():,.0f}")
                else:
                    st.metric("Columns", f"{len(display_df.columns)}")
            with kpi_row1[2]:
                if "claim_amount" in numeric_cols:
                    st.metric("Avg Claim Size", f"${display_df['claim_amount'].mean():,.0f}")
                elif len(numeric_cols) > 1:
                    st.metric(f"Avg {numeric_cols[1].replace('_', ' ').title()}", f"{display_df[numeric_cols[1]].mean():,.0f}")
                else:
                    st.metric("Data Points", f"{display_df.size:,}")
            with kpi_row1[3]:
                if categorical_cols:
                    primary_cat = categorical_cols[0]
                    if primary_cat.lower() == "id" and len(categorical_cols) > 1:
                        primary_cat = categorical_cols[1]
                    st.metric(
                        f"Unique {primary_cat.replace('_', ' ').title()}",
                        f"{display_df[primary_cat].nunique():,}",
                    )
                else:
                    st.metric("Shape", f"{display_df.shape[0]}x{display_df.shape[1]}")

            st.markdown("<br>", unsafe_allow_html=True)
            kpi_row2 = st.columns(4)
            with kpi_row2[0]:
                total_missing = display_df.isna().sum().sum()
                st.metric("Missing Values", f"{total_missing:,}")
            with kpi_row2[1]:
                st.metric("Numeric Features", f"{len(numeric_cols)}")
            with kpi_row2[2]:
                st.metric("Categorical Features", f"{len(categorical_cols)}")
            with kpi_row2[3]:
                mem_mb = display_df.memory_usage(deep=True).sum() / (1024 * 1024)
                st.metric("Memory Usage", f"{mem_mb:.1f} MB")

        st.markdown("<br>", unsafe_allow_html=True)

        # --- EXECUTIVE ANALYSIS ---
        viz_col, analysis_col = st.columns([2, 1])

        with viz_col:
            with st.container(border=True):
                # We attempt to find a good categorical and numerical column for a pie chart
                cat_cols = display_df.select_dtypes(exclude=["number"]).columns.tolist()
                num_cols = display_df.select_dtypes(include=["number"]).columns.tolist()
                
                if cat_cols and num_cols:
                    primary_cat = cat_cols[0]
                    # avoid id columns for categories if possible
                    if "id" in primary_cat.lower() and len(cat_cols) > 1:
                        primary_cat = cat_cols[1]
                        
                    primary_num = num_cols[0]
                    # prefer amount or revenue if available
                    for col in num_cols:
                        if any(k in col.lower() for k in ["amount", "revenue", "cost", "total"]):
                            primary_num = col
                            break
                            
                    pie_intent = {
                        "title": f"{primary_num.replace('_', ' ').title()} by {primary_cat.replace('_', ' ').title()}",
                        "chart_type": "pie",
                        "x_axis": primary_cat,
                        "y_axis": primary_num,
                        "group_by": primary_cat,
                        "metrics": [{"column": primary_num, "aggregation": "sum"}]
                    }
                    
                    try:
                        # Group Data for Pie Chart
                        pie_data = display_df.groupby(primary_cat, as_index=False)[primary_num].sum()
                        pie_fig = chart_engine.render_chart("pie", pie_data, pie_intent)
                        st.plotly_chart(pie_fig, use_container_width=True, key="exec_pie_chart")
                    except Exception as e:
                        st.warning(f"Could not generate overview chart: {e}")
                else:
                    st.info("Dataset requires at least one categorical and one numerical column for the overview chart.")

        with analysis_col:
            # Add the generated hero image
            img_path = os.path.join(config.BASE_DIR, "assets", "hero_bg.png")
            if os.path.exists(img_path):
                st.image(img_path, use_container_width=True, caption="AlgoX Deep Data Intelligence")
            
            # Generate or show static summary
            with st.container(border=True):
                st.markdown("### Contextual Overview")
                st.markdown(
                    "This section provides an at-a-glance summary of the most significant categorical "
                    "distribution in your dataset. The breakdown allows you to immediately identify "
                    "key drivers and majority metrics."
                )
                if cat_cols and num_cols:
                     st.markdown(
                         f"**Key Finding**: The chart to the left visualizes the total "
                         f"**{primary_num.replace('_', ' ')}** distributed across different "
                         f"**{primary_cat.replace('_', ' ')}** segments. "
                         "Use the AI query tool in the sidebar to drill down further into these "
                         "specific segments for root cause analysis or trend forecasting."
                     )

        st.divider()

        trigger_query = st.session_state.run_requested
        if trigger_query:
            st.session_state.run_requested = False

        if trigger_query:
            sanitized_query = query_validator.sanitize_query(st.session_state.query)
            st.session_state.query = sanitized_query

            if not sanitized_query:
                st.warning("Please enter a business question before analyzing.")
            elif not query_validator.validate_query(sanitized_query):
                st.warning("Please enter a more specific business question.")
            elif not llm_ready:
                st.warning("LLM is not ready. Please check your configured API provider and key.")
            else:
                with st.spinner(f"🔍 Analyzing: *{sanitized_query}*..."):
                    try:
                        previous_query = None
                        previous_charts = None
                        if use_memory and st.session_state.last_query and st.session_state.dashboard_panels:
                            previous_query = st.session_state.last_query
                            previous_charts = st.session_state.dashboard_panels

                        numeric_columns = base_df.select_dtypes(include=["number"]).columns.tolist()
                        categorical_columns = base_df.select_dtypes(exclude=["number"]).columns.tolist()
                        enriched_schema = {
                            "__column_hints__": {
                                "NUMERIC_COLUMNS_ONLY_USE_THESE_AS_METRICS": numeric_columns,
                                "CATEGORICAL_COLUMNS_USE_THESE_FOR_GROUP_BY": categorical_columns,
                                "ALL_EXACT_COLUMN_NAMES": list(base_df.columns),
                            },
                            **schema,
                        }

                        result = llm_engine.generate_multi_chart_instructions(
                            query=sanitized_query,
                            schema=enriched_schema,
                            previous_query=previous_query,
                            previous_charts=previous_charts,
                        )
                        validated_result = query_validator.validate_multi_chart_result(result, enriched_schema)

                        active_result = None
                        info_message = None
                        warning_message = None

                        if result.get("error") or not validated_result.get("charts"):
                            fallback_result = fallback_engine.build_fallback_result(
                                query=sanitized_query,
                                schema=enriched_schema,
                            )
                            fallback_validated = query_validator.validate_multi_chart_result(
                                fallback_result, enriched_schema
                            )

                            if fallback_validated.get("charts"):
                                active_result = fallback_validated
                                info_message = (
                                    "Used a schema-aware fallback because the AI response did not match this dataset."
                                )
                            elif fallback_result.get("error"):
                                warning_message = f"Warning: {fallback_result['error']}"
                            elif result.get("error"):
                                warning_message = f"Warning: {result['error']}"
                            else:
                                detail = " ".join(validated_result.get("errors", []))
                                if detail:
                                    warning_message = f"Warning: {detail}"
                                else:
                                    warning_message = (
                                        "The AI could not generate a valid chart for this query. Try rephrasing."
                                    )
                        else:
                            active_result = validated_result
                            if validated_result.get("errors"):
                                info_message = (
                                    "Skipped invalid AI-generated chart instructions that did not match the dataset schema."
                                )

                        if warning_message:
                            st.warning(warning_message)
                        elif active_result:
                            if info_message:
                                st.info(info_message)

                            st.session_state.dashboard_panels = active_result["charts"]
                            st.session_state.follow_ups = active_result.get("follow_up_suggestions", [])
                            st.session_state.last_query = sanitized_query

                            if sanitized_query not in st.session_state.query_history:
                                st.session_state.query_history.append(sanitized_query)

                            try:
                                first_processed = data_engine.process_query(
                                    base_df.copy(), active_result["charts"][0]
                                )
                                summary = insight_engine.generate_summary_insights(first_processed)
                                st.session_state.ai_insight = llm_engine.generate_insights(
                                    summary, active_result["charts"][0]
                                )
                            except Exception:
                                st.session_state.ai_insight = None
                    except Exception as exc:
                        fallback_result = fallback_engine.build_fallback_result(
                            query=sanitized_query,
                            schema=enriched_schema,
                        )
                        fallback_validated = query_validator.validate_multi_chart_result(
                            fallback_result, enriched_schema
                        )

                        if fallback_validated.get("charts"):
                            st.info(
                                "Used a schema-aware fallback because AI query processing failed."
                            )
                            st.session_state.dashboard_panels = fallback_validated["charts"]
                            st.session_state.follow_ups = fallback_validated.get("follow_up_suggestions", [])
                            st.session_state.last_query = sanitized_query

                            if sanitized_query not in st.session_state.query_history:
                                st.session_state.query_history.append(sanitized_query)

                            try:
                                first_processed = data_engine.process_query(
                                    base_df.copy(), fallback_validated["charts"][0]
                                )
                                summary = insight_engine.generate_summary_insights(first_processed)
                                st.session_state.ai_insight = llm_engine.generate_insights(
                                    summary, fallback_validated["charts"][0]
                                )
                            except Exception:
                                st.session_state.ai_insight = None
                        else:
                            st.error(f"Warning: Error processing query: {str(exc)}")

        if st.session_state.dashboard_panels:
            if st.session_state.ai_insight:
                st.info(f"💡 **AI Insight:** {st.session_state.ai_insight}")

            panels = st.session_state.dashboard_panels
            num_charts = len(panels)
            
            # Use responsive 4 columns for dynamic charts
            col1, col2, col3, col4 = st.columns(4)
            cols = [col1, col2, col3, col4]

            for index in range(num_charts):
                with cols[index % 4]:
                    with st.container(border=True):
                        title_left = panels[index].get("title", "Chart")
                        st.markdown(f"#### {title_left}")
                        
                        pin_key_left = f"pin_{index}_{title_left[:20]}"
                        already_pinned_left = any(
                            item["title"] == title_left for item in st.session_state.pinned_charts
                        )
                        if already_pinned_left:
                            if st.button("📌 Unpin", key=pin_key_left, use_container_width=True, help="Click to unpin"):
                                st.session_state.pinned_charts = [
                                    item
                                    for item in st.session_state.pinned_charts
                                    if item["title"] != title_left
                                ]
                                st.rerun()
                        else:
                            if st.button("📌 Pin", key=pin_key_left, use_container_width=True, help="Pin to dashboard"):
                                st.session_state.pinned_charts.append(
                                    {"title": title_left, "intent": panels[index], "query": st.session_state.last_query}
                                )
                                st.rerun()
                        _render_filter_chips(panels[index])
                        render_dashboard_panel(panels[index], base_df, index)


            with st.expander("🔍 View AI-Generated Instructions (JSON)"):
                st.json({"charts": panels})

            if st.session_state.follow_ups:
                st.divider()
                st.markdown("**💬 You might also ask:**")
                # Add to a new column layout to maintain size bounds
                fcol1, fcol2, fcol3 = st.columns(3)
                fcols = [fcol1, fcol2, fcol3]
                
                for idx, suggestion in enumerate(st.session_state.follow_ups[:3]):
                    with fcols[idx % 3]:
                        st.button(
                            suggestion,
                            on_click=set_query,
                            args=(suggestion, True),
                            use_container_width=True,
                            key=f"followup_{idx}",
                        )

            st.divider()

            col_title, col_export = st.columns([3, 1])
            with col_title:
                st.subheader("📋 Dataset Preview")
            with col_export:
                csv_data = base_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download CSV",
                    data=csv_data,
                    file_name="dashboard_data.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            st.dataframe(base_df.head(100), use_container_width=True, hide_index=True)
        else:
            st.markdown(
                """
                <div style="text-align:center; padding: 4rem 2rem; opacity: 0.5;">
                    <h2>📊 Your Dashboard Appears Here</h2>
                    <p>Type a business question in the sidebar and hit <strong>Analyze</strong> to generate your charts.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if st.session_state.pinned_charts:
            st.divider()
            pin_header_col, export_pdf_col, pin_clear_col = st.columns([3, 1, 1])
            with pin_header_col:
                st.subheader("📌 Pinned Dashboard")
            with pin_clear_col:
                if st.button("🗑 Clear Pins", use_container_width=True):
                    st.session_state.pinned_charts = []
                    st.rerun()
            with export_pdf_col:
                if st.button("📄 Export PDF", use_container_width=True, type="primary"):
                    with st.spinner("Generating PDF Report..."):
                        try:
                            export_figs = []
                            for pin in st.session_state.pinned_charts:
                                processed = data_engine.process_query(base_df.copy(), pin["intent"])
                                chart_type = pin["intent"].get("chart_type", "bar")
                                export_figs.append(chart_engine.render_chart(chart_type, processed, pin["intent"]))

                            pdf_bytes = pdf_engine.generate_pdf_report(
                                query_history=st.session_state.query_history,
                                pinned_charts=st.session_state.pinned_charts,
                                figures=export_figs,
                                ai_insight=st.session_state.ai_insight,
                                dataset_name=st.session_state.active_dataset,
                                df_shape=base_df.shape,
                            )
                            st.download_button(
                                label="⬇️ Download PDF Now",
                                data=pdf_bytes,
                                file_name=f"dashboard_report_{datetime.now().strftime('%Y%m%d')}.pdf",
                                mime="application/pdf",
                                use_container_width=True,
                                type="primary",
                            )
                        except Exception as exc:
                            st.error(f"Error generating PDF: {str(exc)}")

            pinned = st.session_state.pinned_charts
            
            pcol1, pcol2, pcol3, pcol4 = st.columns(4)
            pcols = [pcol1, pcol2, pcol3, pcol4]
            
            for row_start in range(len(pinned)):
                with pcols[row_start % 4]:
                    pin = pinned[row_start]
                    with st.container(border=True):
                        st.caption(f"🔍 *{pin['query']}*")
                        st.markdown(f"**{pin['title']}**")
                        # pass integer index instead of string
                        render_dashboard_panel(pin["intent"], base_df, row_start)

    elif nav_selection == "Deep Analytics Showcase 🌌":
        st.header("Deep Analytics Showcase 🌌")
        st.markdown("Visualizing exactly 14 distinct chart profiles dynamically generated from your data environment.")
        
        img_path1 = r"C:\Users\Soumya\.gemini\antigravity\brain\19c59ad1-98ff-4f5a-bfe2-5578d160a945\algox_showcase_bg1_1773787300827.png"
        img_path2 = r"C:\Users\Soumya\.gemini\antigravity\brain\19c59ad1-98ff-4f5a-bfe2-5578d160a945\algox_showcase_bg2_1773787318642.png"

        if os.path.exists(img_path1):
            st.image(img_path1, use_container_width=True)
            
        if base_df.empty:
            st.warning("Please upload a dataset to view dynamic charts.")
        else:
            num_cols = base_df.select_dtypes(include=["number"]).columns.tolist()
            cat_cols = base_df.select_dtypes(exclude=["number"]).columns.tolist()
            
            if not num_cols:
                st.warning("Need numeric columns to display charts.")
            else:
                n1 = num_cols[0]
                n2 = num_cols[1] if len(num_cols) > 1 else n1
                n3 = num_cols[2] if len(num_cols) > 2 else n1
                c1 = cat_cols[0] if cat_cols else n1
                c2 = cat_cols[1] if len(cat_cols) > 1 else c1
                
                chart_types = [
                    ("bar", "Bar Chart", c1, n1, None),
                    ("radar", "Radar Chart", c1, n1, None),
                    ("dot", "Dot Plot", c1, n1, None),
                    ("line", "Line Chart", c1, n1, None),
                    ("area", "Area Chart", c1, n1, None),
                    ("step", "Step Line", c1, n1, None),
                    ("sparkline", "Sparkline", c1, n1, None),
                    ("histogram", "Histogram", n1, None, None),
                    ("box", "Box Plot", c1, n1, None),
                    ("scatter", "Scatter Plot", n1, n2, None),
                    ("bubble", "Bubble Chart", n1, n2, n3),
                    ("violin", "Violin Plot", c1, n1, None),
                    ("pie", "Donut Chart", c1, n1, None),
                    ("treemap", "Treemap", c1, n1, None), # Needs path but we'll adapt
                ]
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                scol1, scol2 = st.columns(2)
                scols = [scol1, scol2]
                
                for idx, (ctype, ctitle, cx, cy, csize) in enumerate(chart_types):
                    with scols[idx % 2]:
                        with st.container(border=True):
                            # Determine which charts should aggregate vs show raw data
                            is_aggregated = ctype in ("bar", "radar", "line", "area", "step", "sparkline", "pie", "treemap")
                            
                            intent = {
                                "title": f"[{idx+1}/14] {ctitle}",
                                "chart_type": ctype,
                                "x_axis": cx,
                                "y_axis": cy,
                                "metrics": [{"column": cy, "aggregation": "sum"}] if cy and is_aggregated else None,
                                "group_by": cx if is_aggregated else None,
                                "filters": [],
                                "limit": 300 if not is_aggregated else 100, # Strict limit to prevent browser freezing
                            }
                            # Some specific adjustments
                            if ctype == "bubble" and csize:
                                intent["z_axis"] = csize
                            
                            try:
                                # We try to render directly bypassing data_engine grouping if it causes issues, or just pass to render_dashboard_panel
                                render_dashboard_panel(intent, base_df, 1000 + idx)
                            except Exception as e:
                                st.error(f"Could not render {ctitle}: {e}")
                                
                            if idx == 7 and os.path.exists(img_path2):
                                # Inject second image halfway through
                                st.image(img_path2, use_container_width=True, caption="AlgoX Secure Environment")

    elif nav_selection == "Chat 💬":
        st.header("Conversational BI 💬")
        st.markdown("Ask natural language questions about your data.")
        
        # Display chat history
        for idx, message in enumerate(st.session_state.chat_history):
            if message["role"] != "system":
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
                    if "chart_intent" in message:
                        try:
                            render_dashboard_panel(message["chart_intent"], base_df, 5000 + idx)
                        except Exception as e:
                            st.warning(f"Could not render historic chart: {e}")

        # Chat input handling
        if prompt := st.chat_input("Ask a question about your data..."):
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            if base_df.empty:
                with st.chat_message("assistant"):
                    st.warning("Please upload data first.")
            else:
                with st.chat_message("assistant"):
                    with st.spinner("Analyzing..."):
                        try:
                            numeric_columns = base_df.select_dtypes(include=["number"]).columns.tolist()
                            categorical_columns = base_df.select_dtypes(exclude=["number"]).columns.tolist()
                            enriched_schema = {
                                "__column_hints__": {
                                    "NUMERIC_COLUMNS_ONLY_USE_THESE_AS_METRICS": numeric_columns,
                                    "CATEGORICAL_COLUMNS_USE_THESE_FOR_GROUP_BY": categorical_columns,
                                    "ALL_EXACT_COLUMN_NAMES": list(base_df.columns),
                                }
                            }
                            # Assuming schema is accessible here, if not we'll retrieve it via a dummy dict
                            
                            result = llm_engine.generate_multi_chart_instructions(prompt, enriched_schema)
                            charts = result.get("charts", [])
                            
                            if charts:
                                st.markdown("Here is the requested insight and visualization:")
                                try:
                                    first_processed = data_engine.process_query(base_df.copy(), charts[0])
                                    summary = insight_engine.generate_summary_insights(first_processed)
                                    insight_text = llm_engine.generate_insights(summary, charts[0])
                                    st.info(f"💡 {insight_text}")
                                    
                                    # Persist in chat history
                                    st.session_state.chat_history.append({
                                        "role": "assistant", 
                                        "content": f"💡 {insight_text}", 
                                        "chart_intent": charts[0]
                                    })
                                except Exception:
                                    st.session_state.chat_history.append({
                                        "role": "assistant", 
                                        "content": "Here is the visualization.", 
                                        "chart_intent": charts[0]
                                    })
                                    pass
                                    
                                render_dashboard_panel(charts[0], base_df, 999)
                            else:
                                st.markdown("I couldn't generate a chart for your question, please clarify.")
                                st.session_state.chat_history.append({"role": "assistant", "content": "I couldn't generate a chart for your question, please clarify."})
                        except Exception as e:
                            st.error(f"Failed to process Request: {e}")

    elif nav_selection == "Help ❓":
        st.header("How to use the Dashboard")
        st.markdown(
            """
        1. **Upload Data:** Go to the Data Upload tab from the sidebar menu and upload your dataset.
        2. **Conversational BI:** Go to the Chat tab and ask questions about your data in natural language.
           - Try asking: Show me the total claim amounts by loss cause as a bar chart.
        3. **View Dashboard:** Check the Dashboard tab to view your structural KPI cards and pinned items.
        4. **Showcase:** View the Deep Analytics Showcase for a visual display of all 14 chart styles.
        """
        )

if __name__ == "__main__":
    # If run via `python app.py`, automatically wrap it in Streamlit
    if "streamlit" not in sys.modules and not os.environ.get("STREAMLIT_SERVER_PORT"):
        import streamlit.web.cli as stcli
        # Disable telemetry block to prevent email prompt hang
        os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
        sys.argv = ["streamlit", "run", __file__, "--server.port", "8525"]
        sys.exit(stcli.main())
    else:
        main()
