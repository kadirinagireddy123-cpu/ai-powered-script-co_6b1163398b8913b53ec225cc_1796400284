"""Shared dark-theme glassmorphism CSS and UI helpers."""

import streamlit as st

SEVERITY_COLORS = {
    "low": {"bg": "rgba(16, 185, 129, 0.16)", "border": "#10B981", "text": "#34D399", "label": "Low"},
    "medium": {"bg": "rgba(245, 158, 11, 0.16)", "border": "#F59E0B", "text": "#FBBF24", "label": "Medium"},
    "high": {"bg": "rgba(239, 68, 68, 0.16)", "border": "#EF4444", "text": "#F87171", "label": "High"},
}


def inject_global_css() -> None:
    """Inject custom dark-theme glassmorphism styles and hide default Streamlit chrome."""
    st.markdown(
        """
        <style>
        /* Hide default Streamlit header, toolbar, and footer */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header[data-testid="stHeader"] {
            background: transparent;
            height: 0rem;
        }
        [data-testid="stToolbar"] {visibility: hidden;}

        /* Page container */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1240px;
        }

        /* Sidebar styling */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0D1326 0%, #090E1C 100%);
            border-right: 1px solid rgba(99, 102, 241, 0.2);
        }

        /* Glassmorphism cards */
        .glass-card {
            background: rgba(19, 27, 51, 0.65);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(99, 102, 241, 0.25);
            border-radius: 16px;
            padding: 20px 22px;
            margin-bottom: 16px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.32);
        }

        .stat-card {
            background: linear-gradient(145deg, rgba(24, 34, 66, 0.78), rgba(15, 22, 43, 0.85));
            border: 1px solid rgba(99, 102, 241, 0.3);
            border-radius: 16px;
            padding: 20px 22px;
            text-align: left;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.3);
        }
        .stat-label {
            font-size: 13px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 6px;
        }
        .stat-value {
            font-size: 32px;
            font-weight: 800;
            color: #F8FAFC;
            line-height: 1.1;
        }
        .stat-sub {
            font-size: 12px;
            color: #818CF8;
            margin-top: 6px;
        }

        /* Step strip */
        .step-card {
            background: rgba(19, 27, 51, 0.55);
            border: 1px solid rgba(34, 211, 238, 0.22);
            border-radius: 14px;
            padding: 18px;
            height: 100%;
        }
        .step-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 28px;
            height: 28px;
            border-radius: 8px;
            background: rgba(99, 102, 241, 0.25);
            border: 1px solid #6366F1;
            color: #C7D2FE;
            font-weight: 700;
            font-size: 13px;
            margin-bottom: 10px;
        }
        .step-title {
            font-size: 15px;
            font-weight: 700;
            color: #F1F5F9;
            margin-bottom: 6px;
        }
        .step-desc {
            font-size: 13px;
            color: #94A3B8;
            line-height: 1.5;
        }

        /* Badges & Chips */
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 8px;
            margin-bottom: 12px;
        }
        .type-tag {
            display: inline-block;
            padding: 4px 11px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            background: rgba(99, 102, 241, 0.22);
            border: 1px solid rgba(129, 140, 248, 0.5);
            color: #C7D2FE;
        }
        .severity-badge {
            display: inline-block;
            padding: 4px 11px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .scene-chip {
            display: inline-block;
            padding: 4px 10px;
            margin: 3px 6px 3px 0;
            border-radius: 8px;
            font-size: 12px;
            font-weight: 600;
            background: rgba(34, 211, 238, 0.12);
            border: 1px solid rgba(34, 211, 238, 0.35);
            color: #67E8F9;
        }
        .fix-box {
            margin-top: 12px;
            padding: 12px 14px;
            border-radius: 10px;
            background: rgba(16, 185, 129, 0.08);
            border-left: 3px solid #10B981;
            font-size: 14px;
            color: #E2E8F0;
        }
        .confidence-track {
            width: 100%;
            height: 8px;
            background: rgba(148, 163, 184, 0.2);
            border-radius: 999px;
            overflow: hidden;
            margin-top: 6px;
        }
        .confidence-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #6366F1, #22D3EE);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
