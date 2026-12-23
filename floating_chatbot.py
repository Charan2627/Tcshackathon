
import hashlib
import json
import re

import pandas as pd
import streamlit as st

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from ai_analysis import get_ai_client, prepare_ai_payload


# =========================================================
# CONFIGURATION
# =========================================================

CHAT_TITLE = "Rating Analysis Assistant"

WELCOME_MESSAGE = (
    "Hello! I can help explain portfolio results, premium "
    "movements, materiality, rating factors, and scenario analysis."
)

SUGGESTED_QUESTIONS = [
    "Summarize the portfolio results.",
    "What are the main reasons for premium movement?",
    "Explain the material policies.",
    "Which segments have the highest premium increases?",
    "Explain the factor attribution results.",
    "What should an actuary review next?",
]


# =========================================================
# CSS AND CHATBOT POSITIONING
# =========================================================

def inject_chatbot_css(chat_open=False):

    # Reserve dashboard space only while the chatbot is open.
    if chat_open:
        dashboard_css = """
        @media (min-width: 900px) {
            .stAppViewContainer .main .block-container,
            .stMainBlockContainer,
            .main .block-container {
                padding-right: 375px !important;
                box-sizing: border-box !important;
            }
        }
        """
    else:
        dashboard_css = ""

    st.markdown(
        f"""
        <style>

        {dashboard_css}

        /* =====================================
           CHATBOT PANEL
        ===================================== */

        .st-key-floating_chat_panel {{
            position: fixed !important;
            top: 105px !important;
            right: 18px !important;
            bottom: 85px !important;

            width: 340px !important;
            max-width: calc(100vw - 36px) !important;

            height: auto !important;
            max-height: calc(100vh - 190px) !important;
            min-height: 250px !important;

            overflow-y: auto !important;
            overflow-x: hidden !important;

            z-index: 99999 !important;

            background: #ffffff !important;
            color: #17365d !important;
            border: 1px solid #cfe0f5 !important;
            border-radius: 16px !important;

            padding: 14px !important;
            box-sizing: border-box !important;

            box-shadow: 0 12px 36px rgba(16,42,86,0.20) !important;
        }}

        /* Compact internal spacing */
        .st-key-floating_chat_panel [data-testid="stVerticalBlock"] {{
            gap: 0.55rem !important;
        }}

        /* Chat heading */
        .chatbot-heading {{
            font-size: 19px;
            color: #102a56;
            font-weight: 750;
            line-height: 1.3;
        }}

        .chatbot-subheading {{
            font-size: 12px;
            color: #888888;
        }}

        /* Chat message area */
        .st-key-floating_chat_messages {{
            max-height: 43vh !important;
            overflow-y: auto !important;
            overflow-x: hidden !important;
            padding-right: 4px !important;
        }}

        .st-key-floating_chat_panel [data-testid="stChatMessage"] {{
            padding: 7px !important;
            margin-bottom: 5px !important;
            border-radius: 9px !important;
        }}

        .st-key-floating_chat_panel [data-testid="stChatMessage"] p {{
            font-size: 14px !important;
            line-height: 1.5 !important;
            overflow-wrap: anywhere !important;
        }}

        /* Privacy notice */
        .chatbot-notice {{
            background: #eef5ff;
            color: #355276;
            border: 1px solid #dbeafe;
            border-radius: 8px;
            padding: 9px;
            font-size: 12px;
            line-height: 1.5;
            margin-bottom: 5px;
        }}

        /* Buttons */
        .st-key-floating_chat_panel button {{
            font-size: 13px !important;
            border-radius: 8px !important;
        }}

        /* Input */
        .st-key-floating_chat_panel textarea {{
            font-size: 13px !important;
        }}

        /* =====================================
           FLOATING TOGGLE BUTTON
        ===================================== */

        .st-key-floating_chat_toggle {{
            position: fixed !important;
            right: 20px !important;
            bottom: 18px !important;
            z-index: 100000 !important;
            width: 60px !important;
        }}

        .st-key-floating_chat_toggle button {{
            width: 58px !important;
            height: 58px !important;
            min-height: 58px !important;
            border-radius: 50% !important;
            border: none !important;

            background: linear-gradient(135deg, #1d4ed8, #2563eb) !important;

            color: white !important;
            font-size: 23px !important;

            box-shadow: 0 5px 18px rgba(0,0,0,0.2) !important;
        }}

        .st-key-floating_chat_toggle button:hover {{
            color: white !important;
            background: linear-gradient(
                135deg,
                #1d4ed8,
                #4338ca
            ) !important;
        }}

        /* =====================================
           TABLET AND MOBILE
        ===================================== */

        @media (max-width: 899px) {{

            .stAppViewContainer .main .block-container,
            .stMainBlockContainer,
            .main .block-container {{
                padding-right: 1rem !important;
            }}

            .st-key-floating_chat_panel {{
                top: 75px !important;
                right: 10px !important;
                bottom: 85px !important;

                width: calc(100vw - 20px) !important;
                max-width: calc(100vw - 20px) !important;

                max-height: calc(100vh - 160px) !important;
            }}

            .st-key-floating_chat_messages {{
                max-height: 38vh !important;
            }}

            .st-key-floating_chat_toggle {{
                right: 15px !important;
                bottom: 15px !important;
            }}
        }}

        </style>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# SESSION STATE
# =========================================================

def initialize_chat_state():

    if "floating_chat_open" not in st.session_state:
        st.session_state.floating_chat_open = False

    if "floating_chat_messages" not in st.session_state:
        st.session_state.floating_chat_messages = [
            {
                "role": "assistant",
                "content": WELCOME_MESSAGE,
            }
        ]

    if "floating_chat_pending_question" not in st.session_state:
        st.session_state.floating_chat_pending_question = None

    if "floating_chat_context_signature" not in st.session_state:
        st.session_state.floating_chat_context_signature = None

    if "floating_chat_context" not in st.session_state:
        st.session_state.floating_chat_context = None


# =========================================================
# INPUT CLEANING
# =========================================================

def sanitize_user_question(question):

    question = str(question).strip()

    # Redact email addresses.
    question = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[REDACTED EMAIL]",
        question,
    )

    # Redact phone-like number sequences.
    question = re.sub(
        r"\b(?:\+?\d[\d\s().-]{7,}\d)\b",
        "[REDACTED NUMBER]",
        question,
    )

    return question


# =========================================================
# DATAFRAME SIGNATURE
# =========================================================

def get_dataframe_signature(df):

    if not isinstance(df, pd.DataFrame):
        return None

    try:
        row_hashes = pd.util.hash_pandas_object(
            df,
            index=True,
        ).values.tobytes()

        columns = "|".join(
            map(str, df.columns)
        ).encode("utf-8")

        return hashlib.sha256(
            columns + row_hashes
        ).hexdigest()

    except Exception:
        return f"{len(df)}_{tuple(df.columns)}"


# =========================================================
# AGGREGATE PORTFOLIO CONTEXT
# =========================================================

def get_aggregate_context(analysis_df):

    if analysis_df is None:
        return None

    if not isinstance(analysis_df, pd.DataFrame):
        return None

    if analysis_df.empty:
        return None

    # Reuse the existing AI analyzer.
    # Only the aggregate payload is passed to the chatbot.
    payload = prepare_ai_payload(
        analysis_df.copy(deep=True)
    )

    return json.dumps(
        payload,
        indent=2,
        default=str,
    )


def prepare_chat_context(analysis_df):

    if analysis_df is None:
        return None

    signature = get_dataframe_signature(
        analysis_df
    )

    if signature is None:
        return None

    if (
        st.session_state.floating_chat_context_signature
        != signature
    ):

        context = get_aggregate_context(
            analysis_df
        )

        st.session_state.floating_chat_context = context

        st.session_state.floating_chat_context_signature = (
            signature
        )

    return st.session_state.floating_chat_context


# =========================================================
# SYSTEM PROMPT
# =========================================================

def build_system_prompt(aggregate_context):

    return f"""
You are an Insurance Rating Analysis Assistant.

Your purpose is to explain the results of an insurance
rating dislocation analysis application.

Use only the aggregate portfolio information provided below.

IMPORTANT RULES:

1. Do not invent policy-level information.
2. Do not claim to know individual customer details.
3. Do not request customer names, policy numbers,
   addresses, phone numbers, or personal information.
4. Explain premium movements using available portfolio
   and segment summaries.
5. Explain rating-factor attribution only when supported
   by the supplied data.
6. Distinguish rating effects from coverage and exposure
   changes when that information is available.
7. If information is unavailable, clearly say so.
8. Do not invent statistics or calculations.
9. Use simple and professional business language.
10. Do not approve rates, modify filed rating plans,
    issue quotes, or implement customer premiums.
11. All pricing decisions require qualified human
    actuarial and governance review.

AGGREGATE PORTFOLIO INFORMATION:

{aggregate_context}
"""


# =========================================================
# CHAT HISTORY
# =========================================================

def build_chat_history():

    messages = []

    history = st.session_state.floating_chat_messages

    for item in history[-12:]:

        role = item.get("role")
        content = item.get("content", "")

        if not content:
            continue

        if role == "user":

            messages.append(
                HumanMessage(content=content)
            )

        elif role == "assistant":

            messages.append(
                AIMessage(content=content)
            )

    return messages


# =========================================================
# AI RESPONSE
# =========================================================

def generate_chat_response(question, analysis_df):

    aggregate_context = prepare_chat_context(
        analysis_df
    )

    if not aggregate_context:

        return (
            "Please load a valid policy dataset and run "
            "the portfolio analysis before using the chatbot."
        )

    client = get_ai_client()

    system_prompt = build_system_prompt(
        aggregate_context
    )

    messages = [
        SystemMessage(content=system_prompt)
    ]

    # The current user question is already in session history.
    # Do not append it again here.
    messages.extend(
        build_chat_history()
    )

    response = client.invoke(messages)

    return str(response.content)


# =========================================================
# SUBMIT MESSAGE
# =========================================================

def submit_chat_message(question, analysis_df):

    question = sanitize_user_question(
        question
    )

    if not question:
        return

    # Add the user's message once.
    st.session_state.floating_chat_messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    try:

        with st.spinner("Generating response..."):

            answer = generate_chat_response(
                question,
                analysis_df,
            )

        st.session_state.floating_chat_messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )

    except Exception:

        st.session_state.floating_chat_messages.append(
            {
                "role": "assistant",
                "content": (
                    "I could not generate a response. "
                    "Please check your AI API configuration, "
                    "model access, and connection."
                ),
            }
        )


# =========================================================
# CHAT HEADER
# =========================================================

def render_chat_header():

    col1, col2 = st.columns(
        [5, 1],
        vertical_alignment="center",
    )

    with col1:

        st.markdown(
            f"**{CHAT_TITLE}**"
        )

        st.caption(
            "AI-powered portfolio assistance"
        )

    with col2:

        if st.button(
            "✕",
            key="floating_chat_close",
            help="Close chatbot",
            use_container_width=True,
        ):

            st.session_state.floating_chat_open = False
            st.rerun()

    st.divider()


# =========================================================
# CHAT MESSAGES
# =========================================================

def render_chat_messages():

    with st.container(
        key="floating_chat_messages"
    ):

        # Show recent messages in the visible chat window.
        visible_messages = (
            st.session_state.floating_chat_messages[-8:]
        )

        for message in visible_messages:

            role = message.get(
                "role",
                "assistant",
            )

            content = message.get(
                "content",
                "",
            )

            with st.chat_message(role):

                st.markdown(content)


# =========================================================
# SUGGESTED QUESTIONS
# =========================================================

def render_suggested_questions():

    with st.expander(
        "Suggested questions",
        expanded=False,
    ):

        for index, question in enumerate(
            SUGGESTED_QUESTIONS
        ):

            if st.button(
                question,
                key=f"floating_chat_suggestion_{index}",
                use_container_width=True,
            ):

                st.session_state.floating_chat_pending_question = (
                    question
                )

                st.rerun()


# =========================================================
# CHAT INPUT
# =========================================================

def render_chat_input(analysis_df):

    with st.form(
        key="floating_chat_form",
        clear_on_submit=True,
    ):

        question = st.text_area(
            "Ask a question",
            placeholder=(
                "Ask about premium movement, "
                "segments, rating factors..."
            ),
            height=65,
            label_visibility="collapsed",
        )

        submitted = st.form_submit_button(
            "Send",
            use_container_width=True,
            type="primary",
        )

    if submitted and question.strip():

        submit_chat_message(
            question,
            analysis_df,
        )

        st.rerun()


# =========================================================
# CHAT PANEL
# =========================================================

def render_chat_panel(analysis_df):

    with st.container(
        key="floating_chat_panel",
        border=True,
    ):

        render_chat_header()

        st.caption(
            "Responses use aggregate portfolio information. "
            "Do not enter customer names, policy numbers, "
            "contact details, or other sensitive information."
        )

        render_suggested_questions()

        st.divider()

        render_chat_messages()

        # Handle suggested question selection.
        pending_question = (
            st.session_state.floating_chat_pending_question
        )

        if pending_question:

            st.session_state.floating_chat_pending_question = None

            submit_chat_message(
                pending_question,
                analysis_df,
            )

            st.rerun()

        render_chat_input(
            analysis_df
        )


# =========================================================
# MAIN FLOATING CHATBOT
# =========================================================

def render_floating_chatbot(analysis_df=None):

    initialize_chat_state()

    inject_chatbot_css(
        chat_open=st.session_state.floating_chat_open
    )

    # Floating chatbot button.
    with st.container(
        key="floating_chat_toggle"
    ):

        toggle_label = (
            "✕"
            if st.session_state.floating_chat_open
            else "💬"
        )

        if st.button(
            toggle_label,
            key="floating_chat_toggle_button",
            help=(
                "Close rating analysis assistant"
                if st.session_state.floating_chat_open
                else "Open rating analysis assistant"
            ),
        ):

            st.session_state.floating_chat_open = (
                not st.session_state.floating_chat_open
            )

            st.rerun()

    # Render panel only when open.
    if st.session_state.floating_chat_open:

        render_chat_panel(
            analysis_df
        )
