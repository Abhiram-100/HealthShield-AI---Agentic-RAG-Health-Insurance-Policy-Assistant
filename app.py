"""
HealthShield AI — Health Insurance Policy Assistant
Streamlit front-end for the policy_assistant RAG pipeline.
"""

import os
import html
import time
import datetime as dt

import streamlit as st

from policy_assistant import config
from policy_assistant.pipeline import ask, build_health_assistant
from policy_assistant.vector_store import vector_store_exists
from policy_assistant.logger import get_logger

logger = get_logger(__name__)

# --------------------------------------------------------------------------- #
# PAGE CONFIG
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="HealthShield AI · Policy Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BOT_AVATAR = "🛡️"

# app.py — Replace the existing CSS block (lines 35–361) with this.
# Design: Warm ivory, forest green, editorial typography, minimalist chat.
# All existing Python logic, widgets, and pipeline integration remain unchanged.
# Preview only — switch to Build mode to apply and test the redesign.

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=DM+Serif+Display&family=IBM+Plex+Mono:wght@400;500&display=swap');

/* ============================================================
   DESIGN SYSTEM
   ============================================================ */

:root {
    --bg: #F7F8F4;
    --surface: #FFFFFF;
    --surface-alt: #EFF3EC;
    --forest: #173F35;
    --forest-light: #28614F;
    --accent: #287A59;
    --mint: #DDF0E5;
    --lime: #D9EDAB;
    --text: #1B3028;
    --muted: #62736B;
    --border: #DFE6DF;
    --border-hover: #8DB7A0;
    --danger: #B04444;
    --danger-bg: #FDECE9;
    --sidebar: #102F28;
    --sidebar-text: #EDF6EF;
    --sidebar-muted: #A8C3B6;
    --shadow: 0 4px 16px rgba(28, 59, 45, 0.045);
    --shadow-hover: 0 8px 24px rgba(28, 59, 45, 0.09);
}

html, body, .stApp, button, input, textarea,
[data-testid="stMarkdownContainer"] {
    font-family: 'DM Sans', sans-serif !important;
}

.stApp {
    background: var(--bg);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stMainBlockContainer"],
.block-container {
    max-width: 1120px;
    padding-top: 3.5rem;
    padding-bottom: 6rem;
}

[data-testid="stMain"] {
    color: var(--text);
}

[data-testid="stMain"] p,
[data-testid="stMain"] li {
    color: var(--text);
}

#MainMenu, footer {
    visibility: hidden;
}

code, pre {
    font-family: 'IBM Plex Mono', monospace !important;
}

::selection {
    background: #CBE8D6;
    color: #173F35;
}

::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}

::-webkit-scrollbar-track {
    background: transparent;
}

::-webkit-scrollbar-thumb {
    background: #B8CCC0;
    border-radius: 20px;
}

button:focus-visible,
textarea:focus-visible,
a:focus-visible {
    outline: 3px solid #65B58E !important;
    outline-offset: 3px;
}

/* ============================================================
   HERO — EDITORIAL INTRODUCTION
   ============================================================ */

.hero {
    position: relative;
    display: grid;
    grid-template-columns: 1.35fr 1fr;
    align-items: center;
    gap: 2.5rem;
    padding: 2.7rem 2.5rem;
    margin: 0.4rem 0 1rem;
    overflow: hidden;
    background: #E9F0E6;
    border: 1px solid #DCE7D9;
    border-radius: 24px;
}

.hero::before {
    content: "";
    position: absolute;
    width: 460px;
    height: 460px;
    right: -130px;
    top: -210px;
    border: 1px solid rgba(40, 122, 89, 0.12);
    border-radius: 50%;
    box-shadow:
        0 0 0 36px rgba(40, 122, 89, 0.035),
        0 0 0 72px rgba(40, 122, 89, 0.025),
        0 0 0 108px rgba(40, 122, 89, 0.018);
    pointer-events: none;
}

.hero > * {
    position: relative;
    z-index: 1;
    min-width: 0;
}

.hero-live {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    color: #306247;
    font-size: 0.73rem;
    font-weight: 700;
    margin-bottom: 1.1rem;
    letter-spacing: 0.015em;
}

.dot {
    width: 7px;
    height: 7px;
    background: #32875B;
    border-radius: 50%;
    box-shadow: 0 0 0 4px rgba(50, 135, 91, 0.12);
}

.hero h1.hero-title {
    font-family: 'DM Serif Display', Georgia, serif !important;
    font-size: clamp(2.15rem, 3.6vw, 3.4rem) !important;
    line-height: 1.08;
    font-weight: 400 !important;
    letter-spacing: -0.035em;
    color: #163D30 !important;
    margin: 0 !important;
    padding: 0 !important;
}

.hero p.hero-sub {
    color: #526A5B !important;
    font-size: 0.95rem;
    line-height: 1.75;
    margin: 1rem 0 0;
    max-width: 48ch;
}

.hero-facts {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 1.5rem;
}

.fact {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: rgba(255, 255, 255, 0.72);
    border: 1px solid #D8E5D7;
    border-radius: 50px;
    padding: 6px 11px;
    color: #52695B;
    font-size: 0.72rem;
    font-weight: 500;
}

.fact b {
    color: var(--forest);
    font-weight: 700;
}

.fact-dot {
    width: 6px;
    height: 6px;
    flex-shrink: 0;
    border-radius: 50%;
}

.fact-dot.ok {
    background: #349665;
}

.fact-dot.bad {
    background: #CE5656;
}

/* ============================================================
   POLICY CARD
   ============================================================ */

.pcard-wrap {
    display: flex;
    align-items: center;
    justify-content: center;
    min-width: 0;
    padding: 0.5rem;
}

.pcard {
    position: relative;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    width: 100%;
    max-width: 345px;
    min-height: 205px;
    padding: 1.4rem 1.5rem;
    border-radius: 19px;
    overflow: hidden;
    background: #174837;
    color: white;
    box-shadow:
        0 18px 35px -12px rgba(18, 62, 43, 0.3),
        8px 8px 0 #C9DCC4;
    transform: rotate(-3deg);
    transition: transform 0.35s ease, box-shadow 0.35s ease;
}

.pcard-wrap:hover .pcard {
    transform: rotate(0deg) translateY(-4px);
    box-shadow:
        0 22px 40px -12px rgba(18, 62, 43, 0.32),
        5px 5px 0 #C9DCC4;
}

.pcard::before,
.pcard::after {
    content: "";
    position: absolute;
    border-radius: 50%;
    pointer-events: none;
}

.pcard::before {
    width: 225px;
    height: 225px;
    right: -85px;
    bottom: -90px;
    border: 1px solid rgba(211, 237, 171, 0.19);
    box-shadow:
        0 0 0 18px rgba(211, 237, 171, 0.05),
        0 0 0 36px rgba(211, 237, 171, 0.04),
        0 0 0 54px rgba(211, 237, 171, 0.03);
}

.pcard::after {
    width: 85px;
    height: 85px;
    left: -40px;
    top: -45px;
    background: rgba(255, 255, 255, 0.045);
}

.pcard > * {
    position: relative;
    z-index: 1;
}

.pcard-top,
.pcard-bottom {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 1rem;
}

.pcard-brand {
    color: #FFFFFF;
    font-size: 1rem;
    font-weight: 700;
    letter-spacing: -0.03em;
}

.pcard-brand small {
    display: block;
    margin-top: 3px;
    color: #BBD8C7;
    font-size: 0.68rem;
    font-weight: 400;
    letter-spacing: 0;
}

.chip {
    position: relative;
    width: 35px;
    height: 35px;
    flex-shrink: 0;
    border-radius: 10px;
    background: var(--lime);
}

.chip::before,
.chip::after {
    content: "";
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    background: #23543E;
    border-radius: 2px;
}

.chip::before {
    width: 17px;
    height: 4px;
}

.chip::after {
    width: 4px;
    height: 17px;
}

.pcard-num {
    margin: 1.3rem 0;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.86rem;
    line-height: 1.5;
    font-weight: 500;
    color: #E0F1CB;
    overflow-wrap: anywhere;
}

.pcard-field {
    min-width: 0;
    flex: 1;
}

.pcard-field small {
    display: block;
    color: #B0CDBD;
    font-size: 0.61rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 4px;
}

.pcard-field span {
    display: block;
    color: #FFFFFF;
    font-size: 0.72rem;
    font-weight: 600;
    overflow-wrap: anywhere;
}

/* ============================================================
   SIDEBAR
   ============================================================ */

[data-testid="stSidebar"] {
    background: var(--sidebar);
    border-right: none;
    color: var(--sidebar-text);
}

[data-testid="stSidebarUserContent"] {
    padding-top: 1.3rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] label p {
    color: var(--sidebar-text) !important;
    font-size: 0.82rem;
}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: var(--sidebar-muted) !important;
    font-size: 0.76rem;
}

[data-testid="stSidebar"] [data-testid="stIconMaterial"] {
    color: var(--sidebar-text);
}

.sb-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 0 0 1.35rem;
    margin-bottom: 0.3rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.12);
}

.sb-logo {
    width: 43px;
    height: 43px;
    display: grid;
    place-items: center;
    flex-shrink: 0;
    border-radius: 13px;
    background: var(--lime);
    font-size: 1.3rem;
}

.sb-name {
    color: #FFFFFF;
    font-size: 1.12rem;
    font-weight: 700;
    letter-spacing: -0.04em;
}

.sb-tag {
    color: var(--sidebar-muted);
    font-size: 0.73rem;
    margin-top: 2px;
}

.sb-h {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--sidebar-muted);
    margin: 1rem 0 0.15rem;
}

.readiness {
    padding: 1rem;
    border-radius: 13px;
    border: 1px solid transparent;
}

.readiness.ok {
    background: rgba(166, 222, 155, 0.1);
    border-color: rgba(166, 222, 155, 0.2);
}

.readiness.bad {
    background: rgba(255, 151, 151, 0.1);
    border-color: rgba(255, 151, 151, 0.24);
}

.readiness-title {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.86rem;
    font-weight: 700;
}

.readiness.ok .readiness-title {
    color: var(--lime);
}

.readiness.bad .readiness-title {
    color: #FFB9B9;
}

.readiness-sub {
    margin-top: 5px;
    color: #B9D1C4;
    font-size: 0.73rem;
    line-height: 1.55;
}

.check {
    display: flex;
    align-items: flex-start;
    gap: 11px;
    padding: 0.75rem 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.09);
}

.check:last-child {
    border-bottom: none;
}

.check-ic {
    display: grid;
    place-items: center;
    width: 21px;
    height: 21px;
    flex-shrink: 0;
    border-radius: 7px;
    font-size: 0.73rem;
    font-weight: 800;
}

.check-ic.ok {
    background: rgba(183, 232, 160, 0.15);
    color: #C9EFAF;
}

.check-ic.bad {
    background: rgba(255, 152, 152, 0.15);
    color: #FFB9B9;
}

.check-t {
    font-size: 0.82rem;
    font-weight: 600;
    color: #F1F8F3;
}

.check-d {
    margin-top: 3px;
    color: var(--sidebar-muted);
    font-size: 0.72rem;
    line-height: 1.5;
    overflow-wrap: anywhere;
}

.spec {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
}

.spec > div {
    min-width: 0;
    padding: 0.75rem;
    background: rgba(255, 255, 255, 0.055);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 11px;
}

.spec small {
    display: block;
    color: var(--sidebar-muted);
    font-size: 0.67rem;
    line-height: 1.4;
}

.spec b {
    display: block;
    color: #EAF5EC;
    margin-top: 5px;
    font-size: 0.76rem;
    font-weight: 600;
    overflow-wrap: anywhere;
}

/* ============================================================
   SECTION HEADINGS
   ============================================================ */

.sec {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    margin: 1.2rem 0 0.4rem;
}

.sec h3 {
    font-family: 'DM Sans', sans-serif !important;
    color: var(--text) !important;
    font-size: 1.05rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.035em;
    padding: 0 !important;
    margin: 0 !important;
}

.sec span {
    color: var(--muted);
    font-size: 0.8rem;
}

.sec::after {
    content: "";
    height: 1px;
    min-width: 20px;
    flex: 1;
    background: var(--border);
}

/* ============================================================
   BUTTONS
   ============================================================ */

div[data-testid="stButton"] > button,
div[data-testid="stDownloadButton"] > button {
    background: var(--surface);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.72rem 1rem;
    font-weight: 500;
    box-shadow: none;
    transition:
        background 0.2s ease,
        border-color 0.2s ease,
        transform 0.2s ease,
        box-shadow 0.2s ease;
}

div[data-testid="stButton"] > button:hover:not(:disabled),
div[data-testid="stDownloadButton"] > button:hover:not(:disabled) {
    background: #F0F7EF;
    border-color: var(--border-hover);
    color: var(--forest);
    box-shadow: var(--shadow);
}

div[data-testid="stButton"] > button:disabled,
div[data-testid="stDownloadButton"] > button:disabled {
    opacity: 0.48;
    cursor: not-allowed;
}

[data-testid="stSidebar"] div[data-testid="stDownloadButton"] > button {
    background: var(--lime);
    border: 1px solid var(--lime);
    border-radius: 10px;
}

[data-testid="stSidebar"] div[data-testid="stDownloadButton"] > button p {
    color: #173D2E !important;
    font-weight: 700;
}

[data-testid="stSidebar"] div[data-testid="stDownloadButton"] > button:hover:not(:disabled) {
    background: #E6F8BF;
    border-color: #E6F8BF;
    transform: translateY(-1px);
}

[data-testid="stSidebar"] div[data-testid="stButton"] > button {
    background: transparent;
    border: 1px solid rgba(255, 255, 255, 0.2);
    border-radius: 10px;
    color: var(--sidebar-text);
}

[data-testid="stSidebar"] div[data-testid="stButton"] > button:hover:not(:disabled) {
    background: rgba(255, 159, 159, 0.1);
    border-color: rgba(255, 159, 159, 0.45);
}

[data-testid="stSidebar"] div[data-testid="stButton"] > button:hover:not(:disabled) p {
    color: #FFC1C1 !important;
}

/* Console toggle */

.st-key-sidebar_toggle button {
    background: transparent !important;
    border: 1px solid #DCE4DB !important;
    border-radius: 9px !important;
    padding: 0.4rem 0.75rem !important;
    min-height: 36px;
    box-shadow: none !important;
}

.st-key-sidebar_toggle button p {
    color: var(--muted) !important;
    font-size: 0.76rem !important;
    font-weight: 600;
}

.st-key-sidebar_toggle button:hover {
    background: #E9F0E6 !important;
    border-color: #B7CEBB !important;
}

/* ============================================================
   SUGGESTED QUESTIONS
   ============================================================ */

:is(
    .st-key-sample_0,
    .st-key-sample_1,
    .st-key-sample_2,
    .st-key-sample_3
) button {
    position: relative;
    display: flex;
    justify-content: flex-start !important;
    align-items: center !important;
    text-align: left !important;
    padding: 1.1rem 2.8rem 1.1rem 3.5rem !important;
    min-height: 88px;
    background: #FFFFFF !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    box-shadow: var(--shadow) !important;
}

:is(
    .st-key-sample_0,
    .st-key-sample_1,
    .st-key-sample_2,
    .st-key-sample_3
) button p {
    color: #263E32 !important;
    font-size: 0.89rem !important;
    font-weight: 500;
    text-align: left !important;
    line-height: 1.55;
}

:is(
    .st-key-sample_0,
    .st-key-sample_1,
    .st-key-sample_2,
    .st-key-sample_3
) button::before {
    position: absolute;
    left: 1rem;
    top: 50%;
    transform: translateY(-50%);
    display: grid;
    place-items: center;
    width: 29px;
    height: 29px;
    border-radius: 9px;
    background: #E9F3E9;
    color: #286346;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.74rem;
    font-weight: 500;
}

.st-key-sample_0 button::before {
    content: "01";
}

.st-key-sample_1 button::before {
    content: "02";
    background: #F9EEDC;
    color: #94651E;
}

.st-key-sample_2 button::before {
    content: "03";
    background: #E8EEF8;
    color: #3E6095;
}

.st-key-sample_3 button::before {
    content: "04";
    background: #F1EAF8;
    color: #765297;
}

:is(
    .st-key-sample_0,
    .st-key-sample_1,
    .st-key-sample_2,
    .st-key-sample_3
) button::after {
    content: "↗";
    position: absolute;
    right: 1.15rem;
    top: 50%;
    transform: translateY(-50%);
    color: #7E9C8A;
    font-size: 1.15rem;
    transition: transform 0.2s ease;
}

:is(
    .st-key-sample_0,
    .st-key-sample_1,
    .st-key-sample_2,
    .st-key-sample_3
) button:hover {
    transform: translateY(-3px);
    background: #FCFFFB !important;
    border-color: #A4C5AC !important;
    box-shadow: var(--shadow-hover) !important;
}

:is(
    .st-key-sample_0,
    .st-key-sample_1,
    .st-key-sample_2,
    .st-key-sample_3
) button:hover::after {
    transform: translate(3px, -65%);
    color: var(--accent);
}

/* ============================================================
   CONVERSATION
   ============================================================ */

.u-row {
    display: flex;
    justify-content: flex-end;
    margin: 0.6rem 0 1rem;
}

.u-bubble {
    max-width: 76%;
    padding: 0.9rem 1.25rem;
    background: var(--forest);
    color: #FFFFFF;
    border-radius: 19px 19px 5px 19px;
    box-shadow: 0 4px 12px rgba(23, 63, 53, 0.12);
    font-size: 0.94rem;
    line-height: 1.65;
    overflow-wrap: anywhere;
}

[data-testid="stChatMessage"] {
    background: #FFFFFF !important;
    border: 1px solid var(--border);
    border-radius: 5px 19px 19px 19px;
    padding: 1.25rem 1.4rem;
    margin-bottom: 0.9rem;
    box-shadow: var(--shadow);
    color: var(--text);
}

[data-testid="stChatMessageContent"] {
    min-width: 0;
}

[data-testid="stChatMessage"] p {
    color: #293F34 !important;
    font-size: 0.95rem;
    line-height: 1.8;
}

[data-testid="stChatMessage"] li {
    color: #293F34 !important;
    font-size: 0.94rem;
    line-height: 1.75;
    margin-bottom: 4px;
}

[data-testid="stChatMessage"] strong {
    color: #174837;
    font-weight: 700;
}

[data-testid="stChatMessage"] :is(h1, h2, h3, h4) {
    color: var(--forest) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 700;
    letter-spacing: -0.025em;
}

[data-testid="stChatMessage"] a {
    color: #237654;
    text-decoration-color: #A6CDB5;
    text-underline-offset: 3px;
}

[data-testid="stChatMessage"] code {
    background: #EAF3EA;
    color: #226144;
    padding: 2px 6px;
    border-radius: 5px;
    font-size: 0.85em;
}

[data-testid="stChatMessage"] pre {
    background: #F0F5EF;
    border: 1px solid #DFE9DE;
    border-radius: 12px;
    padding: 1rem;
    overflow-x: auto;
}

[data-testid="stChatMessage"] pre code {
    padding: 0;
    background: transparent;
}

[data-testid="stChatMessage"] blockquote {
    background: #F2F6F0;
    border-left: 3px solid #72A986;
    border-radius: 0 10px 10px 0;
    padding: 0.7rem 1rem;
    color: #52695B;
}

[data-testid="stChatMessage"] table {
    width: 100%;
    font-size: 0.86rem;
    border-collapse: collapse;
}

[data-testid="stChatMessage"] th {
    background: #EAF2E8;
    color: var(--forest);
    font-weight: 700;
    text-align: left;
}

[data-testid="stChatMessage"] td,
[data-testid="stChatMessage"] th {
    border: 1px solid #DFE8DF;
    padding: 10px 13px;
}

[data-testid="stChatMessage"] td {
    color: var(--text);
}

[data-testid="stChatMessage"] tr:nth-child(even) td {
    background: #F8FAF7;
}

/* Answer metadata */

.a-meta {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px 16px;
    padding-top: 0.85rem;
    margin-top: 1rem;
    border-top: 1px solid #E8EDE7;
    color: var(--muted);
    font-size: 0.73rem;
}

.a-meta b {
    color: #315F45;
    font-weight: 600;
}

/* Loading indicator */

.typing {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    color: var(--muted);
    font-size: 0.87rem;
    font-weight: 500;
}

.typing i {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #4D9969;
    display: inline-block;
    animation: typingBounce 1.3s ease-in-out infinite;
}

.typing i:first-child {
    margin-left: 5px;
}

.typing i:nth-child(2) {
    animation-delay: 0.16s;
}

.typing i:nth-child(3) {
    animation-delay: 0.32s;
}

@keyframes typingBounce {
    0%, 60%, 100% {
        opacity: 0.35;
        transform: translateY(0);
    }
    30% {
        opacity: 1;
        transform: translateY(-5px);
    }
}

/* ============================================================
   CHAT INPUT
   ============================================================ */

[data-testid="stBottom"] {
    background: transparent !important;
}

[data-testid="stBottom"] > div {
    background: transparent !important;
}

[data-testid="stBottomBlockContainer"] {
    max-width: 1120px;
    padding-top: 1.2rem;
    padding-bottom: 1.3rem;
    background: linear-gradient(
        180deg,
        rgba(247, 248, 244, 0),
        #F7F8F4 28%
    ) !important;
}

[data-testid="stChatInput"] {
    background: #FFFFFF !important;
    border: 1px solid #CFDDD0 !important;
    border-radius: 20px !important;
    padding: 5px 8px !important;
    box-shadow:
        0 8px 30px rgba(29, 59, 43, 0.08),
        0 2px 5px rgba(29, 59, 43, 0.03);
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

[data-testid="stChatInput"]:focus-within {
    border-color: #579C72 !important;
    box-shadow:
        0 0 0 4px rgba(87, 156, 114, 0.12),
        0 8px 30px rgba(29, 59, 43, 0.06);
}

[data-testid="stChatInput"] [data-baseweb="textarea"],
[data-testid="stChatInput"] [data-baseweb="base-input"] {
    background: transparent !important;
    border-color: transparent !important;
}

[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: var(--text) !important;
    caret-color: var(--accent);
    font-size: 0.95rem !important;
    line-height: 1.6;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #7D8E83 !important;
    opacity: 1;
}

[data-testid="stChatInputSubmitButton"] {
    background: var(--forest) !important;
    color: #FFFFFF !important;
    border-radius: 13px !important;
    transition: background 0.2s ease, transform 0.2s ease;
}

[data-testid="stChatInputSubmitButton"]:hover:not(:disabled) {
    background: #28614F !important;
    transform: translateY(-1px);
}

[data-testid="stChatInputSubmitButton"]:disabled {
    background: #E6EEE5 !important;
    color: #829787 !important;
}

/* ============================================================
   POLICY EXCERPTS
   ============================================================ */

[data-testid="stExpander"] details {
    background: #F8FAF6 !important;
    border: 1px solid #DFE8DD !important;
    border-radius: 13px !important;
    overflow: hidden;
}

[data-testid="stExpander"] summary {
    color: #376448 !important;
    font-size: 0.83rem;
    font-weight: 600;
    transition: background 0.2s ease;
}

[data-testid="stExpander"] summary p {
    color: #376448 !important;
    font-size: 0.83rem !important;
    font-weight: 600;
}

[data-testid="stExpander"] summary:hover {
    background: #EDF4EA !important;
}

.cite {
    display: grid;
    grid-template-columns: 29px minmax(0, 1fr);
    gap: 13px;
    padding: 1rem 0;
    border-bottom: 1px solid #DFE8DD;
}

.cite:last-child {
    border-bottom: none;
}

.cite-n {
    display: grid;
    place-items: center;
    width: 28px;
    height: 28px;
    border-radius: 8px;
    background: #DDEDDC;
    color: #286346;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    font-weight: 500;
}

.cite-t {
    color: #234934;
    font-size: 0.82rem;
    font-weight: 700;
    margin-bottom: 6px;
    overflow-wrap: anywhere;
}

.cite-b {
    color: #566C5D;
    font-size: 0.84rem;
    line-height: 1.75;
    overflow-wrap: anywhere;
}

/* ============================================================
   FEEDBACK & STATUS
   ============================================================ */

[data-testid="stFeedback"] button {
    background: transparent !important;
    border-color: transparent !important;
    border-radius: 8px !important;
    color: #6D8977;
    transition: background 0.2s ease;
}

[data-testid="stFeedback"] button:hover {
    background: #E7F1E5 !important;
    color: var(--forest);
}

[data-testid="stFeedback"] button[aria-pressed="true"] {
    color: var(--accent) !important;
    background: #DCEEDC !important;
}

[data-testid="stSpinner"] {
    color: var(--forest);
}

[data-testid="stAlert"] {
    border-radius: 14px;
    overflow: hidden;
}

hr {
    border-color: var(--border);
}

/* ============================================================
   DISCLAIMER
   ============================================================ */

.note {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    padding: 1.05rem 1.2rem;
    margin-top: 1.8rem;
    background: #EFF2EB;
    border: 1px solid #E1E8DD;
    border-radius: 14px;
    color: #5E7163;
    font-size: 0.79rem;
    line-height: 1.7;
}

.note > span:first-child {
    flex-shrink: 0;
    color: #497257;
    font-size: 1.05rem;
    line-height: 1.3;
}

.note b {
    color: #31513D;
    font-weight: 700;
}

/* ============================================================
   RESPONSIVE LAYOUT
   ============================================================ */

@media (max-width: 1050px) {
    .hero {
        grid-template-columns: 1fr;
        padding: 2rem;
        gap: 1.8rem;
    }

    .pcard-wrap {
        justify-content: flex-start;
        padding-left: 0;
    }

    .pcard {
        transform: rotate(0deg);
        max-width: 360px;
        min-height: 190px;
    }

    .hero h1.hero-title {
        font-size: 2.65rem !important;
    }
}

@media (max-width: 768px) {
    [data-testid="stMainBlockContainer"],
    .block-container {
        padding-left: 1.15rem;
        padding-right: 1.15rem;
        padding-top: 3.8rem;
        padding-bottom: 5rem;
    }

    .hero {
        border-radius: 19px;
        padding: 1.5rem;
        gap: 1.5rem;
    }

    .hero h1.hero-title {
        font-size: 2.25rem !important;
    }

    .hero p.hero-sub {
        font-size: 0.89rem;
    }

    .hero-facts {
        gap: 6px;
    }

    .fact {
        font-size: 0.69rem;
        padding: 5px 9px;
    }

    .pcard {
        max-width: 100%;
        min-height: 180px;
        padding: 1.2rem;
    }

    .u-bubble {
        max-width: 90%;
    }

    [data-testid="stChatMessage"] {
        padding: 1rem;
    }

    [data-testid="stChatMessage"] p {
        font-size: 0.9rem;
    }

    [data-testid="stBottomBlockContainer"] {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .sec {
        gap: 8px;
    }

    .sec h3 {
        font-size: 1rem !important;
    }

    .sec span {
        font-size: 0.74rem;
    }

    .note {
        padding: 0.9rem 1rem;
    }
}

@media (max-width: 480px) {
    .hero {
        padding: 1.25rem;
    }

    .hero h1.hero-title {
        font-size: 2rem !important;
    }

    .hero-live {
        font-size: 0.68rem;
    }

    .pcard-bottom {
        gap: 0.6rem;
    }

    .pcard-field span {
        font-size: 0.68rem;
    }

    .a-meta {
        gap: 6px 10px;
        font-size: 0.69rem;
    }

    .u-bubble {
        max-width: 94%;
        padding: 0.8rem 1rem;
    }
}

@media (prefers-reduced-motion: reduce) {
    *,
    *::before,
    *::after {
        animation: none !important;
        transition: none !important;
        scroll-behavior: auto !important;
    }
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# SIDEBAR VISIBILITY
# --------------------------------------------------------------------------- #
if "sidebar_open" not in st.session_state:
    st.session_state.sidebar_open = True

if not st.session_state.sidebar_open:
    _SIDEBAR_CSS = "<style>[data-testid='stSidebar'] { display: none !important; }</style>"
else:
    _SIDEBAR_CSS = """
        <style>
            [data-testid="stSidebar"] {
                display: flex !important; visibility: visible !important; opacity: 1 !important;
                transform: none !important; margin-left: 0 !important; left: 0 !important;
                width: 310px !important; min-width: 310px !important; max-width: 310px !important;
            }
            [data-testid="stSidebar"] > div { visibility: visible !important; }
        </style>
    """
st.markdown(_SIDEBAR_CSS, unsafe_allow_html=True)


def toggle_sidebar():
    st.session_state.sidebar_open = not st.session_state.sidebar_open


# --------------------------------------------------------------------------- #
# HELPERS
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def load_assistant():
    """Initialise and cache the health assistant agent."""
    try:
        config.check_api_key()
        return build_health_assistant(), None
    except Exception as exc:  # noqa: BLE001
        logger.error("Error loading health assistant: %s", exc, exc_info=True)
        return None, str(exc)


def _clean_sources(raw):
    """Normalise whatever the pipeline hands back into [{'title', 'text'}]."""
    if not raw:
        return []
    if isinstance(raw, (str, bytes)):
        raw = [raw]

    out = []
    for i, item in enumerate(raw, start=1):
        title, text = f"Clause excerpt {i}", ""
        page_content = getattr(item, "page_content", None) or getattr(item, "text", None)
        metadata = getattr(item, "metadata", None)

        if isinstance(item, dict):
            text = item.get("page_content") or item.get("text") or item.get("content") or ""
            metadata = item.get("metadata") or item
        elif page_content is not None:
            text = page_content
        else:
            text = str(item)

        if isinstance(metadata, dict):
            src = metadata.get("source") or metadata.get("file_name") or metadata.get("file_path")
            page = metadata.get("page") or metadata.get("page_number") or metadata.get("page_label")
            bits = []
            if src:
                bits.append(os.path.basename(str(src)))
            if page is not None:
                bits.append(f"page {page}")
            if bits:
                title = ", ".join(bits)

        text = " ".join(str(text).split())
        if text:
            out.append({"title": title, "text": text})
    return out


def normalise_answer(raw):
    """Return (answer_text, sources) for a variety of pipeline return shapes."""
    if isinstance(raw, str):
        return raw, []
    if isinstance(raw, tuple) and len(raw) == 2:
        return str(raw[0]), _clean_sources(raw[1])
    if isinstance(raw, dict):
        text = (raw.get("answer") or raw.get("output") or raw.get("result")
                or raw.get("response") or raw.get("content") or "")
        sources = (raw.get("sources") or raw.get("source_documents")
                   or raw.get("context") or raw.get("documents") or [])
        return (str(text) if text else str(raw)), _clean_sources(sources)
    text = getattr(raw, "answer", None) or getattr(raw, "content", None) or getattr(raw, "output", None)
    sources = getattr(raw, "sources", None) or getattr(raw, "source_documents", None)
    if text is not None:
        return str(text), _clean_sources(sources)
    return str(raw), []


def stream_text(text, delay=0.012):
    for token in text.split(" "):
        yield token + " "
        time.sleep(delay)


def render_user(text):
    st.markdown(
        f'<div class="u-row"><div class="u-bubble">{html.escape(text)}</div></div>',
        unsafe_allow_html=True,
    )


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"Show the {len(sources)} policy excerpt(s) this answer is based on"):
        for i, s in enumerate(sources, start=1):
            snippet = html.escape(s["text"][:900]) + ("…" if len(s["text"]) > 900 else "")
            st.markdown(
                f'<div class="cite"><div class="cite-n">{i}</div>'
                f'<div><div class="cite-t">{html.escape(s["title"])}</div>'
                f'<div class="cite-b">{snippet}</div></div></div>',
                unsafe_allow_html=True,
            )


def render_meta(msg):
    bits = []
    if msg.get("elapsed") is not None:
        bits.append(f"Answered in <b>{msg['elapsed']:.1f}s</b>")
    if msg.get("sources"):
        bits.append(f"<b>{len(msg['sources'])}</b> excerpts retrieved")
    bits.append(f"Model <b>{html.escape(str(config.LLM_MODEL_NAME))}</b>")
    st.markdown('<div class="a-meta">' + "".join(f"<span>{b}</span>" for b in bits) + "</div>",
                unsafe_allow_html=True)


def render_feedback(idx):
    """Thumbs up/down under an answer (only on Streamlit builds that ship st.feedback)."""
    if not hasattr(st, "feedback"):
        return
    key = f"fb_{idx}"
    val = st.feedback("thumbs", key=key)
    if val is not None and st.session_state.get(f"{key}_logged") != val:
        st.session_state[f"{key}_logged"] = val
        logger.info("Feedback on message %s: %s", idx, "up" if val == 1 else "down")


def transcript_markdown(messages):
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [f"# HealthShield AI — Conversation\n\n_Exported {stamp}_\n"]
    for m in messages:
        who = "You" if m["role"] == "user" else "HealthShield AI"
        lines.append(f"\n### {who}\n\n{m['content']}\n")
        for i, s in enumerate(m.get("sources", []), start=1):
            lines.append(f"> [{i}] **{s['title']}** — {s['text'][:500]}\n")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# STATE
# --------------------------------------------------------------------------- #
GREETING = (
    "Hello — I'm your policy advisor. Ask about coverage limits, exclusions, waiting periods, "
    "room-rent caps or claim procedures, and I'll answer from your policy document and show "
    "you the exact excerpts I relied on."
)

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": GREETING, "sources": []}]
if "pending" not in st.session_state:
    st.session_state.pending = None

# --------------------------------------------------------------------------- #
# SYSTEM CHECKS
# --------------------------------------------------------------------------- #
pdf_ok = os.path.exists(config.DATA_FILE_PATH)
try:
    qdrant_ok = bool(vector_store_exists())
except Exception:  # noqa: BLE001
    qdrant_ok = False
all_ok = pdf_ok and qdrant_ok
pdf_name = os.path.basename(config.DATA_FILE_PATH)

# --------------------------------------------------------------------------- #
# SIDEBAR
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown(
        '<div class="sb-brand"><div class="sb-logo">🛡️</div>'
        '<div><div class="sb-name">HealthShield AI</div>'
        '<div class="sb-tag">Policy assistant console</div></div></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="readiness {"ok" if all_ok else "bad"}">'
        f'<div class="readiness-title">{"✓ Ready to answer" if all_ok else "⚠ Needs attention"}</div>'
        f'<div class="readiness-sub">{"Document indexed and vector store reachable." if all_ok else "One or more components are unavailable — see below."}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sb-h">Components</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="check"><div class="check-ic {"ok" if pdf_ok else "bad"}">{"✓" if pdf_ok else "!"}</div>'
        f'<div><div class="check-t">Policy document</div><div class="check-d">{html.escape(pdf_name)}</div></div></div>'
        f'<div class="check"><div class="check-ic {"ok" if qdrant_ok else "bad"}">{"✓" if qdrant_ok else "!"}</div>'
        f'<div><div class="check-t">Vector store</div><div class="check-d">Collection {html.escape(str(config.QDRANT_COLLECTION_NAME))}</div></div></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sb-h">Pipeline</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="spec">'
        f'<div><small>Language model</small><b>{html.escape(str(config.LLM_MODEL_NAME))}</b></div>'
        f'<div><small>Embeddings</small><b>{html.escape(str(config.EMBEDDING_MODEL_NAME))}</b></div>'
        f'<div><small>Excerpts per answer</small><b>{config.TOP_K_RESULTS}</b></div>'
        f'<div><small>Chunk size</small><b>{config.CHUNK_SIZE} chars</b></div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sb-h">Preferences</div>', unsafe_allow_html=True)
    show_sources = st.toggle("Show policy excerpts under answers", value=True)
    typing_fx = st.toggle("Animate answers as they arrive", value=True)

    st.markdown('<div class="sb-h">This conversation</div>', unsafe_allow_html=True)
    turns = sum(1 for m in st.session_state.messages if m["role"] == "user")
    st.caption(f"{turns} question{'s' if turns != 1 else ''} asked")
    st.download_button(
        "Download conversation (.md)",
        data=transcript_markdown(st.session_state.messages),
        file_name=f"healthshield-chat-{dt.datetime.now():%Y%m%d-%H%M}.md",
        mime="text/markdown",
        use_container_width=True,
        disabled=turns == 0,
    )
    if st.button("Clear conversation", use_container_width=True, disabled=turns == 0):
        st.session_state.messages = [{"role": "assistant", "content": GREETING, "sources": []}]
        st.toast("Conversation cleared")
        st.rerun()

# --------------------------------------------------------------------------- #
# TOGGLE + HERO
# --------------------------------------------------------------------------- #
_tc, _ = st.columns([1, 5])
with _tc:
    st.button(
        "◀  Hide console" if st.session_state.sidebar_open else "☰  Show console",
        key="sidebar_toggle", on_click=toggle_sidebar, use_container_width=True,
        help="Collapse or expand the console panel",
    )

st.markdown(
    f"""
<div class="hero">
  <div>
    <div class="hero-live"><span class="dot"></span> Answers grounded in your policy document</div>
    <h1 class="hero-title">Know exactly what<br/>your policy covers</h1>
    <p class="hero-sub">
      Ask about coverage limits, exclusions, waiting periods and room-rent caps.
      Every answer is drawn from the document and comes with the clauses it relied on.
    </p>
    <div class="hero-facts">
      <div class="fact"><span class="fact-dot {'ok' if pdf_ok else 'bad'}"></span>Document <b>{'indexed' if pdf_ok else 'missing'}</b></div>
      <div class="fact"><span class="fact-dot {'ok' if qdrant_ok else 'bad'}"></span>Search <b>{'online' if qdrant_ok else 'offline'}</b></div>
      <div class="fact"><span class="fact-dot ok"></span><b>{config.TOP_K_RESULTS}</b>&nbsp;excerpts per answer</div>
    </div>
  </div>
  <div class="pcard-wrap">
    <div class="pcard">
      <div class="pcard-top">
        <div class="pcard-brand">HealthShield AI<small>Policy knowledge card</small></div>
        <div class="chip"></div>
      </div>
      <div class="pcard-num">{html.escape(pdf_name)}</div>
      <div class="pcard-bottom">
        <div class="pcard-field"><small>Index</small><span>{html.escape(str(config.QDRANT_COLLECTION_NAME))}</span></div>
        <div class="pcard-field"><small>Model</small><span>{html.escape(str(config.LLM_MODEL_NAME))}</span></div>
      </div>
    </div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# AGENT BOOT
# --------------------------------------------------------------------------- #
with st.spinner("Connecting to the vector store and loading the agent…"):
    agent, error_msg = load_assistant()

if error_msg:
    st.error(f"**The assistant couldn't start.** {error_msg}")
    st.info(
        "Check that `.env` contains a valid `GOOGLE_API_KEY`, `JINA_API_KEY` and the "
        "`QDRANT_*` connection settings, then reload this page."
    )
    st.stop()

# --------------------------------------------------------------------------- #
# SUGGESTED QUESTIONS (only before the first question)
# --------------------------------------------------------------------------- #
SAMPLES = [
    "How do room rent limits differ between Optima Select and Optima Secure?",
    "What are the waiting periods for pre-existing diseases?",
    "Are day care procedures and AYUSH treatments covered?",
    "Explain the restoration benefit clause.",
]

if len(st.session_state.messages) <= 1:
    st.markdown('<div class="sec"><h3>Try one of these</h3><span>or type your own below</span></div>',
                unsafe_allow_html=True)
    cols = st.columns(2)
    for i, q in enumerate(SAMPLES):
        with cols[i % 2]:
            if st.button(q, key=f"sample_{i}", use_container_width=True):
                st.session_state.pending = q
                st.rerun()

st.markdown('<div class="sec"><h3>Conversation</h3></div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# HISTORY
# --------------------------------------------------------------------------- #
for idx, msg in enumerate(st.session_state.messages):
    if msg["role"] == "user":
        render_user(msg["content"])
        continue
    with st.chat_message("assistant", avatar=BOT_AVATAR):
        st.markdown(msg["content"])
        if show_sources:
            render_sources(msg.get("sources"))
        if idx > 0:  # no footer/feedback on the greeting
            render_meta(msg)
            render_feedback(idx)

# --------------------------------------------------------------------------- #
# INPUT + RESPONSE
# --------------------------------------------------------------------------- #
typed = st.chat_input("Ask anything about your health insurance policy…")
query = typed or st.session_state.pending
st.session_state.pending = None

if query:
    st.session_state.messages.append({"role": "user", "content": query, "sources": []})
    render_user(query)

    with st.chat_message("assistant", avatar=BOT_AVATAR):
        placeholder = st.empty()
        placeholder.markdown(
            '<div class="typing">Reading the policy and matching clauses <i></i><i></i><i></i></div>',
            unsafe_allow_html=True,
        )
        t0 = time.perf_counter()
        try:
            raw = ask(agent, query)
            elapsed = time.perf_counter() - t0
            answer, sources = normalise_answer(raw)
            placeholder.empty()

            if typing_fx:
                st.write_stream(stream_text(answer))
            else:
                st.markdown(answer)

            record = {"role": "assistant", "content": answer, "sources": sources, "elapsed": elapsed}
            st.session_state.messages.append(record)

            if show_sources:
                render_sources(sources)
            render_meta(record)
            render_feedback(len(st.session_state.messages) - 1)

        except Exception as exc:  # noqa: BLE001
            placeholder.empty()
            logger.error("Query failed: %s", exc, exc_info=True)
            err = (
                "I couldn't retrieve an answer for that question. "
                f"The pipeline reported: `{exc}`. Try rephrasing, or check the console for component status."
            )
            st.error(err)
            st.session_state.messages.append({"role": "assistant", "content": err, "sources": []})

# --------------------------------------------------------------------------- #
# FOOTER NOTE
# --------------------------------------------------------------------------- #
st.markdown(
    '<div class="note"><span>ⓘ</span><span><b>For guidance only.</b> Answers are generated from the '
    'uploaded policy wording and may omit context. Confirm benefits, limits and exclusions with your '
    'insurer before making a claim decision.</span></div>',
    unsafe_allow_html=True,
)