# app.py
# PowerDash AI SDR – Outbound Email Sender (Founder-controlled)
#
# Upgrades included (Streamlit Cloud hardened):
# - Persistent settings (settings.json)
# - Resumable sending with checkpointing (session_state + run_state.json)
# - Batch sending + auto-rerun to avoid long fragile runs on Streamlit Cloud
# - Reuse a single SMTP connection per batch
# - Retry/backoff on transient SMTP errors
# - "Already sent" protection (per-session + optional persistent registry file)
# - Resume / Reset controls
#
# Notes:
# - Streamlit Cloud can still restart the container occasionally; batching + checkpointing
#   makes partial runs recoverable without double-sending.

import os
import json
import time
import smtplib
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from typing import Dict, Any, Optional, List

import pandas as pd
import streamlit as st
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# OpenAI is optional in this app (only used for template suggestions)
try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # type: ignore


# -----------------------------
# Config / Secrets
# -----------------------------
APP_TZ_DEFAULT = "Europe/London"
TEMPLATES_FILE = "templates.json"

# New persistence files
SETTINGS_FILE = "settings.json"
RUN_STATE_FILE = "run_state.json"
SENT_REGISTRY_FILE = "sent_registry.json"  # survives reruns/restarts while container lives

FROM_NAME_DEFAULT = "Martin McDonald"
DEFAULT_SEND_DELAY_SECONDS = 120  # conservative baseline
DEFAULT_MAX_EMAILS = 25
DEFAULT_BATCH_SIZE = 1  # Streamlit Cloud-friendly (especially with 60s gaps)

# Prefer Streamlit secrets if present; fall back to env vars
def get_secret(key: str, default: Optional[str] = None) -> Optional[str]:
    if "secrets" in dir(st) and key in st.secrets:
        return str(st.secrets[key])
    return os.getenv(key, default)


SMTP_HOST = get_secret("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(get_secret("SMTP_PORT", "587") or "587")
SMTP_USER = get_secret("SMTP_USER")
SMTP_PASSWORD = get_secret("SMTP_PASSWORD")

OPENAI_API_KEY = get_secret("OPENAI_API_KEY")
OPENAI_MODEL = get_secret("OPENAI_MODEL", "gpt-4o-mini")


# -----------------------------
# Defaults: templates + settings
# -----------------------------
DEFAULT_TEMPLATES: Dict[str, Dict[str, str]] = {
    "Scheduler": {
        "subject": "Simplifying interview scheduling",
        "body": """Hi {first_name},

Interview scheduling often creates unnecessary back-and-forth, especially when coordinating availability with hiring managers.

I’m building PowerDash Interview Scheduler as a lightweight option: hiring managers share a screenshot or PDF of availability, and candidates select a suitable time themselves — no calendar integrations.

Worth a quick look?

Best,
Martin
Martin McDonald
PowerDash HR""",
    },
    "Suite": {
        "subject": "Reducing HR admin overhead",
        "body": """Hi {first_name},

Many HR teams still spend a lot of time on manual operational work across hiring, onboarding, and reporting.

I’m building PowerDash HR Suite as a lightweight operational layer that sits alongside existing HR systems and helps reduce that manual effort.

Open to a brief look if useful?

Best,
Martin
Martin McDonald
PowerDash HR""",
    },
}

DEFAULT_SETTINGS: Dict[str, Any] = {
    "tz_name": APP_TZ_DEFAULT,
    "campaign": "Scheduler",
    "dry_run": True,
    "from_name": FROM_NAME_DEFAULT,
    "send_window": "Now",
    "max_emails": DEFAULT_MAX_EMAILS,
    "send_delay": DEFAULT_SEND_DELAY_SECONDS,
    "batch_size": DEFAULT_BATCH_SIZE,
    "test_to": "",
    "persist_sent_registry": True,
}


# -----------------------------
# Helpers: safe JSON IO
# -----------------------------
def _safe_read_json(path: str, default: Any) -> Any:
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        return default
    return default


def _safe_write_json(path: str, payload: Any) -> None:
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
    except Exception:
        # Avoid crashing the app on write issues
        pass


# -----------------------------
# Helpers: settings persistence
# -----------------------------
def load_settings() -> Dict[str, Any]:
    saved = _safe_read_json(SETTINGS_FILE, {})
    merged = DEFAULT_SETTINGS.copy()
    if isinstance(saved, dict):
        merged.update(saved)
    return merged


def save_settings(settings: Dict[str, Any]) -> None:
    _safe_write_json(SETTINGS_FILE, settings)


# -----------------------------
# Helpers: templates persistence
# -----------------------------
def load_templates() -> Dict[str, Dict[str, str]]:
    templates = json.loads(json.dumps(DEFAULT_TEMPLATES))  # deep copy
    saved = _safe_read_json(TEMPLATES_FILE, {})
    if isinstance(saved, dict):
        for k in templates.keys():
            if k in saved and isinstance(saved[k], dict):
                templates[k]["subject"] = str(saved[k].get("subject", templates[k]["subject"]))
                templates[k]["body"] = str(saved[k].get("body", templates[k]["body"]))
    return templates


def save_templates(templates: Dict[str, Dict[str, str]]) -> None:
    _safe_write_json(TEMPLATES_FILE, templates)


# -----------------------------
# Helpers: run state persistence
# -----------------------------
def load_run_state() -> Dict[str, Any]:
    state = _safe_read_json(RUN_STATE_FILE, {})
    if not isinstance(state, dict):
        return {}
    return state


def save_run_state(state: Dict[str, Any]) -> None:
    _safe_write_json(RUN_STATE_FILE, state)


def clear_run_state() -> None:
    try:
        if os.path.exists(RUN_STATE_FILE):
            os.remove(RUN_STATE_FILE)
    except Exception:
        pass


# -----------------------------
# Helpers: sent registry (optional persistence)
# -----------------------------
def load_sent_registry() -> Dict[str, Any]:
    reg = _safe_read_json(SENT_REGISTRY_FILE, {"emails": {}, "updated_at": None})
    if not isinstance(reg, dict):
        reg = {"emails": {}, "updated_at": None}
    if "emails" not in reg or not isinstance(reg["emails"], dict):
        reg["emails"] = {}
    return reg


def save_sent_registry(reg: Dict[str, Any]) -> None:
    reg["updated_at"] = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    _safe_write_json(SENT_REGISTRY_FILE, reg)


def mark_sent_in_registry(reg: Dict[str, Any], email: str, campaign: str, ts_iso: str) -> None:
    key = email.strip().lower()
    if not key:
        return
    if key not in reg["emails"] or not isinstance(reg["emails"][key], dict):
        reg["emails"][key] = {}
    reg["emails"][key][campaign] = ts_iso


def already_sent_in_registry(reg: Dict[str, Any], email: str, campaign: str) -> bool:
    key = email.strip().lower()
    if not key:
        return False
    entry = reg["emails"].get(key)
    return isinstance(entry, dict) and campaign in entry


# -----------------------------
# SMTP + sending helpers
# -----------------------------
def build_message(to_email: str, subject: str, body: str, from_name: str) -> MIMEMultipart:
    if not SMTP_USER:
        raise RuntimeError("SMTP_USER not configured.")
    msg = MIMEMultipart()
    msg["From"] = f"{from_name} <{SMTP_USER}>"
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain", "utf-8"))
    return msg


def smtp_connect() -> smtplib.SMTP:
    if not SMTP_USER or not SMTP_PASSWORD:
        raise RuntimeError(
            "SMTP_USER/SMTP_PASSWORD not configured. Set in Streamlit secrets or environment variables."
        )
    server = smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30)
    server.starttls()
    server.login(SMTP_USER, SMTP_PASSWORD)
    return server


def safe_send(server: smtplib.SMTP, msg: MIMEMultipart, retries: int = 3) -> None:
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            server.send_message(msg)
            return
        except Exception as e:
            last_err = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Failed to send after {retries} attempts: {last_err}") from last_err


# -----------------------------
# Scheduling helpers
# -----------------------------
def compute_send_time(send_window: str, tz_name: str) -> datetime:
    tz = ZoneInfo(tz_name)
    now = datetime.now(tz)

    def at_today(h: int) -> datetime:
        return now.replace(hour=h, minute=0, second=0, microsecond=0)

    if send_window == "Now":
        return now
    if send_window == "Today 8am":
        return at_today(8)
    if send_window == "Today 11am":
        return at_today(11)
    if send_window == "Today 2pm":
        return at_today(14)
    if send_window == "Tomorrow 8am":
        return (now + timedelta(days=1)).replace(hour=8, minute=0, second=0, microsecond=0)

    return now


def format_personalized(template: str, row: pd.Series) -> str:
    return template.format(
        first_name=str(row.get("first_name", "") or ""),
        job_title=str(row.get("job_title", "") or ""),
        company=str(row.get("company", "") or ""),
    )


def _do_rerun() -> None:
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="PowerDash AI SDR", layout="centered")
st.title("PowerDash AI SDR – Outbound Email Sender")

settings = load_settings()
templates = load_templates()

# Initialize session state
if "send_index" not in st.session_state:
    st.session_state.send_index = 0
if "sent_emails" not in st.session_state:
    st.session_state.sent_emails = set()
if "run_active" not in st.session_state:
    st.session_state.run_active = False
if "run_log_rows" not in st.session_state:
    st.session_state.run_log_rows = []
if "run_started_at" not in st.session_state:
    st.session_state.run_started_at = None

sent_registry = load_sent_registry()

# -----------------------------
# Setup controls
# -----------------------------
st.subheader("Setup")

campaign = st.selectbox(
    "Campaign",
    ["Scheduler", "Suite"],
    index=["Scheduler", "Suite"].index(settings.get("campaign", "Scheduler")),
)
tz_name = st.text_input("Timezone", value=str(settings.get("tz_name", APP_TZ_DEFAULT)))
send_window = st.selectbox(
    "Send window",
    ["Now", "Today 8am", "Today 11am", "Today 2pm", "Tomorrow 8am"],
    index=["Now", "Today 8am", "Today 11am", "Today 2pm", "Tomorrow 8am"].index(settings.get("send_window", "Now")),
)

colA, colB = st.columns(2)
with colA:
    max_emails = st.number_input(
        "Max emails to process", min_value=1, max_value=500,
        value=int(settings.get("max_emails", DEFAULT_MAX_EMAILS)), step=1
    )
with colB:
    send_delay = st.number_input(
        "Gap between emails (seconds)", min_value=0, max_value=3600,
        value=int(settings.get("send_delay", DEFAULT_SEND_DELAY_SECONDS)), step=5
    )

colC, colD = st.columns(2)
with colC:
    batch_size = st.number_input(
        "Batch size (Cloud-safe)", min_value=1, max_value=25,
        value=int(settings.get("batch_size", DEFAULT_BATCH_SIZE)), step=1,
        help="How many emails to send per Streamlit run before auto-resume."
    )
with colD:
    dry_run = st.checkbox("Dry run (no email is actually sent)", value=bool(settings.get("dry_run", True)))

from_name = st.text_input("From name", value=str(settings.get("from_name", FROM_NAME_DEFAULT)))
test_to = st.text_input(
    "Test recipient override (optional)",
    value=str(settings.get("test_to", "")).strip(),
    help="If set, all emails will be sent to this address instead of the lead email."
)
persist_sent_registry = st.checkbox(
    "Persist 'already sent' registry (recommended)",
    value=bool(settings.get("persist_sent_registry", True))
)

# Save settings whenever they change
save_settings(
    {
        "tz_name": tz_name,
        "campaign": campaign,
        "dry_run": dry_run,
        "from_name": from_name,
        "send_window": send_window,
        "max_emails": int(max_emails),
        "send_delay": int(send_delay),
        "batch_size": int(batch_size),
        "test_to": test_to,
        "persist_sent_registry": persist_sent_registry,
    }
)

# -----------------------------
# Upload leads
# -----------------------------
st.subheader("Upload Apollo CSVs")
uploaded_files = st.file_uploader(
    "Upload one or more Apollo-export CSV files",
    type=["csv"],
    accept_multiple_files=True,
)

def normalize_apollo_df(df: pd.DataFrame) -> pd.DataFrame:
    cols = {c.lower().strip(): c for c in df.columns}

    def pick(*names: str) -> Optional[str]:
        for n in names:
            if n in cols:
                return cols[n]
        return None

    email_col = pick("email", "email address", "work email", "work_email")
    first_col = pick("first name", "firstname", "first_name")
    title_col = pick("title", "job title", "job_title")
    company_col = pick("company", "account", "company name", "company_name")

    out = pd.DataFrame()
    out["email"] = df[email_col] if email_col else ""
    out["first_name"] = df[first_col] if first_col else ""
    out["job_title"] = df[title_col] if title_col else ""
    out["company"] = df[company_col] if company_col else ""

    out["email"] = out["email"].astype(str).str.strip().str.lower()
    out["first_name"] = out["first_name"].astype(str).str.strip()
    out["job_title"] = out["job_title"].astype(str).str.strip()
    out["company"] = out["company"].astype(str).str.strip()

    out = out[out["email"].str.contains("@", na=False)]
    out = out.drop_duplicates(subset=["email"])
    return out.reset_index(drop=True)


leads_df = pd.DataFrame(columns=["email", "first_name", "job_title", "company"])
if uploaded_files:
    dfs = []
    for uf in uploaded_files:
        try:
            d = pd.read_csv(uf)
            dfs.append(normalize_apollo_df(d))
        except Exception as e:
            st.error(f"Could not read {uf.name}: {e}")
    if dfs:
        leads_df = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["email"]).reset_index(drop=True)

st.write(f"Leads loaded: **{len(leads_df)}**")

if len(leads_df) == 0:
    st.stop()

# Selection UI
st.subheader("Select leads")
if "selected_mask" not in st.session_state or len(st.session_state.selected_mask) != len(leads_df):
    st.session_state.selected_mask = [True] * len(leads_df)

display_df = leads_df.copy()
display_df.insert(0, "send", st.session_state.selected_mask)

edited = st.data_editor(
    display_df,
    use_container_width=True,
    hide_index=True,
    column_config={
        "send": st.column_config.CheckboxColumn("Send", help="Tick leads to include in this run"),
    },
    disabled=["email", "first_name", "job_title", "company"],
)

st.session_state.selected_mask = edited["send"].tolist()

selected = leads_df[st.session_state.selected_mask].copy()
selected = selected.head(int(max_emails)).reset_index(drop=True)

st.write(f"Selected for this run (capped): **{len(selected)}**")
if len(selected) == 0:
    st.stop()

# -----------------------------
# Template editor
# -----------------------------
st.subheader("Template")
subject_template = st.text_input("Subject", value=str(templates[campaign]["subject"]))
body_template = st.text_area("Body", value=str(templates[campaign]["body"]), height=220)

colT1, colT2, colT3 = st.columns(3)
with colT1:
    if st.button("Save template"):
        templates[campaign]["subject"] = subject_template
        templates[campaign]["body"] = body_template
        save_templates(templates)
        st.success("Template saved.")
with colT2:
    if st.button("Reset to default"):
        templates[campaign] = json.loads(json.dumps(DEFAULT_TEMPLATES[campaign]))
        save_templates(templates)
        st.success("Template reset.")
with colT3:
    if st.button("Generate suggested template with AI"):
        if not OPENAI_API_KEY or OpenAI is None:
            st.error("OPENAI_API_KEY not configured (or OpenAI SDK missing).")
        else:
            client = OpenAI(api_key=OPENAI_API_KEY)
            prompt = (
                f"Write a concise cold outbound email template for campaign '{campaign}'. "
                "Return JSON with keys 'subject' and 'body'. "
                "Use placeholders {first_name}, {job_title}, {company}. "
                "Keep it short, founder tone, non-pushy."
            )
            try:
                resp = client.chat.completions.create(
                    model=OPENAI_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.6,
                )
                txt = resp.choices[0].message.content or ""
                try:
                    suggested = json.loads(txt)
                except Exception:
                    suggested = {"subject": f"{campaign} idea", "body": txt.strip()}

                if "subject" in suggested and "body" in suggested:
                    st.session_state["_ai_subject"] = str(suggested["subject"])
                    st.session_state["_ai_body"] = str(suggested["body"])
                    st.success("Suggestion generated—review and edit, then click Save template if you like.")
            except Exception as e:
                st.error(f"AI suggestion failed: {e}")

if "_ai_subject" in st.session_state:
    subject_template = st.session_state["_ai_subject"]
    body_template = st.session_state["_ai_body"]

# Preview
st.subheader("Preview (first 3)")
for i in range(min(3, len(selected))):
    row = selected.iloc[i]
    subj = format_personalized(subject_template, row)
    body = format_personalized(body_template, row)
    st.markdown(f"**To:** {row['email']}  \\n**Subject:** {subj}")
    st.text(body)
    st.divider()

# -----------------------------
# Send controls
# -----------------------------
st.subheader("Send")
confirm = st.checkbox("I understand this will send email (unless Dry run is on).", value=False)

colR1, colR2, colR3 = st.columns(3)
with colR1:
    resume_run = st.button("Resume run")
with colR2:
    reset_run = st.button("Reset run")
with colR3:
    send_selected = st.button("Send selected")

if reset_run:
    st.session_state.send_index = 0
    st.session_state.sent_emails = set()
    st.session_state.run_active = False
    st.session_state.run_log_rows = []
    st.session_state.run_started_at = None
    clear_run_state()
    st.success("Run state reset.")

# Restore run state if present
prev_state = load_run_state()
if prev_state.get("run_active") and prev_state.get("campaign") == campaign:
    if st.session_state.send_index == 0 and prev_state.get("send_index", 0) > 0:
        st.session_state.send_index = int(prev_state.get("send_index", 0))
    if isinstance(prev_state.get("sent_emails"), list) and len(st.session_state.sent_emails) == 0:
        st.session_state.sent_emails = set(prev_state.get("sent_emails", []))
    if isinstance(prev_state.get("run_log_rows"), list) and len(st.session_state.run_log_rows) == 0:
        st.session_state.run_log_rows = prev_state.get("run_log_rows", [])
    st.session_state.run_active = True

already_sent_session = selected["email"].str.lower().isin({e for e in st.session_state.sent_emails})
already_sent_persist = (
    selected["email"].apply(lambda x: already_sent_in_registry(sent_registry, str(x), campaign))
    if persist_sent_registry
    else pd.Series([False] * len(selected))
)
already_sent_any = already_sent_session | already_sent_persist

if already_sent_any.any():
    st.warning(f"{int(already_sent_any.sum())} selected lead(s) are already marked as sent and will be skipped.")

if resume_run:
    if st.session_state.send_index >= len(selected):
        st.info("Nothing to resume—run is already complete for the current selection cap.")
    else:
        st.session_state.run_active = True
        _do_rerun()

if send_selected:
    if not confirm:
        st.warning("Please tick the confirmation checkbox before sending.")
        st.stop()

    st.session_state.run_active = True
    if not st.session_state.run_started_at:
        st.session_state.run_started_at = datetime.now(ZoneInfo(tz_name)).isoformat(timespec="seconds")

    if st.session_state.send_index >= len(selected):
        st.session_state.send_index = 0

    save_run_state(
        {
            "run_active": True,
            "campaign": campaign,
            "tz_name": tz_name,
            "send_window": send_window,
            "send_index": int(st.session_state.send_index),
            "sent_emails": sorted(list(st.session_state.sent_emails)),
            "run_log_rows": st.session_state.run_log_rows,
            "run_started_at": st.session_state.run_started_at,
        }
    )
    _do_rerun()

# -----------------------------
# Runner: batch send (auto-resume)
# -----------------------------
if st.session_state.run_active:
    target_time = compute_send_time(send_window, tz_name)
    now_tz = datetime.now(ZoneInfo(tz_name))
    wait_seconds = max(0, (target_time - now_tz).total_seconds())

    if wait_seconds > 0:
        if wait_seconds > 120:
            st.info(
                f"Scheduled for {target_time.strftime('%Y-%m-%d %H:%M %Z')} "
                f"(in ~{int(wait_seconds // 60)} min). Keep this tab open."
            )
            time.sleep(10)
            _do_rerun()
        else:
            st.info(f"Waiting until {target_time.strftime('%Y-%m-%d %H:%M %Z')} to send…")
            countdown = st.empty()
            remaining = int(wait_seconds)
            while remaining > 0:
                countdown.write(f"Sending starts in {remaining} seconds…")
                time.sleep(1)
                remaining -= 1
            countdown.empty()

    start_i = int(st.session_state.send_index)
    end_i = min(start_i + int(batch_size), len(selected))

    progress = st.progress(0.0)
    status = st.empty()

    server = None
    try:
        if not dry_run:
            server = smtp_connect()

        for i in range(start_i, end_i):
            row = selected.iloc[i]
            to_email = test_to.strip().lower() if test_to.strip() else str(row["email"]).strip().lower()
            lead_email = str(row["email"]).strip().lower()

            if lead_email in st.session_state.sent_emails:
                st.session_state.send_index = i + 1
                continue
            if persist_sent_registry and already_sent_in_registry(sent_registry, lead_email, campaign):
                st.session_state.sent_emails.add(lead_email)
                st.session_state.send_index = i + 1
                continue

            subj = format_personalized(subject_template, row)
            body = format_personalized(body_template, row)
            ts = datetime.now(ZoneInfo(tz_name)).isoformat(timespec="seconds")

            result = "DRY_RUN" if dry_run else "SENT"
            error = ""

            try:
                if not dry_run:
                    msg = build_message(to_email, subj, body, from_name=from_name)
                    safe_send(server, msg, retries=3)  # type: ignore

                st.session_state.sent_emails.add(lead_email)
                if persist_sent_registry:
                    mark_sent_in_registry(sent_registry, lead_email, campaign, ts)
                    save_sent_registry(sent_registry)

                st.session_state.send_index = i + 1

                if int(send_delay) > 0:
                    time.sleep(int(send_delay))

            except Exception as e:
                result = "ERROR"
                error = str(e)
                st.session_state.send_index = i + 1

            st.session_state.run_log_rows.append(
                {
                    "timestamp": ts,
                    "campaign": campaign,
                    "to_email": to_email,
                    "lead_email": lead_email,
                    "first_name": str(row.get("first_name", "")),
                    "job_title": str(row.get("job_title", "")),
                    "company": str(row.get("company", "")),
                    "subject": subj,
                    "body": body,
                    "result": result,
                    "error": error,
                }
            )

            overall_done = st.session_state.send_index
            progress.progress(min(1.0, overall_done / max(1, len(selected))))
            status.write(f"Processed {overall_done}/{len(selected)} — last: {result}")

            save_run_state(
                {
                    "run_active": True,
                    "campaign": campaign,
                    "tz_name": tz_name,
                    "send_window": send_window,
                    "send_index": int(st.session_state.send_index),
                    "sent_emails": sorted(list(st.session_state.sent_emails)),
                    "run_log_rows": st.session_state.run_log_rows,
                    "run_started_at": st.session_state.run_started_at,
                }
            )

    finally:
        try:
            if server is not None:
                server.quit()
        except Exception:
            pass

    progress.empty()
    status.empty()

    if st.session_state.send_index < len(selected):
        st.info("Batch complete — continuing automatically…")
        time.sleep(1)
        _do_rerun()
    else:
        st.session_state.run_active = False
        save_run_state(
            {
                "run_active": False,
                "campaign": campaign,
                "send_index": int(st.session_state.send_index),
                "sent_emails": sorted(list(st.session_state.sent_emails)),
                "run_log_rows": st.session_state.run_log_rows,
                "run_started_at": st.session_state.run_started_at,
                "completed_at": datetime.now(ZoneInfo(tz_name)).isoformat(timespec="seconds"),
            }
        )
        st.success(f"Completed. Result: {'DRY RUN' if dry_run else 'LIVE SEND'}")

# -----------------------------
# Run log (always visible)
# -----------------------------
st.subheader("Run log")
log_df = pd.DataFrame(st.session_state.run_log_rows)

if len(log_df) == 0:
    st.write("No run activity yet.")
else:
    st.dataframe(
        log_df[["timestamp", "campaign", "to_email", "company", "job_title", "result", "error"]],
        use_container_width=True,
    )
    csv_bytes = log_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download run log (CSV)",
        data=csv_bytes,
        file_name=f"powerdash_ai_sdr_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )
