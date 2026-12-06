"""Current news search & summary (Streamlit + Tavily + Google Gemini).

Run with:  python -m streamlit run app.py

Retrieved facts come only from Tavily search results and always cite them.
The model's own interpretation is generated separately and labelled as such.
"""
import json
import os
from datetime import date, timedelta
from urllib.parse import urlparse

import requests
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel
from tavily import TavilyClient
from tavily import errors as tavily_errors

load_dotenv(override=True)

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest")

# ---- Limits (requirement 6) ----
MAX_SEARCHES_PER_SESSION = int(os.getenv("MAX_SEARCHES_PER_SESSION", "5"))
MAX_RESULTS_LIMIT = 10          # upper bound for the results slider
SNIPPET_CHARS = 1200            # text per result sent to the model
MAX_TOPIC_CHARS = 200

TIME_PERIODS = {
    "Past 24 hours": "day",
    "Past week": "week",
    "Past month": "month",
    "Past year": "year",
    "Custom date range": "custom",
}


# ---------- Structured output from the model ----------

class Fact(BaseModel):
    statement: str
    sources: list[int]


class Summary(BaseModel):
    facts: list[Fact]
    interpretation: str


PROMPT = """You are a careful news analyst. Today is {today}.
The user asked about: "{topic}" ({period}).

Below are numbered search results. Produce JSON with two separate parts:

1. "facts": 3-8 of the most important findings. Each statement must be directly
   supported by the search results, written plainly with no opinion, and list the
   numbers of the results that support it in "sources". Do NOT add anything that
   is not in the results, even if you know it.
2. "interpretation": 1-2 short paragraphs of your own analysis: what the findings
   suggest, why they matter, open questions. Do not present new facts here, and
   do not include citation numbers.

If the results disagree with each other, say so in a fact and cite both sides.

Search results:
{results}
"""


class AppError(Exception):
    """An error message that is safe and helpful to show the user."""


# ---------- Search (Tavily) ----------

def search_news(topic, period_key, start, end, max_results):
    client = TavilyClient(api_key=TAVILY_API_KEY)
    params = dict(topic="news", max_results=max_results, search_depth="basic", timeout=30)
    if period_key == "custom":
        params.update(start_date=start.isoformat(), end_date=end.isoformat())
    else:
        params["time_range"] = period_key
    try:
        response = client.search(topic, **params)
    except tavily_errors.InvalidAPIKeyError:
        raise AppError("Tavily rejected the API key. Check TAVILY_API_KEY in the .env file.")
    except tavily_errors.UsageLimitExceededError:
        raise AppError("Your Tavily monthly credit limit is used up. It resets next month.")
    except tavily_errors.ForbiddenError:
        raise AppError("Tavily refused the request (403). Check that your key is active.")
    except tavily_errors.BadRequestError as e:
        raise AppError(f"Tavily rejected the search: {e}")
    except (tavily_errors.TimeoutError, requests.Timeout):
        raise AppError("The search timed out. Check your connection and try again.")
    except requests.ConnectionError:
        raise AppError("Network error: could not reach Tavily. Check your internet connection.")
    except requests.RequestException as e:
        raise AppError(f"Network problem while searching: {type(e).__name__}")

    results = []
    for r in (response or {}).get("results", [])[:max_results]:
        if r.get("url") and (r.get("content") or r.get("title")):
            results.append({
                "title": r.get("title") or r["url"],
                "url": r["url"],
                "content": (r.get("content") or "").strip(),
                "date": r.get("published_date") or "",
            })
    return results


# ---------- Summary (Gemini) ----------

def summarize(topic, period_label, results):
    if not GEMINI_API_KEY:
        raise AppError("GEMINI_API_KEY is missing, so no summary was made. The sources are shown below.")
    numbered = "\n\n".join(
        f"[{i}] {r['title']}\nURL: {r['url']}\nDate: {r['date'] or 'unknown'}\n{r['content'][:SNIPPET_CHARS]}"
        for i, r in enumerate(results, start=1)
    )
    prompt = PROMPT.format(today=date.today().isoformat(), topic=topic,
                           period=period_label.lower(), results=numbered)
    client = genai.Client(api_key=GEMINI_API_KEY,
                          http_options=types.HttpOptions(timeout=90_000))
    try:
        resp = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=Summary,
                temperature=0.2,
            ),
        )
    except genai_errors.ClientError as e:
        if e.code == 429:
            raise AppError("Gemini rate limit reached. Wait a minute and try again.")
        if e.code in (400, 401, 403) and "key" in str(e.message).lower():
            raise AppError("Gemini rejected the API key. Check GEMINI_API_KEY in the .env file.")
        if e.code == 404:
            raise AppError(f"Gemini model {GEMINI_MODEL!r} was not found. Check GEMINI_MODEL in .env.")
        raise AppError(f"Gemini rejected the request ({e.code}): {e.message}")
    except genai_errors.ServerError as e:
        raise AppError(f"Gemini is busy or unavailable ({e.code}). Try again shortly.")
    except Exception as e:
        raise AppError(f"Could not reach Gemini: {type(e).__name__}")

    summary = resp.parsed
    if summary is None:
        try:
            summary = Summary.model_validate(json.loads(resp.text or ""))
        except Exception:
            raise AppError("Gemini returned an answer in an unexpected format. Try again.")

    # Keep only citations that point at real results; drop facts with none left.
    valid = set(range(1, len(results) + 1))
    checked = []
    for f in summary.facts:
        cites = sorted({n for n in f.sources if n in valid})
        if cites and f.statement.strip():
            checked.append(Fact(statement=f.statement.strip(), sources=cites))
    dropped = len(summary.facts) - len(checked)
    return Summary(facts=checked, interpretation=summary.interpretation.strip()), dropped


# ---------- Page ----------

st.set_page_config(page_title="News Search & Summary", page_icon="📰", layout="centered")
st.title("📰 Current News Search & Summary")
st.caption(f"Search: Tavily (news) · Summary: Google Gemini (`{GEMINI_MODEL}`)")

state = st.session_state
state.setdefault("searches_used", 0)
state.setdefault("result", None)

if not TAVILY_API_KEY:
    st.error("TAVILY_API_KEY is missing. Copy .env.example to .env, add your keys, and restart.")
if not GEMINI_API_KEY:
    st.warning("GEMINI_API_KEY is missing: searches will work but summaries will be skipped.")

remaining = MAX_SEARCHES_PER_SESSION - state.searches_used
limit_reached = remaining <= 0

period_label = st.selectbox("Time period", list(TIME_PERIODS))
period_key = TIME_PERIODS[period_label]

with st.form("search"):
    topic = st.text_input("Topic", max_chars=MAX_TOPIC_CHARS,
                          placeholder="e.g. electric vehicle battery recycling")
    start = end = None
    if period_key == "custom":
        c1, c2 = st.columns(2)
        start = c1.date_input("From", date.today() - timedelta(days=7), max_value=date.today())
        end = c2.date_input("To", date.today(), max_value=date.today())
    max_results = st.slider("Number of results", 3, MAX_RESULTS_LIMIT, 5,
                            help=f"Capped at {MAX_RESULTS_LIMIT} to limit API usage.")
    submitted = st.form_submit_button(
        "Search & summarize", type="primary",
        disabled=limit_reached or not TAVILY_API_KEY,
    )

st.caption(f"Searches used this session: {state.searches_used} / {MAX_SEARCHES_PER_SESSION}")
if limit_reached:
    st.warning("You've reached the search limit for this session. Refresh the page to start a new session.")

if submitted:
    topic = topic.strip()
    if not topic:
        st.warning("Please enter a topic.")
    elif period_key == "custom" and start > end:
        st.warning("The start date must be on or before the end date.")
    else:
        state.searches_used += 1  # count every attempt that reaches the API
        state.result = None
        results, search_error = None, None
        try:
            with st.spinner("Searching the news…"):
                results = search_news(topic, period_key, start, end, max_results)
        except AppError as e:
            search_error = str(e)
        except Exception as e:  # never crash the page
            search_error = f"Unexpected error while searching: {type(e).__name__}: {e}"

        if search_error:
            state.result = {"topic": topic, "period": period_label, "search_error": search_error}
        else:
            if not results:
                state.result = {"topic": topic, "period": period_label, "results": [],
                                "summary": None, "error": None, "dropped": 0}
            else:
                summary, error, dropped = None, None, 0
                try:
                    with st.spinner("Summarizing the findings…"):
                        summary, dropped = summarize(topic, period_label, results)
                except AppError as e:
                    error = str(e)
                except Exception as e:
                    error = f"Unexpected error while summarizing: {type(e).__name__}"
                state.result = {"topic": topic, "period": period_label, "results": results,
                                "summary": summary, "error": error, "dropped": dropped}
        st.rerun()  # refresh the counter and button state

# ---------- Results ----------

res = state.result
if res:
    st.divider()
    st.subheader(f"“{res['topic']}” · {res['period']}")
    results = res.get("results", [])

    if res.get("search_error"):
        st.error(res["search_error"])
    elif not results:
        st.info("No news articles were found for this topic and time period. "
                "Try a broader topic, different keywords, or a longer time period.")
    else:
        if res["error"]:
            st.error(res["error"])
        summary = res["summary"]

        if summary:
            with st.container(border=True):
                st.markdown("### 📰 Retrieved facts")
                st.caption("Taken only from the search results below. Each fact cites its sources.")
                if summary.facts:
                    for f in summary.facts:
                        cites = " ".join(f"[[{n}]]({results[n - 1]['url']})" for n in f.sources)
                        st.markdown(f"- {f.statement} {cites}")
                else:
                    st.write("The model could not extract any facts supported by the sources.")
                if res["dropped"]:
                    st.caption(f"{res['dropped']} statement(s) were removed because they "
                               "did not cite a valid source.")

            with st.container(border=True):
                st.markdown("### 🤖 AI interpretation")
                st.caption("⚠️ Model-generated analysis. NOT stated in the sources; treat as opinion.")
                st.markdown(summary.interpretation or "_No interpretation was produced._")

        st.markdown("### 🔗 Sources")
        for i, r in enumerate(results, start=1):
            site = urlparse(r["url"]).netloc.removeprefix("www.")
            when = f" · {r['date'][:16]}" if r["date"] else ""
            st.markdown(f"**[{i}]** [{r['title']}]({r['url']})  \n"
                        f"<small>{site}{when}</small>", unsafe_allow_html=True)
            with st.expander("Retrieved text"):
                st.write(r["content"] or "_No text returned._")
