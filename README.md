# Current News Search & Summary (Assignment #15)

A Streamlit app that searches recent news on a topic with **Tavily**, summarizes the important findings with **Google Gemini**, and shows the sources. Retrieved facts and the model's own interpretation are kept strictly separate.

## Setup

1. Get a free Tavily key at https://app.tavily.com (1,000 free credits per month, no card).
2. Use your Gemini key from Google AI Studio.
3. Install and configure:

```bash
python -m pip install -r requirements.txt
copy .env.example .env      # macOS/Linux: cp .env.example .env
```

4. Put both keys in `.env` and save.

## Run

```bash
python -m streamlit run app.py
```

## How it meets the requirements

| # | Requirement | Implementation |
|---|---|---|
| 1 | Topic and time period | Topic text box; time period of past 24 hours, week, month, year, or a custom date range |
| 2 | Searches current information | Tavily Search API with `topic="news"` and `time_range` / `start_date`–`end_date` |
| 3 | Summarizes findings | Gemini receives only the numbered search results and returns structured JSON (`facts` + `interpretation`) |
| 4 | Shows sources | Numbered, clickable source list with site and date; each source's retrieved text is viewable in an expander |
| 5 | Zero results and network errors | No results → a clear message and no model call. Network failures, timeouts, bad keys, used-up credits, Gemini rate limits or outages → readable error messages. If only the summary fails, the sources are still shown. |
| 6 | Limits searches and results | Max **5 searches per session** (`MAX_SEARCHES_PER_SESSION`), visible counter, button disabled at the limit; results capped at **10**; each result's text is trimmed before being sent to the model |

## Facts vs. interpretation

The answer is shown in three clearly labelled boxes:

- **📰 Retrieved facts:** statements taken only from the search results, each with clickable citations such as [1] and [3]. The code checks every citation against the real results, and any statement without a valid source is removed (the app says how many).
- **🤖 AI interpretation:** the model's own analysis, marked "Model-generated analysis. NOT stated in the sources".
- **🔗 Sources:** the raw retrieved results, so every fact can be checked.

The prompt forbids adding outside knowledge to the facts, and the model is forced to return the two parts as separate JSON fields, so they can't blend together.

## Testing the error handling

- Search for nonsense such as `xqzv lorem 8812 bananaphone` → "No news articles were found".
- Use a wrong Tavily key → "Tavily rejected the API key".
- Turn off Wi-Fi and search → "Network error: could not reach Tavily".
- Search 5 times → the limit warning appears and the button is disabled.
