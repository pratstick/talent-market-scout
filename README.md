# Talent Market Scout

An AI agent that turns a hiring request, such as "Data Analyst, Bangalore", into a short market brief: how many jobs are open, what they pay, which skills employers ask for, and how hard the role will be to fill. If the request is unclear, it stops and asks before searching.

Built with LangGraph, LangChain and Gemini. Every figure in a brief is computed in code from real job ads, and the JSON version lists the ads behind each one.

See [WRITEUP.md](WRITEUP.md) for the design reasoning and [samples/](samples/) for two real runs.

## Setup

You need Python 3.11 or later, a [Gemini API key](https://aistudio.google.com/apikey) and a [JobsPipe](https://jobspipe.dev/) key. [Adzuna](https://developer.adzuna.com/) keys are optional: if present, Adzuna takes over when JobsPipe fails or runs out of credits.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Then add your keys to `.env`. Git ignores that file.

## Run

```
scout "Data Analyst" "Bangalore"
scout "Engineer" "Texas"
```

The first request is clear and goes straight through. The second pauses to ask which kind of engineer, and whether you mean the whole state. A run usually takes one to two minutes.

The brief is printed and saved in `runs/<role>-<location>/` as `brief.json` and `brief.md`.

To use the web page instead, run `scout-web` and open http://localhost:8000. No database or access code is needed on your own machine.

Command line options:

| Option | Effect |
|---|---|
| `--seniority "Senior"` | Keep only ads at that level |
| `--work-mode remote` | Passed to the model; the job search itself cannot filter on it |
| `--currency INR` | Pay is not converted: the brief notes if ads use another currency |
| `--out FOLDER` | Save the brief somewhere else |

**Cost.** JobsPipe charges one credit per job and gives 1,000 free. A run makes at most 12 requests of 25 jobs, so at most 300 credits. Change the limit with `SCOUT_MAX_API_CALLS` in `.env`. Searches are cached in `.cache/` for 24 hours; delete that folder to force fresh data.

## Deploy to Vercel

The free Hobby plan is enough: a run takes one to two minutes and the limit is five.

1. Push this repository to GitHub and import it at [vercel.com/new](https://vercel.com/new). `app.py` and `vercel.json` hold the settings it needs.
2. Create a free Postgres database, for example Neon from the project's Storage tab. Vercel may send each request to a different server, so a paused run has to be saved somewhere they all can read.
3. Add these environment variables in the project settings, then redeploy:

| Variable | Value |
|---|---|
| `GOOGLE_API_KEY` | Your Gemini key |
| `JOBSPIPE_API_KEY` | Your JobsPipe key |
| `DATABASE_URL` | The Postgres connection string. The database integration may add it for you |
| `SCOUT_ACCESS_CODE` | A code of your choice. Visitors must enter it, so strangers cannot spend your credits |

The tables are created on the first run. The app refuses to start runs on Vercel if the last two are missing.

## Test

```
pytest
```

The tests use a fake model and a fake jobs server, so they need no keys and cost nothing. Set `TEST_DATABASE_URL` to run the web tests against a real Postgres database.

## How it works

```mermaid
flowchart TD
    S([Request]) --> intake --> assess_clarity
    assess_clarity -- unclear --> ask_user[ask_user: pause]
    ask_user -- answers --> assess_clarity
    assess_clarity -- clear --> plan_search
    assess_clarity -- no supported country --> X([Stop with a reason])
    plan_search --> search_agent
    search_agent -- tool calls --> run_searches
    run_searches -- more to fetch --> search_agent
    search_agent -- done --> finish_pages
    run_searches -- target or limit reached --> finish_pages
    finish_pages --> filter_postings
    filter_postings -- fewer than 30, at most twice --> broaden_search --> search_agent
    filter_postings -- every search failed --> X
    filter_postings -- enough, or retries used --> analyse_batch[analyse_batch: parallel, 20 ads each]
    analyse_batch --> aggregate --> write_brief --> E([Brief: JSON and Markdown])
```

| File | Contents |
|---|---|
| `graph.py` | Nodes and edges |
| `state.py` | The typed state, with a comment on each group of fields |
| `nodes.py` | What each node does, and the routing functions |
| `analysis.py` | All the arithmetic: pay, skills, confidence, outlook. No model calls |
| `brief.py` | Checks the model's wording against the figures, then builds the brief |
| `models.py` | Pydantic schemas for model output, postings and the brief |
| `prompts.py` | Every prompt |
| `tools.py` | The jobs search as a LangChain tool |
| `jobs_api.py`, `jobspipe.py`, `adzuna.py` | Job sources: call cap, pacing, retries, cache, automatic backup |
| `llm.py` | Gemini calls, with retries and a fallback model |
| `runner.py` | Runs the graph up to its next pause or end; used by both front ends |
| `cli.py`, `web.py`, `static/index.html` | The command line; the web API; the web page |
| `config.py` | Settings and limits |

## How ratings are set

**Confidence** depends on how many postings support a finding. About 50 postings put a 50% share within roughly 14 points either way; 20 postings, within 22.

| Tag | Rule |
|---|---|
| High | 50 or more postings, at least half of the relevant ads carry the evidence, pay figures agree reasonably well, and the area was not widened |
| Medium | 20 or more postings |
| Low | Fewer than 20 |

**Hiring outlook** uses the first rule that applies:

| Outlook | Rule |
|---|---|
| Hard to fill | Fewer than 30 relevant ads even after widening, or 300 or more open ads for the role |
| Competitive | 15 or more employers advertising. Also the cautious default if searches failed before 30 relevant ads were read; the brief says so |
| Favourable | Fewer than 15 employers |

**Pay** uses the midpoint of each disclosed range, converted to a yearly figure. Estimated salaries, ranges wider than five to one, and other currencies are left out. A salary band needs at least five usable salaries.

## Known limitations

- **Counts are not the whole market.** JobsPipe is limited to employers' own career sites, because LinkedIn and Indeed restrict automated collection. The same search across all its sources returned about 8 times as many Bangalore ads.
- **Pay is often thin.** Few ads disclose it, and none did in the Bangalore sample. With only a handful of salaries, one ad can move the median.
- **Repeat runs can differ slightly.** The exact role is always searched in full, but the model chooses the extra title variants.
- **The outlook is a proxy.** Job ads show how many employers are hiring, not how many candidates exist. Its thresholds do not adjust for the size of the place.
- **19 countries are supported**, listed in `models.py`.
- **Paused runs are only saved if `DATABASE_URL` is set.** Otherwise they live in memory and closing the program loses them. Saved runs are never cleaned up.
- **The web page has one shared access code**, not user accounts, and no limit on how many runs a person with the code can start.
- **Adzuna links contain your Adzuna app ID** (not the secret key). Check before publishing a brief that used it.

Job data: JobsPipe, or The Adzuna API when it is used as the backup.
