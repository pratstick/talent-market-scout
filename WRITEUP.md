# Talent Market Scout: write-up

## Architecture

The main design choice is that **the model makes judgements and code does the arithmetic**. Gemini decides whether a request is clear, plans and runs searches, judges borderline titles, reads skills out of ads, and writes the wording. Python computes every count, median, confidence tag and outlook. Each insight stores the ids of the postings behind it, and a draft containing a number that is not in the computed facts is rejected, retried once, then replaced with plain text from the facts.

The graph has twelve nodes. Every routing decision is a function that reads state, not something hidden inside a prompt. The main ones are:

- **Clear enough?** Ask the user, or go on to planning.
- **Enough postings?** Below 30 relevant ads, widen and search again, at most twice: first adjacent titles and older ads, then a larger area. Place changes last so that pay stays local for as long as possible.

Inside the search, the model calls the jobs API as a bound tool and chooses titles and pages. A code step then reads any unread pages for the exact role.

State is typed. Postings, relevance verdicts and skills are dictionaries keyed by posting id with a merge reducer, so duplicate fetches collapse and parallel batches, sent with `Send`, combine safely.

## Human-in-the-loop

The agent pauses before it spends any search quota. `assess_clarity` writes one to three questions, and `ask_user` does nothing but call `interrupt()`. They are separate because LangGraph re-runs an interrupted node from its first line on resume; combined, the model would be called again and could change the questions after the user had answered them.

`Command(resume=answers)` continues on the same thread through the checkpointer. Locally that is `MemorySaver`. On Vercel, the request carrying the answers may reach a different server from the one that asked, so paused runs are saved in Postgres and found by thread id. Answers then go back through `assess_clarity`, so a vague reply gets a follow-up. After two rounds the agent picks the likeliest reading and lists its assumptions in the brief.

## Failure modes

- **Pay rests on few ads.** Only 7 of 60 Texas ads disclosed pay. In three repeat runs the median was $166,250 twice and $139,389 once, because the model skipped one title variant and lost a salary. The brief marks it Low confidence, but a hurried reader could still over-trust it.
- **Coverage is partial.** I use only employers' own career sites, because job boards such as LinkedIn restrict automated collection. Large, formal employers are probably over-represented.
- **The outlook is a proxy.** Ads measure demand, not supply, and my thresholds ignore the size of the place: 15 employers means more in a small town than in Texas.
- **The number check has a gap.** It catches invented figures, but not a real figure used in a misleading sentence. An early draft advised applicants instead of the employer; I fixed that in the prompt, which is weaker than a rule.
- **Borderline titles vary.** An early version kept 55 ads in one run and 38 in the next from the same 65. Titles containing the exact role are now accepted by rule, but the model still judges the rest.

## What's next

1. An evaluation set of hand-labelled postings, to measure relevance and skill extraction instead of spot-checking them.
2. Talent supply data, such as workforce statistics by occupation and area, so that the outlook reflects candidates as well as ads.
3. A salary benchmark, clearly labelled as an estimate, for markets like Bangalore where ads hide pay.
4. User accounts with a run limit each, in place of the web page's single shared access code.
