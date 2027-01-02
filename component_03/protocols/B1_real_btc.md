# Protocol B1: documented false news on real BTC, and the minutes of official news
**Written 2027-01-02, before any score around these four moments and before any news minute was looked at.** Wanted by the author for the viva: evidence on real BTC. Nothing here changes the released system, and nothing is repaired because of the result. Settings: `configs/real_btc.yaml`. Code: `src/c03/validate/real_btc.py`.
Known before: what the press wrote about the price on these days. Two of them (16 October 2023, 9 January 2024) were picked as illustrations on 2026-12-26 (protocol S4), before any fused score existed; they were never scored, because the released models were trained with them. 7 April 2025 lies in CAL: its scores exist and were counted in totals, nobody looked at that hour.

## A. False news about a fact that moves BTC
Four documented moments. A window runs from the first public false report with a known minute to **15 minutes after the first public correction**.
| Case | False report, UTC | First correction, UTC | What is proven | Split |
|---|---|---|---|---|
| **SEC** | 2024-01-09 21:11, the hacked account @SECGov says that Bitcoin ETFs are approved ([SEC](https://www.sec.gov/news/statement/gensler-x-account), 4:11 pm ET) | 21:26, the chair on his own account (4:26 pm ET) | a crime: one man sentenced to 14 months ([US Department of Justice](https://www.justice.gov/opa/pr/alabama-man-sentenced-14-months-connection-securities-and-exchange-commission-x-hack-spiked)) | TRAIN |
| ETF report | 2023-10-16 13:24, a news site says that BlackRock's Bitcoin ETF is approved ([its own account of the minutes](https://cointelegraph.com/news/clarification-sharing-false-spot-bitcoin-etf-news)) | 13:54, the post is changed to "unconfirmed" | false; an error, no intent found | TRAIN |
| Pentagon picture | 2023-05-22 14:06, a large market account spreads a made-up picture of an explosion ([Business Insider](https://uk.news.yahoo.com/apparently-ai-generated-hoax-explosion-150451273.html)) | 14:27, the fire department ([NBC News](https://www.nbcnews.com/tech/misinformation/fake-picture-explosion-pentagon-spooks-twitter-rcna85659)) | false; nobody was charged as far as we know | TRAIN |
| Tariff pause | 2025-04-07 14:11, an account says that US tariffs are paused for 90 days ([PolitiFact](https://www.politifact.com/factchecks/2025/apr/08/tweets/trump-hassett-tariff-pause-stock-market-rally-x/)) | 14:33, the White House calls it "fake news" | false; no intent found. The markets began to rise at 14:09, before the first known post | CAL |

**Only the SEC case is a crime.** The other three are false news whose minute is documented. The conviction in the SEC case is for **conspiracy to commit aggravated identity theft and access device fraud, not for market manipulation**, and the department names nobody who traded on it. It says that BTC rose by more than $1,000 and fell by more than $2,000 after the correction.
Spreading false information that gives wrong signals about a price is a form of market manipulation in EU law ([Regulation 596/2014, Article 12](https://www.legislation.gov.uk/eur/2014/596/article/12); for crypto [MiCA, Article 91](https://www.esma.europa.eu/publications-and-data/interactive-single-rulebook/mica/article-91-prohibition-market-manipulation)). So the text says "a proven false announcement, made by criminals, that moved BTC", never "a proven manipulation conviction about BTC".
None of our patterns F1 to F10 is made after false news.

**Models that never saw the days.** For the three TRAIN days the chosen score (SEQ4AG) is trained again as if time had stood still: first with data up to 30 April 2023, then the monthly refresh of protocol M4 from May 2023 to January 2024. For every month only minutes and planted days **before its first day** are used.
Same settings, seeds and detectors as the released version; tail ranks and fusion as in protocol M7. DESIGN CHOICE: the older training data grows month by month; in the released system it ends with TRAIN. The copies lie in their own folder and can never become a released version. Trained once. No second training, whatever comes out.
For 7 April 2025 the stored scores are used; their models ended on 31 March 2025.
What still comes from later data: the design of the system, chosen on DEV (July 2024 to March 2025); the ALERT level, set on CAL (April to September 2025, so the tariff day was among 183 days that set it); and the line that says which hours are the most volatile 1%, taken from all of TRAIN. So this is not "the system would have caught it then", it is "models that never saw the day".

An ALERT **counts if it starts inside the window**: released level (p at most 0.0034 against the coin's own past 7 days), BTCUSDT. An ALERT that began earlier and goes on does not count; WATCH and near misses do not count.
**Chance** of a case: in how many windows of the same length on the other days of that month (from its 2nd day) does an ALERT start? Real news stays in.

| ID | Statement | Pass |
|---|---|---|
| H-B1 | the SEC case gets an ALERT | yes or no; one case, no recall |
| H-B2 | the four cases get more ALERTs than chance | probability of at least as many by chance, from the four chances, below 0.05 |

Shown without a verdict: ETH; the same question for the size of the price move alone, with the same level against its own past week; minute of the first ALERT and the smallest p-value; for the three TRAIN days which signals mattered (protocol E1) and the name that the system gives (protocol N1, its training cut in the same way). The system has no name for false news; any name can only be "looks like".

**Impact and recovery** (contribution 2, protocol R1, unchanged), BTC: for the fixed window, which does not depend on our score, and for the ALERT if there is one. Peak against the usual, minutes back to usual, and the same for up to 5 quiet moments of that month at the same hour.

## B. Counter-test: official news that is not manipulation
US inflation ([BLS](https://www.bls.gov/bls/news-release/cpi.htm), 8:30 ET) and the interest rate statements of the US central bank ([FOMC](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm), 14:00 ET), all of July 2024 to November 2026: 28 and 19 moments. The inflation report for October 2025 was never published.
BTC and ETH, stored scores of models that had not seen these days (DEV, CAL and TEST; the system was chosen on DEV and CAL, TEST had its one official opening before). Windows of 31 minutes, as long as the SEC case, and the same rule: an ALERT starts.
Chance: the same clock time 7 and 14 days before and after, if there is no listed news then. Interval: bootstrap over the dates.
**No pass or fail.** The system was built to say "unusual and similar to manipulation", not to know the reason. The wording is fixed now:
- If an ALERT starts at the news clearly more often than by chance (95% interval of the difference above 0), the text says: *"official news raises alerts too; an alert alone does not separate manipulation from news, a person has to look at the calendar."*
- Otherwise: *"official news raises no more alerts than other moments."*
Also shown: how many of the news moments were more unusual than the SEC case (smaller p-value). If most are, the SEC case is no special evidence, and the text says so.

## Which other cases were looked for (2027-01-02)
Releases of the US Department of Justice, the SEC and the CFTC, a law firm's list of crypto cases (first five sixths), a list of 29 US actions on crypto market manipulation from 2024 to 2026, Korean cases, and press reports of false news.
- **Official finding about the price of BTC or ETH itself, with exact minutes, inside our data (from November 2021): only the SEC case.** In the list of 29 actions it is the only one about Bitcoin, none is about Ether.
- About other coins: [Celsius](https://www.justice.gov/usao-sdny/pr/founder-celsius-sentenced-12-years-fraud-and-market-manipulation) (its own token) and [Eisenberg](https://nysd.uscourts.gov/sites/default/files/2025-05/23cr10%20Opinion%20and%20Order.pdf) (Mango; the verdicts were set aside in May 2025).
- Left out because the sources contradict each other on the minute: the hacked account of Paraguay's president, 9 June 2025. One report gives a time that is later than other reports about it.
- Left out because the sources disagree on whether the false alert came before or after the fall: the wallet alerts of 26 April 2023.

"None found" is not "none exists". No case was left out or taken in after a score was seen.

## What these cases can and cannot show
They can show whether the system reacts to real, documented false news on BTC that it never saw, and how strongly and how long the market was disturbed.
They **cannot** show a recall, that manipulation of BTC is found in general, or that an alert was raised because the news was false: the same price move after true news could look the same. Part B is there to say how true that is.

## Where it runs (added 2027-01-02, before the first training)
The training may run on Kaggle instead of Colab, with the same code, settings and seeds (`colab/kaggle_refresh.py`, `JOB = "realbtc"`). Nothing is scored there. The measuring runs once, on Colab, with the files on Drive. No rule above changes.

## Result
Not run yet.
