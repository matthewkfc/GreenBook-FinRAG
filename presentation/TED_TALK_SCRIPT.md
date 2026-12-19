# GreenBook-FinRAG — TED-Talk Style Presentation Script

- **Presenter:** Matthew Cheng (Cheng Kam Fung), on behalf of Cyril Cheng & Huahui Wu (HKUST COMP 4221)
- **Neural Voice Used in Video:** Microsoft `en-US-AndrewMultilingualNeural` with per-beat dynamic fast/slow cadence & intentional breathing pauses
- **Slides:** 15 HD 16:9 slides (`presentation/GreenBook_FinRAG_Presentation.pptx`)

---

## Slide 01 — Title

- **`[PAUSE 0.30s | WARM & ENERGETIC (+6%)]`** Hey everyone! Let me start with a quick thought experiment.
- **`[PAUSE 0.36s | BRISK STORYTELLING (+9%)]`** Imagine you're standing on a Wall Street trading floor in 2024, trying to decide whether the U.S. stock market will rise or fall over the next five days. You turn to your AI assistant for help... and it hands you a confidential Federal Reserve forecast from 2014.
- **`[PAUSE 0.48s | SLOW & EMPHATIC (-8%)]`** A ten-year-old forecast. Sounds a little crazy, right?
- **`[PAUSE 0.36s | NATURAL CONVERSATIONAL (+2%)]`** I'm Matthew Cheng, presenting GreenBook-FinRAG on behalf of Cyril Cheng and Huahui Wu for HKUST COMP 4221. That exact paradox is what we uncovered when we audited twenty-nine years of Federal Reserve archives.
- **`[PAUSE 0.42s | UNHURRIED STAGE PUNCHLINE (-12%)]`** Our original inference-time RAG idea? It gave us an honest null result. But once we understood why it failed—and flipped Greenbooks from stale retrieval into a Bayes-calibrated training-time teacher—our new approach beat every benchmark on ten out of ten Holm-corrected macroeconomic tests.

## Slide 02 — Motivation

- **`[PAUSE 0.28s | WARM & ENERGETIC (+6%)]`** So why do so many financial AI demos look incredible on slides, yet fall apart the moment they hit live markets?
- **`[PAUSE 0.34s | BRISK STORYTELLING (+9%)]`** Three quiet traps. First, look-ahead leakage: accidentally letting future documents sneak into your search index. Second, mistaking pretty citations for real trading alpha. And third—the one almost nobody talks about—embargo staleness.
- **`[PAUSE 0.32s | NATURAL CONVERSATIONAL (+2%)]`** Here is the fascinating Federal Reserve setup on the right. Eight times a year, two weeks before every policy meeting, the Fed publishes the Beige Book across twelve U.S. cities—public on day zero. Behind closed doors, Fed economists also write the quantitative Greenbook—GDP, unemployment, inflation—but the public can't see it for five full calendar years.
- **`[PAUSE 0.42s | SLOW & EMPHATIC (-8%)]`** Instead of stopping when our four-year pilot came back null, we followed the evidence across five disciplined stages—growing from 104 documents to 3,696 Fed reports plus 183 official Philadelphia Fed Greenbooks—until we cracked how to use them the right way.

## Slide 03 — Data & Cleaning

- **`[PAUSE 0.28s | BRISK STORYTELLING (+9%)]`** Before we peeked at a single held-out test label, we put on our data-detective hats and audited fifty years of official Federal Reserve archives, all the way back to 1970.
- **`[PAUSE 0.30s | NATURAL CONVERSATIONAL (+2%)]`** Three objective boundaries locked our twenty-eight-year window from 1998 to 2025: SPY starts in 1993, electronic Beige Books stabilize in 1997, and every single Greenbook PDF from 1993 onward is native digital—zero noisy OCR. We split strictly in time with 41-day and 34-day non-overlapping gaps.
- **`[PAUSE 0.32s | BRISK STORYTELLING (+9%)]`** And honestly, good thing we looked under the hood! We caught three sneaky upstream bugs: forty early Beige Books whose filenames accidentally pointed to the FOMC meeting date two weeks later, unclosed HTML paragraph tags duplicating text, and vertical margin tabs bleeding into 80 out of 85 Tealbook PDFs.
- **`[PAUSE 0.38s | UNHURRIED STAGE PUNCHLINE (-12%)]`** Our version 1.0.1 cleaner drove those artifacts to zero out of 447—strictly label-free, before we ever scored the test set.

## Slide 04 — Time Gate & Audit

- **`[PAUSE 0.28s | WARM & ENERGETIC (+6%)]`** Now, how bad is look-ahead leakage in financial RAG if you aren't obsessive about dates?
- **`[PAUSE 0.40s | SLOW & EMPHATIC (-8%)]`** Take a look at that red card at the top: 363 out of 669 retrieval slots—54.3 percent!
- **`[PAUSE 0.32s | NATURAL CONVERSATIONAL (+2%)]`** More than half of an ungated search index quietly cheats by pulling Greenbooks that were still locked inside a Federal Reserve vault on the day of the query. So we enforce a strict dual inequality: both the public release date and the five-day return outcome end date must be strictly earlier than the query date.
- **`[PAUSE 0.28s | BRISK STORYTELLING (+9%)]`** That drops leaks to zero out of 663. And notice why the denominator is 663 instead of 669: our slot-accounting table on the left reconciles every single query—the first three Beige Books of 1998 simply had zero, one, and two eligible post-1993 Greenbooks, leaving six unfilled slots.
- **`[PAUSE 0.38s | UNHURRIED STAGE PUNCHLINE (-12%)]`** On the right, January 17, 2024 is our auditable boundary proof: our trained retriever surfaces December 2018's Tealbook—released just twenty days earlier—while cleanly blocking every still-embargoed 2019 and 2020 report.

## Slide 05 — Event Study & HAC

- **`[PAUSE 0.28s | WARM & ENERGETIC (+6%)]`** Before building a single fancy model, we asked a classic economist's question: when the Beige Book drops at 2 p.m., is the market actually surprised?
- **`[PAUSE 0.30s | NATURAL CONVERSATIONAL (+2%)]`** Look at our twenty-eight-year event study across 223 releases—and because macro series are autocorrelated, we didn't trust naive p-values; we hardened everything with Newey-West HAC standard errors and moving-block bootstraps.
- **`[PAUSE 0.30s | BRISK STORYTELLING (+9%)]`** Here is what jumps off the chart. Beige Book tone already mirrors pre-release VIX at minus 0.500 and ninety-day Treasury yields at plus 0.584—still strongly significant even after HAC correction. Any leftover surprise gets priced right into the overnight gap.
- **`[PAUSE 0.42s | SLOW & EMPHATIC (-8%)]`** By the time you buy at the next morning's open, five-day post-open drift is essentially zero: r equals plus 0.066, completely non-significant.
- **`[PAUSE 0.36s | UNHURRIED STAGE PUNCHLINE (-12%)]`** Meanwhile, behind closed doors, Fed staff Greenbooks use 2.3 times less hedging language than public Beige Books—and Greenbook-VIX correlation actually turns non-significant under HAC. That's our first huge clue.

## Slide 06 — Contrastive Retrieval

- **`[PAUSE 0.28s | BRISK STORYTELLING (+9%)]`** Next, we tackled the retrieval engine itself. Off-the-shelf MiniLM embeddings struggle here for two simple reasons: they chop off documents after 256 tokens, and qualitative Beige Books don't read like quantitative Greenbooks.
- **`[PAUSE 0.30s | NATURAL CONVERSATIONAL (+2%)]`** So we built DualTrackBiEncoder—fine-tuning the top four layers with 160-word chunk pooling, symmetric InfoNCE alignment, and a macro-regime supervised contrastive loss over pre-query rate cycles. Crucially, Benchmark 1B on 2021 to 2025 was strictly frozen evaluation only—never touched during training or selection.
- **`[PAUSE 0.40s | SLOW & EMPHATIC (-8%)]`** And here, our NLP engineering genuinely crushed the baselines.
- **`[PAUSE 0.34s | UNHURRIED STAGE PUNCHLINE (-12%)]`** On Benchmark 1A, DualTrack-FT and Hybrid RRF more than triple MRR from 0.081 up to 0.256 and 0.284, with p under 0.009. And on strictly frozen Benchmark 1B, Precision-at-3 leaps to 0.542, significantly beating both frozen MiniLM and BM25.

## Slide 07 — Main Results

- **`[PAUSE 0.28s | WARM & ENERGETIC (+6%)]`** So we built a retriever that genuinely wins its benchmarks. Surely that lifts SPY trading performance... right?
- **`[PAUSE 0.46s | SLOW & EMPHATIC (-8%)]`** Not so fast. Across 200 controlled Qwen2.5-7B calls on our 40 held-out Beige Books from 2021 to 2025, the answer is an honest, crystal-clear null.
- **`[PAUSE 0.30s | NATURAL CONVERSATIONAL (+2%)]`** GreenBook-RAG DualTrack-FT scores 0.250 accuracy and minus 0.546 net Sharpe, versus 0.275 and minus 0.520 for No-RAG—Holm-adjusted p equals 1.000. At n equals 40, our minimum detectable effect is 1.25 Sharpe, so we never claim proof of zero effect; we simply have no statistically significant evidence of improvement.
- **`[PAUSE 0.30s | BRISK STORYTELLING (+9%)]`** In our secondary Source-Swap ablation, zero-embargo BeigeBook-RAG does lift Macro-F1 by plus 0.162 and triples Down recall to 67 percent—yet we keep it honestly labeled borderline, because Holm p is 0.096 and Sharpe minus 0.002 still loses to Always Up at plus 0.169.
- **`[PAUSE 0.36s | UNHURRIED STAGE PUNCHLINE (-12%)]`** In short: better retrieval of five-year-old documents did not turn an LLM into a winning SPY trader.

## Slide 08 — Rationale Audit

- **`[PAUSE 0.28s | BRISK STORYTELLING (+9%)]`** One subtle trap in RAG papers is treating a cited document ID as proof that the model actually reasoned faithfully. Our TA wisely pushed us to pull those layers apart.
- **`[PAUSE 0.30s | NATURAL CONVERSATIONAL (+2%)]`** So we audited all 200 Qwen2.5 rationales across three separate layers: Layer 1 retrieved-ID traceability, Layer 2 date compliance, and Layer 3 automated grounding heuristics. Retrieval lifts traceability up to 97.5 percent with zero future dates—while noting openly that No-RAG's zero percent is structural when you give it no context.
- **`[PAUSE 0.32s | BRISK STORYTELLING (+9%)]`** And reading the actual rationales caught real quirks you'd never spot in aggregate tables! On January 17, 2024, the model cited a 2013 Greenbook accurately and still called Flat on a plus 2.86 percent rally. Twice, Qwen2.5 swapped a GB prefix to BB or mixed up return attribution. And legacy Llama 3 without retrieval literally invented a 2019 Greenbook out of thin air.
- **`[PAUSE 0.38s | UNHURRIED STAGE PUNCHLINE (-12%)]`** Takeaway? Retrieval dramatically improves audit traceability—but traceability alone is neither semantic truth nor trading alpha.

## Slide 09 — Paradigm Shift LUPI

- **`[PAUSE 0.34s | WARM & ENERGETIC (+6%)]`** Now, pause right here—because this is the turning point of the entire project.
- **`[PAUSE 0.36s | BRISK STORYTELLING (+9%)]`** When our original inference-time RAG came back null, we didn't shrug and walk away, and we definitely didn't cheat by tuning on the test set. Instead, we asked: why did five-year-old Greenbooks fail? Five clear reasons jumped out—staleness, priced-in equity drift, weak zero-shot LLM direction, small sample size, and fighting bull-market beta.
- **`[PAUSE 0.46s | SLOW & EMPHATIC (-8%)]`** And then it clicked. Using a five-year-old Greenbook at inference time makes no sense. Greenbooks belong in training, not retrieval.
- **`[PAUSE 0.34s | NATURAL CONVERSATIONAL (+2%)]`** Under Learning Using Privileged Information, we pair 183 official Philadelphia Fed numerical Greenbooks with 2,770 twelve-district Beige Book reports. At every expanding fold, we assert a rock-solid five-calendar-year embargo—1,544 out of 1,544 fold checks passed, zero violations. Then, in version 4.0, we fixed class-weight probability distortion with true Bayes calibration and a zero-parameter 50-50 late-fusion blend.
- **`[PAUSE 0.42s | UNHURRIED STAGE PUNCHLINE (-12%)]`** At live release time? Zero embargo lag. Stale RAG scored 0.391 to 0.544 AUROC. Our Bayes-calibrated Shadow Greenbook rockets all the way to 0.938—winning ten out of ten Holm-corrected benchmarks.

## Slide 10 — Shadow Greenbook Results

- **`[PAUSE 0.28s | WARM & ENERGETIC (+6%)]`** Let the data speak for itself. Every single one of our ten primary macroeconomic tests survives strict Holm-Bonferroni correction below 0.027.
- **`[PAUSE 0.30s | BRISK STORYTELLING (+9%)]`** Start on the left with Sustained Two-Quarter Fed Staff Slowdowns. Stale five-year Greenbook RAG scores 0.391—literally worse than flipping a coin! All twelve financial market signals—VIX, yield curve, SPY momentum, realized volatility—reach 0.744.
- **`[PAUSE 0.40s | SLOW & EMPHATIC (-8%)]`** Now watch what happens with Shadow Greenbook. Using zero market prices at all, Pure NLP jumps to 0.929 AUROC and 92 percent accuracy. Our zero-parameter Blend50 hits 0.938—Holm p under 0.001.
- **`[PAUSE 0.30s | NATURAL CONVERSATIONAL (+2%)]`** Look across the whole row: current-quarter Staff Slowdowns hit 0.906 AUROC and 0.854 Macro-F1; Staff Labor Deterioration slashes Brier calibration error by 35 percent with 81.7 percent accuracy; Industrial Production contraction beats markets at 0.850; and in Panel B, Pure NLP tracks continuous unemployment shifts at R-squared plus 0.467 and r equals plus 0.711—while Pure Market sits at negative 0.105.
- **`[PAUSE 0.38s | UNHURRIED STAGE PUNCHLINE (-12%)]`** And that orange curve on the right? That's our live, embargo-free forecast of the still-classified 2021 to 2026 Greenbooks—ready to be verified the day the Fed unseals them.

## Slide 11 — ROC & 12-District Signal

- **`[PAUSE 0.26s | WARM & ENERGETIC (+6%)]`** Why does reading all twelve Federal Reserve cities crush reading just the one-page National Summary?
- **`[PAUSE 0.30s | NATURAL CONVERSATIONAL (+2%)]`** Look at Figure 7. On the left, those exact out-of-sample ROC curves tell an unforgettable story: Shadow Greenbook Blend50 at 0.938 and Pure NLP at 0.929 hug the top-left corner—catching over 85 percent of sustained slowdowns with fewer than 5 percent false alarms—while stale five-year Greenbook RAG literally dips below the random diagonal.
- **`[PAUSE 0.30s | BRISK STORYTELLING (+9%)]`** Now look at the twelve U.S. cities on the right. Recessions don't hit every city at the same moment. San Francisco, Kansas City, Chicago, Atlanta, and Philadelphia flash early warnings—steep drops in growth language paired with sharp layoff surges—weeks before the National Summary smooths them away.
- **`[PAUSE 0.36s | UNHURRIED STAGE PUNCHLINE (-12%)]`** Disaggregating the twelve districts alone adds seven full AUROC points on staff slowdowns over the National Summary.

## Slide 12 — Risk & Efficiency Boundary

- **`[PAUSE 0.28s | WARM & ENERGETIC (+6%)]`** Now here is the million-dollar question every investor asks: if Shadow Greenbook knows what the Fed Staff is thinking at 0.938 AUROC, can it beat the stock market?
- **`[PAUSE 0.30s | NATURAL CONVERSATIONAL (+2%)]`** Let's be 100 percent straight about where it wins statistically—and where it doesn't. Plugging our Bayes-calibrated probabilities straight into a zero-parameter SPY overlay, without a single tuned threshold, delivers massive risk governance across twenty years.
- **`[PAUSE 0.38s | SLOW & EMPHATIC (-8%)]`** Realized volatility drops from 15.6 percent down to 10.2 percent, with Holm p under 0.001. Maximum drawdown plunges from minus 53 percent to minus 20.6 percent under Blend50—and minus 19.3 percent under Pure NLP! High-volatility regime AUROC hits 0.689, beating stale RAG with Holm p equals 0.040.
- **`[PAUSE 0.34s | BRISK STORYTELLING (+9%)]`** Now here is the honest boundary. Blend50 lifts twenty-year Sharpe to plus 0.885 versus 0.745 for Buy-and-Hold and more than doubles Calmar to 0.436—yet its block-bootstrap Sharpe confidence interval still crosses zero at p equals 0.179. And in 2021 to 2025, Buy-and-Hold wins because our student accurately detected the Fed Staff's famous 2022–2023 phantom recession right as AI stocks took off.
- **`[PAUSE 0.40s | UNHURRIED STAGE PUNCHLINE (-12%)]`** That's the true frontier of financial NLP: real-time macro nowcasting and tail-risk protection—not magic short-horizon equity alpha.

## Slide 13 — 12-District v2.0 Extension

- **`[PAUSE 0.28s | BRISK STORYTELLING (+9%)]`** We also pushed five-day directional forecasting as far as it could fairly go in our pre-registered version 2.0 extension—separating all twelve cities and adding 471 FOMC statements and minutes.
- **`[PAUSE 0.30s | NATURAL CONVERSATIONAL (+2%)]`** Panel A reveals clear city-level structure: Boston, New York, and San Francisco carry the largest positive pre-test weights, while Philadelphia and Chicago lean negative. Across sixteen years of expanding pre-test walk-forward, stacking districts, Board of Governors text, and RAG lifts Sharpe monotonically from minus 0.149 to plus 0.306.
- **`[PAUSE 0.36s | SLOW & EMPHATIC (-8%)]`** Yet once we froze the model and scored out-of-sample, we kept our reporting ruthlessly honest.
- **`[PAUSE 0.34s | UNHURRIED STAGE PUNCHLINE (-12%)]`** 2021 to 2025 stays null. And while Board-of-Governors and Qwen models protect capital directionally in the pristine 2026 down-market, eight observations is pure regime sensitivity—and pooled 2021 to 2026 remains null.

## Slide 14 — Cloud, Audit & Team

- **`[PAUSE 0.26s | BRISK STORYTELLING (+9%)]`** Great science only counts if someone else can reproduce every single number on their own machine.
- **`[PAUSE 0.28s | NATURAL CONVERSATIONAL (+2%)]`** So we packaged containerized Google Cloud Vertex AI blueprints enforcing clean CUDA-to-CPU execution under RUN_ENV equals cloud—while disclosing transparently that live GCP was not executed: actual cloud spend is zero dollars, and all reported runs executed locally on Apple M1 Max.
- **`[PAUSE 0.28s | BRISK STORYTELLING (+9%)]`** Anyone cloning our public GitHub repo just runs fetch_corpus.py to download and hash-verify the official Fed archives, then run_all.sh—passing all 23 unit tests and our automated 353-assertion PDF verifier across 7 figures and 11 tables.
- **`[PAUSE 0.34s | UNHURRIED STAGE PUNCHLINE (-12%)]`** And below, every contribution is cleanly credited across Matthew Cheng, Huahui Wu, and Cyril Cheng.

## Slide 15 — Conclusions & Thank You

- **`[PAUSE 0.30s | WARM & ENERGETIC (+6%)]`** Let me leave you with one simple idea to take home.
- **`[PAUSE 0.34s | BRISK STORYTELLING (+9%)]`** In real-world AI, a null result isn't a dead end—it's a compass. Our original inference-time RAG idea didn't beat buy-and-hold SPY, and we put that right up front. Five-year-old Greenbooks are simply too stale to retrieve at test time, and no model gave us statistically significant excess equity Sharpe.
- **`[PAUSE 0.44s | SLOW & EMPHATIC (-8%)]`** But when we listened to that null—and moved Greenbooks out of retrieval and into training as a Bayes-calibrated privileged teacher—everything unlocked.
- **`[PAUSE 0.30s | NATURAL CONVERSATIONAL (+2%)]`** Ten out of ten Holm-significant macro wins—up to 0.938 AUROC on sustained Fed slowdowns, 92 percent accuracy, positive 0.467 R-squared on unemployment changes, real 20-year volatility and drawdown protection, triple retrieval MRR, and zero look-ahead leakage.
- **`[PAUSE 0.42s | UNHURRIED STAGE PUNCHLINE (-12%)]`** Every line of code, every figure, and our 353-check audited report are public on GitHub. Thank you so much for listening—we'd love your questions!
