# Constraint-Aware News Recommendation (Microsoft MIND)

A news recommender built on the Microsoft MIND dataset that ranks articles for engagement, then measures how much feed diversity can be added before engagement pays too high a price.

## TL;DR

- **Engagement is concentrated:** the top 1% of articles get **51.6% of all clicks**, so a recommender tuned only for clicks keeps narrowing what readers see.
- **Content beats popularity:** matching articles to each reader's click history ranks **23% better** than recommending the most popular articles (nDCG@10 0.383 vs 0.310), and the result holds when ties are broken at random.
- **NLP layer:** embedded all **65,238 articles** with Sentence-Transformers to measure feed diversity and flag near-duplicate stories (6.8% of articles).
- **Experiment and decision:** a simulated A/B test showed the diversity re-ranker (λ=0.5) made feeds more diverse and reduced topic fatigue, but **cost about 2.5% engagement, more than the 1% budget**, so the recommendation is **not to ship it at λ=0.5**. A λ sweep found that **λ=0.2 buys the most diversity per unit of engagement (−0.6%)**; it's the setting to confirm next.

![Engagement cost vs diversity gained at each re-ranker setting, with the 1% budget line](figures/tradeoff_paired.png)

**Tech stack:** Python, pandas, scikit-learn, Sentence-Transformers, PostgreSQL, Streamlit.

## Project Structure

- `notebooks/` — analysis, run in order:
  - `01_understand_data` — load the MIND logs and articles into PostgreSQL
  - `02_topic_analysis`, `03_article_analysis`, `04_trend_analysis` — exploratory analysis
  - `05_baselines` — random, popularity, content-based and collaborative-filtering recommenders
  - `06_embeddings`, `07_semantic` — article embeddings, topic clusters, near-duplicates, diversity metric
  - `08_reranker` — first prototype of the diversity re-ranker
  - `09_experimentation` — simulated A/B test, guardrails and λ sweep
- `src/` — recommenders, metrics, evaluation and re-ranking modules
- `sql/` — database schema
- `dashboards/` — Streamlit analytics app
- `figures/` — charts used in this README
- [`metrics.md`](metrics.md) — definitions of every engagement and guardrail metric
- `data/`, `models/` — MIND data and embeddings (gitignored; created by the notebooks)

## Problem Statement

We want news readers to discover relevant, varied stories without being shown the same articles or topics repeatedly, so that they keep coming back over time.

A recommender that optimizes only for click-through rate tends to fill feeds with the most popular articles, which encourages repetition and narrows topics — a long-term retention risk. This project quantifies the trade-off between immediate engagement and feed diversity: it estimates the exchange rate between the two and recommends where more diversity stops being worth the cost.

- **Success:** steady engagement, less topic repetition, and higher intra-list diversity, verified with an experiment and guardrail metrics.
- **Failure:** recommendations concentrate on a few popular articles, readers see only a narrow set of topics, or repeated similar content drives fatigue and churn.

## Exploratory Data Analysis — Key Findings

### Engagement is extremely concentrated across articles
Full article analysis in [`notebooks/03_article_analysis.ipynb`](notebooks/03_article_analysis.ipynb).

- **Article-level click Gini = 0.94** (95% CI [0.94, 0.95]) — clicks are
  extraordinarily concentrated; a small set of articles captures nearly all
  engagement, with a long tail receiving almost none.
- **Article-level impression Gini = 0.92** — exposure is itself highly
  concentrated, so most click concentration is *exposure-driven*; engagement
  concentrates only modestly further (0.94 vs 0.92).
- **Top 1% of articles capture ~51.6% of all clicks.**

![Top 1% of articles get over half of all clicks](figures/article%20analysis/click_concentration_linkedin.png)

![Article click concentration (Lorenz curve)](figures/article%20analysis/article_lorenz_curve.png)

### Topic concentration: demand outpaces supply
Full topic analysis in [`notebooks/02_topic_analysis.ipynb`](notebooks/02_topic_analysis.ipynb).

- **Subcategory:** click Gini **0.81** vs. impression Gini **0.76** — a small
  but statistically robust gap (paired bootstrap mean 0.05, 95% CI [0.03, 0.07]):
  engagement concentrates into a narrower set of subcategories than exposure does.
- **Category:** click Gini **0.51** vs. impression Gini **0.48** — moderate
  concentration (coarse, only ~18 categories).

### Product implication
Engagement is concentrated enough that a pure-CTR recommender would reinforce a
narrow popularity loop. This is the empirical case for the constraint-aware
approach: deliberately counterbalancing popularity with diversity and freshness
to surface the long tail without sacrificing engagement.

### User activity & cold-start
Full trend analysis in [`notebooks/04_trend_analysis.ipynb`](notebooks/04_trend_analysis.ipynb).

- 50k users; history is right-skewed (median 11 prior clicks, mean 18.5,
  max 558) — a small set of power users inflates the average.
- **Cold-start:** 1.8% of users have zero history; 26% have ≤5 prior clicks —
  motivating content-based methods alongside collaborative filtering.
- **Repeat exposure is weak at both grains.** Average top-category share is
  0.29 for users with ≥20 impressions (0.32 across all users) vs. the 0.27
  global news share; average top-subcategory share is 0.108
  (≥20-impression users) vs. a null-model expectation of 0.096. Per-user topic
  concentration barely exceeds what random draws from the global mix produce —
  so the logged data shows little personalized topic lock-in.
- **Implication:** current exposure is healthily varied per user; the fatigue
  guardrail is therefore *preventive* — ensuring a CTR-optimizing ranker does
  not introduce narrowing — rather than fixing an existing problem. The active
  concentration risks are article-level popularity (Gini 0.94) and supply-side
  category imbalance (news 27%).

### Temporal trends
- **Impressions follow a clear daily cycle** — overnight trough, broad
  mid-morning peak (08:00–12:00) — confirming clean timestamp parsing.
- **CTR varies only modestly (~3.8%–4.3%).** Adding 95% confidence bands
  sharpened the read: the **08:00 peak** and **13:00 midday dip** are precise
  and robust (high volume, narrow bands), while the apparent late-evening
  CTR spike has wide intervals (low volume) and is **not** statistically
  distinguishable from the morning level — a reminder not to over-read
  low-sample hours.
- Window spans ~6 days (Nov 9–14, 2019), ~2x higher weekday volume; too short
  for weekly-seasonality claims.
![CTR by hour of day with 95% CI](figures/trend%20analysis/temporal_by_hour_ci.png)

## Dashboard

Interactive Streamlit analytics dashboard (overview KPIs, concentration,
categories, temporal trends):

![MIND analytics dashboard](figures/dashboard.png)


## Baseline Recommenders

Each recommender ranks every impression's candidate list in the MIND-small dev set (73,152 impressions); nDCG@10 and MRR are averaged over impressions. A random scorer is the floor. Evaluation code in [`src/eval.py`](src/eval.py), scorers in [`src/recommenders.py`](src/recommenders.py).

| Model | nDCG@10 | MRR |
|-------|:-------:|:---:|
| Random (floor) | 0.287 | 0.246 |
| Popularity | 0.310 | 0.267 |
| **Content-based** | **0.383** | **0.341** |
| Collaborative filtering (item–item) | 0.303 | 0.262 |

- **Content-based ranking wins.** Matching candidates to the categories and subcategories in a reader's click history beats popularity by +0.074 nDCG (**+23%**; paired t-test, p ≈ 0).
- **The result is robust to tie-breaking.** Many candidates tie (for example, new articles with zero training clicks), and a stable sort keeps the log's original order for ties. Shuffling every candidate list first gives the same picture: +23.5% vs +23.8%.
- **Collaborative filtering underperforms popularity.** Dev candidates are often new articles with little or no co-click history, so item–item similarity has little to work with.
- **Implication:** topic preference is a strong personalization signal, which motivates a semantic layer that goes beyond exact category labels.

## Semantic Layer

Every article in the train and dev sets (**65,238**) is embedded with Sentence-Transformers (`all-MiniLM-L6-v2`, 384 dimensions) from its title and abstract. Artifacts are written to `models/`; metrics in [`src/metrics.py`](src/metrics.py).

- **Validation:** nearest-neighbour search is coherent. A St. Louis police shooting returns other St. Louis shootings first, capturing both event type and place from the text alone.
- **Topics beyond categories:** KMeans (k=50) finds themes that cut across MIND's labels, such as a weather-and-disasters cluster that mixes weather and news articles, and a travel cluster that pulls in airline news.
- **Redundancy:** 4,468 articles (**6.8%**) have a near-duplicate at cosine similarity > 0.90, including identical stories published under different `news_id`s. Formulaic headlines (race recaps that differ only by venue) also cross the threshold, so duplicates are treated as a signal, not ground truth.
- **Diversity metric:** intra-list diversity = 1 − mean pairwise cosine similarity. It behaves as expected on constructed lists: one-cluster list **0.653** < popularity list **0.861** < ten-cluster list **0.943**. Text-embedding values sit in a high band, so differences are read relatively.

## The Re-ranker

The re-ranker is **maximal marginal relevance (MMR)**. It builds each feed one article at a time, picking the candidate with the best

> score = (1 − λ) · relevance + λ · (1 − highest similarity to the articles already picked)

where relevance is the content-based score (min-max scaled per impression) and similarity comes from the article embeddings. **λ = 0** is pure content ranking; higher λ trades relevance for variety. Code in [`src/rerank.py`](src/rerank.py).

Freshness, repetition, per-user topic fatigue and category fairness are **guardrails**: measured for every arm of the experiment, not optimized directly. Definitions in [`metrics.md`](metrics.md).

## Experimentation

A simulated A/B test on the MIND-small dev set. It's offline and counterfactual: the click labels are fixed, so it measures how well each arm ranks the articles readers actually clicked, not live behaviour.

- **Design:** 8,000 dev users randomized to control (λ = 0) or treatment (λ = 0.5). Engagement is also tested with a **paired design** (3,000 impressions each ranked by both arms), which removes the between-user noise that dominates the user-level comparison.
- **Hypothesis:** treatment raises diversity while keeping engagement within a 1% budget and without hurting the guardrails.

### Results (λ = 0.5 vs λ = 0)

| Metric | Control | Treatment | Difference (95% CI) | p |
|---|:--:|:--:|:--:|:--:|
| **nDCG@10, paired** | | | **−0.0096 (−0.0133, −0.0058), ≈ −2.5%** | |
| nDCG@10, per user | 0.389 | 0.376 | −0.0088 (−0.0226, +0.0050) | 0.21 |
| Intra-list diversity | 0.912 | 0.933 | **+0.0213** (+0.0193, +0.0233) | < 1e-10 |
| Topic fatigue (lower is better) | 0.524 | 0.511 | **−0.0132** (−0.0232, −0.0032) | 0.009 |
| Freshness | 0.535 | 0.535 | +0.0006 (−0.0035, +0.0048) | 0.76 |
| Repetition (τ = 0.9) | ≈0 | 0 | not estimable | — |

Category fairness (1 − Gini of exposure) moved from **0.393 to 0.401**; the most over-exposed category is news in both arms (**1.60x → 1.62x** its share of clicks).

### Interpretation

- **Engagement fails the budget.** The paired test puts the loss at about 2.5%, and the whole confidence interval lies beyond the 1% budget. The per-user comparison can't see this loss (its interval spans ±3.5%), which is why the paired design is the one to trust.
- **The guardrails improve.** Readers see their single most-shown topic less often, category exposure gets slightly more even, and no near-duplicates appear in either arm.
- **Semantic diversity isn't the same as topic balance.** The re-ranker moved exposure away from **sports (−1.7 points)** toward lifestyle, finance, travel, health and weather. The shift tracks how spread out each category's articles are in embedding space (correlation 0.58): sports stories sit close together, so MMR penalizes stacking them, while lifestyle and finance stories are varied enough to keep earning diversity credit.
- **Freshness is flat.** An earlier run showed a freshness gain, but it came from a data gap: dev-only articles had no embeddings, so the re-ranker treated them as maximally novel. With every candidate embedded, the gain disappears.

### How much diversity is worth it? (λ sweep)

Each setting is compared with λ = 0 on the same 6,000 impressions (paired).

| λ | Engagement change (95% CI) | Diversity gained | Diversity per unit of nDCG lost |
|:--:|:--:|:--:|:--:|
| 0.1 | −0.58% (−1.12%, −0.04%) | +0.0084 | 3.8 |
| **0.2** | **−0.58% (−1.14%, −0.03%)** | **+0.0103** | **4.5** |
| 0.3 | −0.88% (−1.46%, −0.30%) | +0.0130 | 3.8 |
| 0.4 | −1.36% (−1.97%, −0.74%) | +0.0169 | 3.2 |
| 0.5 | −1.88% (−2.55%, −1.21%) | +0.0223 | 3.1 |
| 0.7 | −4.72% (−5.58%, −3.86%) | +0.0386 | 2.1 |

Diversity gets more expensive above λ = 0.2: each further step buys less diversity per unit of engagement.

### Decision

**Do not ship λ = 0.5.** It improves diversity and the guardrails, but it costs about twice the engagement budget.

**Test λ = 0.2 next.** It buys the most diversity per unit of engagement, with a point estimate of −0.6%. λ = 0.3 is the highest setting whose point estimate stays inside the budget (−0.9%). Neither interval is fully inside 1% yet, so the next step is a larger paired evaluation (an equivalence test against the 1% margin) or a live A/B test at λ = 0.2.

### Caveats

- **Offline and counterfactual:** no live clicks. nDCG on logged clicks is a proxy for engagement.
- **Short window:** the dev logs cover a single day, so topic fatigue is measured within that day's feeds rather than as repeated exposure over weeks.
- **Multiple metrics:** five metrics were tested; diversity and fatigue both pass a Bonferroni-corrected threshold (0.01).
- **Prototype check:** notebook 08's unpaired sweep on a separate random sample of 5,000 impressions agrees: about −1.0% at λ = 0.3 and −2.2% at λ = 0.5.

## Validation Notes

Problems found and fixed while checking the results, kept here because they changed the conclusions:

- **Missing dev articles.** About 14,000 articles appear only in the dev set. They were missing from the article table and had no embeddings, which (a) undercounted the content-based baseline (16% → 23% lift once fixed) and (b) let the re-ranker favour them as "maximally novel" while the diversity metric skipped them. Notebook 01 now loads train + dev articles, and notebook 09 checks that every dev candidate has a category and an embedding.
- **Paired engagement test.** The per-user comparison showed no significant engagement loss; the paired test showed a 2.5% loss. The decision is based on the paired result.

## How to Run

1. Download **MIND-small** (train and dev) from the [Microsoft News Dataset page](https://msnews.github.io/) and unzip into `data/raw/` (`data/raw/MINDsmall_train/`, `data/raw/MINDsmall_dev/`).
2. Create a PostgreSQL database named `mind` and run [`sql/schema.sql`](sql/schema.sql). Copy `.env.example` to `.env` and set `PG_PASSWORD`.
3. Install dependencies: `pip install -r requirements.txt` (Python 3.11+; sentence-transformers installs PyTorch).
4. Run the notebooks in order from the `notebooks/` folder. `01_understand_data` loads the articles and impression logs into PostgreSQL; `06_embeddings` writes the article embeddings to `models/`, which later notebooks read.
5. Optional dashboard: `streamlit run dashboards/app.py`.

## Data

[Microsoft News Dataset (MIND)](https://msnews.github.io/), Wu et al., ACL 2020. The data is not included in this repo; see the dataset page for its license terms.