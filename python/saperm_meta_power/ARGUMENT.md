# Meta-features → predictive accuracy → distribution-shift detection power

Argument for [Sentiment_Analysis_Application_Nov30.pdf](https://github.com/ruanhq-StatsML/SAPerm_Sentiment/blob/main/Sentiment_Analysis_Application_Nov30.pdf) (SAPerm Sentiment), grounded in the paper’s §2–§3.4 / Tables 8, 12–14 and in the companion embedding-audit numbers in this repo (`python/embedding_audit`).

## 1. What is being tested

Two batches of labelled sentiment data: an existing batch \(D_0=\{(X_i,Y_i)\}_{i\in\mathcal I_0}\) and a new batch \(D_1\). \(X\) is a representation of the text (embeddings \(Z\), optionally concatenated with hand-crafted meta-features \(M\)).

Two families of tests (paper §2):

| Test | Null (in words) | Statistic |
|---|---|---|
| **RFPerm / XGBPerm / LGBPerm** | Joint distributions of \((X,Y)\) agree (so validation and new-batch losses of a model fitted on \(D_0\) are exchangeable) | one-sided gap \(\Delta=\bar\ell_{\mathrm{new}}-\bar\ell_{\mathrm{val}}\) |
| **RriskPerm** | Conditional means agree: \(\tau(x)=\mathbb E[Y\mid X=x,T=1]-\mathbb E[Y\mid X=x,T=0]=0\) on the common support | R-risk \(L_R=\frac1n\sum(Y_i-m(X_i)-\tau(X_i)(T_i-e(X_i)))^2\), permute-then-refit |

Meta-features enter only through the representation \(X\): \(X=Z\) vs \(X=(Z,M)\). Validity of either test does not require \(M\); **power** does.

## 2. What the meta-features are

spaCy surface/syntax (length, dep-depth, punct ratio, …) and VADER lexicon scores (`vader_neg`, `vader_compound`, `polar_gap`, …), concatenated to a frozen embedding (BERT / GPT-2 / MiniLM / mpnet / …). No fine-tuning, no GPU (paper §3.4).

Two empirical facts from the paper (and reproduced in `embedding_audit`) decide whether this helps:

1. **Incomplete recoverability (Table 14 / E1).** Predicting each meta-feature from \(Z\) alone leaves large residuals for several features (e.g. ChronoBerg: `avg_dep_depth` \(R^2\approx0.30\)–\(0.34\) linear/kernel; `vader_neg` \(\approx0.39\)–\(0.42\); `hedge_ratio` \(\approx0.12\)). So \(M\not\subset\sigma(Z)\): \(M\) carries information that the dense embedding does not linearly (or even kernel-) encode.
2. **Lower held-out risk (Tables 12–13 / E2).** Adding \(M\) to \(Z\) reduces predictive risk of the downstream head. Emotion / MiniLM linear: relative log-loss drop \(\approx11.7\%\) for \(Z\cup M\) vs \(Z\) (Table 12; headline.csv VADER alone \(\approx10.8\%\)). ChronoBerg (Table 13): Leaf / nonlinear block, \(+\)VADER+spaCy lifts the reported score from \(57.8\) to \(101.8\). Shuffling \(M\) kills the gain (Table 12 last column \(\approx0\)), so the gain is not a degrees-of-freedom artefact.

## 3. Why lower risk raises detection power

### 3.1 Loss-gap tests (RFPerm / XGBPerm)

Fit \(\hat f\) on \(D_0^{\mathrm{train}}\), evaluate loss \(\ell(y,\hat f(x))\) on \(D_0^{\mathrm{val}}\) and on \(D_1\).

Under a **concept / conditional** shift, the Bayes predictors differ: \(f_0^\star(x)=\mathbb E_0[Y\mid X=x]\neq\mathbb E_1[Y\mid X=x]=f_1^\star(x)\). For squared (or proper) loss, the excess risk of using \(f_0^\star\) on batch 1 is
\[
\mathbb E_1[\ell(Y,f_0^\star(X))]-\mathbb E_1[\ell(Y,f_1^\star(X))]
=\mathbb E_1\bigl[(f_0^\star(X)-f_1^\star(X))^2\bigr]
\]
(up to the usual Bregman factor for the chosen loss). The observed gap \(\Delta\) estimates this excess risk minus the in-batch estimation noise of \(\hat f\).

**Role of \(M\).** Enriching \(X\leftarrow(Z,M)\) does two things at once:

- It makes \(\hat f\) closer to the true conditional on the training batch (Tables 12–13), so the **signal** \(\mathbb E_1[(f_0^\star-f_1^\star)^2]\) is less attenuated by misspecification. If the shift lives partly in directions that only \(M\) sees (syntax depth, lexicon polarity), that signal is near zero on \(Z\) alone and large on \(Z\cup M\).
- It reduces residual variance \(\sigma^2=\mathbb E[(Y-f^\star(X))^2]\), so the **noise** of the permutation test (variance of \(\bar\ell_{\mathrm{new}}-\bar\ell_{\mathrm{val}}\)) shrinks. For a one-sided level-\(\alpha\) test the local power against a contiguous alternative of size \(\delta/\sqrt n\) is \(\Phi\bigl(z_\alpha+\delta/\mathrm{se}\bigr)\); cutting \(\mathrm{se}\) (or raising \(\delta\)) raises power.

**Covariate-only (benign) shifts.** If \(P(Y\mid X)\) is unchanged and only \(P(X)\) moves, a well-calibrated loss gap should stay near zero once \(\hat f\approx f^\star\). In practice, a misspecified \(\hat f\) *can* create spurious gaps when \(P(X)\) moves into regions where the misspecification is worse. Better features reduce that misspecification, so RFPerm becomes **both more powerful under concept drift and better calibrated under covariate drift** — matching Table 8 (feature-only shifts): Sentiment power \(0.40\to1.00\), Syntax \(0.10\to1.00\), Null Type-I \(0.15\to0.05\) after adding meta-features.

### 3.2 R-risk (conditional-mean) tests

RriskPerm targets \(\tau\equiv0\). Its oracle R-risk equals the weighted \(L^2\) norm of \(\tau\) (Nie & Wager); under \(\tau=0\) the population risk is the residual variance of \(Y-m(X)\). Adding \(M\) that is predictive of \(Y\) (Tables 12–13) and not redundant with \(Z\) (Table 14) therefore:

- shrinks the residual scale that enters the R-risk noise;
- enlarges \(\|\tau\|_{L^2(P_X)}\) whenever the conditional contrast itself depends on coordinates present only in \(M\).

Neyman orthogonality further dampens first-order sensitivity to propensity / outcome nuisance errors, which is why RriskPerm stays relatively quiet under the paper’s benign perturbations (Tables 15–17) while still gaining from a richer \(X\) when \(\tau\neq0\).

### 3.3 One-line chain

\[
\underbrace{M\not\subset\sigma(Z)}_{\text{Table 14 / E1}}
\;\Rightarrow\;
\underbrace{R(Z\cup M)<R(Z)}_{\text{Tables 12–13 / E2}}
\;\Rightarrow\;
\begin{cases}
\text{larger }\mathbb E[(f_0^\star-f_1^\star)^2]\text{ along }M\text{-directions}\\
\text{smaller residual variance}
\end{cases}
\;\Rightarrow\;
\underbrace{\text{higher power of RFPerm / RriskPerm}}_{\text{Table 8, §3.4}}
\]
and, as a side product, FSDS / CFPerm can attribute the rejection to human-readable coordinates of \(M\) (paper §3.7) — something coordinates of \(Z\) alone cannot do.

## 4. Numbers to quote

| Claim | Evidence |
|---|---|
| \(M\) not in \(Z\) | Table 14: several meta-features have \(R^2(Z\to M_j)\ll1\) |
| Lower predictive risk | Table 12 Emotion/MiniLM: \(\approx11.7\%\) relative log-loss drop; embedding_audit headline VADER on emotion/minilm \(\approx10.8\%\) [9.3, 12.4] |
| Gain is real | Table 12 shuffled column \(\approx0\); E2 `Z+M_spacy_shuffled` CIs cover 0 or go negative |
| Power rises | Table 8: Sentiment \(0.40\to1.00\), Syntax \(0.10\to1.00\); Null Type-I \(0.15\to0.05\) |
| R-risk stays quieter on benign shifts | Tables 15–17 vs C2ST / RFPerm |

## 5. What this does *not* claim

- Meta-features do not create a free lunch under pure noise: if \(M\perp Y\mid Z\), risk and power do not move (shuffle columns).
- On tasks where the embedding already encodes the relevant signal (CoLA / some RT heads in embedding_audit), the gain is \(\lesssim1\%\) and power gains will be small.
- RriskPerm’s lower rejection under benign shifts is **empirical robustness**, not a proof of exact Type-I control under arbitrary covariate shift (paper §3.5).
- Fine-tuning the embedding (LoRA / SFT, Table 4) is a different lever; the paper’s point is that \(Z\cup M\) is a cheap alternative that also buys interpretability.

## 6. Practical recipe (matches the PDF)

1. Freeze an embedding \(Z\); build spaCy + VADER \(M\); form \(X=(Z,M)\) (optionally PCA on \(Z\) only).
2. Run RFPerm / XGBPerm for a generic performance-deterioration alarm; run RriskPerm as a conditional-mean check.
3. If either rejects, run FSDS / CFPerm on \(X\) to rank which meta-features (and which embedding PCs) drive the shift, then localise the offending subset.
4. Use the pattern (RFPerm↑, RriskPerm↓) vs (both↑) as a refresh pre-signal: covariate-looking vs conditional-looking drift (paper §3.6).
