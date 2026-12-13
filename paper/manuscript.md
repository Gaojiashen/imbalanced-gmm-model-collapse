# Rare-Mode Collapse and Class-Dependent Synthetic Data Utility in Recursive Gaussian Mixtures

**GAO Jiashen**  
MSDM 5003: Stochastic Processes and Applications

# Introduction

Recursive training feeds generated observations back into a generative model. Alemohammad et al. [1] studied real-data supply and sampling bias, while Shumailov et al. [2] demonstrated loss of distribution-tail information. For imbalanced data, does model fitting accelerate rare-mode collapse beyond finite-sample randomness, and does synthetic augmentation affect rare and common modes differently? We investigate both questions in a controlled Gaussian mixture model (GMM) with known population densities.

# Theory and simulation

## Neutral drift and GMM recursion

The target contains 25 bivariate Gaussians on a $5\times5$ grid with covariance $0.01I_2$. Five diagonal modes have probability $0.01$ each; the remaining modes each carry $(1-5\times0.01)/20=0.0475$. In the neutral model, $N=2{,}000$ categorical draws determine the next probability vector. For a mode of current mass $p_t$, its conditional mean remains $p_t$, but its relative standard deviation is 

$$
\frac{\operatorname{SD}(p_{t+1}\mid p_t)}{p_t}
 =\sqrt{\frac{1-p_t}{Np_t}}.
$$

At nominal probabilities, rare and common fluctuations are 22.25% and 10.01%, respectively (Fig. 1). Thus rare modes should be more vulnerable to low-mass crossings, despite zero expected drift.

![Figure 1](figures/revised/F01_target_and_noise.png)

**Figure 1.** Imbalanced target and theoretical relative fluctuations. Marker area in (a) is proportional to component probability. Panel (b) evaluates Eq. (1) at the two nominal masses for $N=2{,}000$.

The GMM resamples observations and re-estimates weights, means and full covariances by expectation maximization [3]. Both processes share initial regional masses from a model fitted to 2,000 real observations. Collapse is the first observed crossing below 10% of generation-one regional mass. Restricted mean survival time (RMST) [4] integrates the survival fraction. We compare five GMM seeds through generation 2,000 against 5,000 neutral paths, and independently validate generations 1--100 with 60 new seeds and 600,000 paths. Neutral ensembles match the GMM sample size for one-sided Monte Carlo testing [5] (Appendix A).

## Class-wise synthetic augmentation

Each generation receives 200 fixed or freshly drawn real observations. Synthetic counts are 0, 200, 800, 1,800 and 3,800; synthetic covariance is scaled by $\lambda\in\{1,.95,.90,.80,.60,.50\}$. Each configuration has five seeds and 2,000 generations. Matched zero-synthetic controls isolate augmentation. For region $A_k$, normalized density error and group relative benefit are 

$$
D_k=\frac{\int_{A_k}|p(x)-q(x)|\,dx}{P(A_k)},\qquad
 B_g=\frac{D_{g,0}-D_{g,\mathrm{aug}}}{D_{g,0}}.
$$

Here $p$ and $q$ are target and fitted densities. Group errors $D_g$ average modes equally, then the final 25 checkpoints (last 500 generations), then seeds. Positive $B_g$ indicates improvement. Direct real-only fits calibrate equivalent sample size (Appendix C).

# Results and discussion

## Stochastic explanation of collapse

Figure 2 shows that rare modes disappear earlier in both models, consistent with Eq. (1). The pilot rare RMST is 182.4 generations under neutral drift and 159.3 under GMM ($p=0.420$); common values are 523.6 and 566.2 ($p=0.891$). The apparent early rare-mode deficit and substantial seed variation motivated independent validation.

![Figure 2](figures/revised/F02_pilot_survival.png)

**Figure 2.** Pilot survival trajectories through generation 2,000 on a logarithmic generation axis. Solid lines are mean survival; orange or teal shading spans the five GMM seeds, and blue-gray shading gives pointwise 95% intervals of five-path null ensemble means. The intervals are not simultaneous bands.

With 60 new seeds, early RMST is 59.02 for neutral drift and 59.60 for GMM ($p=0.619$; Fig. 3). All nine checkpoint means lie inside the pointwise null bands. GMM fitting shows no significant extra early acceleration, but strict equivalence remains unestablished.

![Figure 3](figures/revised/F03_early_validation.png)

**Figure 3.** Independent validation over generations 1–100. (a) The 60-seed GMM mean and matched neutral ensemble mean with pointwise 95% null bands. (b) Distribution of 10,000 neutral ensemble RMSTs, each averaging 60 paths. Of these, 6,185 are no greater than the GMM statistic; the corrected lower-tail probability is $6186/10001$.

## Different utility for rare and common modes

Fixed-data augmentation offers no reliable improvement: two rare-mode estimates are positive but inconclusive, and all 24 common estimates are negative with intervals excluding zero. Under fresh supply, rare modes benefit in 19 of 24 settings versus 15 for common modes (Fig. 4); all positive estimates have paired intervals excluding zero. Four settings yield opposite benefits. At $\lambda=0.8$ with 1,800 synthetic draws, rare error decreases 30.6% while common error increases 25.9%. Their paired 95% intervals exclude zero (Table 1), without multiplicity adjustment. Greater relative gain does not imply lower absolute rare-mode error.

| $\lambda$ | $n_s$ | Rare benefit (CI for $\Delta D$) | Common benefit (CI for $\Delta D$) |
| --- | --- | --- | --- |
| 0.90 | 3,800 | $+19.8\%\;(0.110,0.560)$ | $-40.4\%\;(-0.380,-0.144)$ |
| 0.80 | 1,800 | $+30.6\%\;(0.435,0.600)$ | $-25.9\%\;(-0.184,-0.152)$ |
| 0.60 | 800 | $+27.1\%\;(0.405,0.510)$ | $-22.1\%\;(-0.154,-0.132)$ |
| 0.50 | 800 | $+24.5\%\;(0.327,0.501)$ | $-35.1\%\;(-0.240,-0.216)$ |

**Table 1.** Fresh-data configurations with opposite relative benefits. Entries in parentheses are paired 95% confidence intervals for the absolute error reduction $\Delta D=D_{0}-D_{\mathrm{aug}}$, based on five independent seed pairs. Intervals are unadjusted for multiple comparisons.

![Figure 4](figures/revised/F04_class_benefit.png)

**Figure 4.** Relative benefit (%) against the matched real-only control, by real-data supply and mode group. Positive values indicate lower density error; negative values indicate deterioration. All panels share the asymmetric colour scale centered at zero. Asterisks mark configurations whose unadjusted paired 95% intervals for absolute error reduction contain zero.

## Equivalent sample size and limitations

Real-only calibration uses 50 fits per size at eight sizes from 100 to 12,800. Figure 5 converts fresh-data error to equivalent real sample totals. At $\lambda=0.8$ and 1,800 synthetic draws, these are 405 for rare and 154 for common modes, against a 200-real budget. The bias--variance trade-off may explain the contrast: each rare mode receives two expected real observations versus 9.5 for a common mode. Synthetic history may reduce estimation variability enough to outweigh bias for rare modes. This mechanism remains hypothetical.

![Figure 5](figures/revised/F05_effective_samples.png)

**Figure 5.** Equivalent real sample sizes. (a) Direct real-only mean density error with standard-error bars; the dotted line denotes 200 observations. (b,c) Finite-window equivalent totals from log-size interpolation for fresh augmentation. The outlined cells show the $\lambda=0.8$, $n_s=1{,}800$ example. Asterisks flag failure of the tail-stability screen; N/A denotes no unique in-range calibration match.

Uncertainty arises from the shared initial fit, finite checkpoints, numerical density integration and only five augmentation seeds. The tested grid brackets useful regions rather than establishing continuous thresholds or universal class interactions. Long-term equivalence was not established by the independent early validation.

# Conclusion

The theory and simulations agree that rare modes are more vulnerable to recursive collapse. Neutral drift explains early survival well, with no significant extra GMM acceleration. With fresh real data, rare modes tolerate a broader range of biased synthetic augmentation; identical strategies can help one group while harming the other. This motivates class-adaptive synthetic budgets and sampling dispersion. Future work should vary mixture geometry, initial models and generator families, and confirm benefit boundaries with more independent seeds.

# References

1. S. Alemohammad, J. Casco-Rodriguez, L. Luzi, A. I. Humayun, H. Babaei, D. LeJeune, A. Siahkoohi and R. G. Baraniuk, "Self-Consuming Generative Models Go MAD," *International Conference on Learning Representations (ICLR)*, 2024. <https://arxiv.org/abs/2307.01850>.

2. I. Shumailov, Z. Shumaylov, Y. Zhao, N. Papernot, R. Anderson and Y. Gal, "AI models collapse when trained on recursively generated data," *Nature*, **631**, 755--759, 2024. <https://doi.org/10.1038/s41586-024-07566-y>.

3. A. P. Dempster, N. M. Laird and D. B. Rubin, "Maximum Likelihood from Incomplete Data via the EM Algorithm," *Journal of the Royal Statistical Society: Series B (Methodological)*, **39**(1), 1--22, 1977. <https://doi.org/10.1111/j.2517-6161.1977.tb01600.x>.

4. P. Royston and M. K. B. Parmar, "Restricted mean survival time: an alternative to the hazard ratio for the design and analysis of randomized trials with a time-to-event outcome," *BMC Medical Research Methodology*, **13**, 152, 2013. <https://doi.org/10.1186/1471-2288-13-152>.

5. B. Phipson and G. K. Smyth, "Permutation P-values Should Never Be Zero: Calculating Exact P-values When Permutations Are Randomly Drawn," *Statistical Applications in Genetics and Molecular Biology*, **9**(1), Article 39, 2010. <https://doi.org/10.2202/1544-6115.1585>.

# Appendix A. Neutral stochastic process and collapse inference

## Derivation of the relative fluctuation

Let $\mathbf p_t=(p_{t,1},\dots,p_{t,25})$ be regional probabilities and $X_{t+1,k}$ the number of draws in region $k$ from generation $t$. The neutral process is 

$$
(X_{t+1,1},\dots,X_{t+1,25})\mid\mathbf p_t\sim\mathrm{Multinomial}(N,\mathbf p_t),\qquad
 p_{t+1,k}=X_{t+1,k}/N.
$$

 Marginally, $X_{t+1,k}\sim\mathrm{Binomial}(N,p_{t,k})$. Therefore 

$$
\begin{aligned}
\mathbb E[p_{t+1,k}\mid\mathbf p_t]&=p_{t,k},\\
 \mathrm{Var}(p_{t+1,k}\mid\mathbf p_t)&=\frac{p_{t,k}(1-p_{t,k})}{N},\\
 \mathrm{Cov}(p_{t+1,k},p_{t+1,j}\mid\mathbf p_t)&=-\frac{p_{t,k}p_{t,j}}{N}\quad(k\ne j).
\end{aligned}
$$

 Dividing the conditional standard deviation by $p_{t,k}$ gives Eq. (1). At $N=2{,}000$, the ratio of the relative standard deviations at probabilities $0.01$ and $0.0475$ is approximately 2.22. Zero mass is absorbing in the neutral process, so finite-population fluctuations can eliminate modes even though their unconditional expected masses remain unchanged. The theoretical result predicts vulnerability to downward crossings, not monotonic expected decay of mass.

## Observed survival and Monte Carlo null

The region probabilities of the common fitted generation-one GMM, rather than nominal target weights, initialize both models. Let the common evaluation grid be $\mathcal T_H=\{1,2,5,10,20,40,\dots,H\}$, with $H=100$ or 2,000. For mode $k$ in seed $s$, 

$$
A_{s,k}(t)=\prod_{u\in\mathcal T_H:\,u\le t}\mathbf1\{Q_{s,u}(A_k)\ge0.1 Q_1(A_k)\},\quad
 S_{s,g}(t)=\frac{1}{|g|}\sum_{k\in g} A_{s,k}(t).
$$

 For neutral trajectories, replace $Q_{s,u}(A_k)$ by the simulated categorical mass. First observed collapse is irreversible in this survival definition even if a fitted GMM later restores mass. With observation times $t_i$, the trapezoidal restricted mean survival statistic is 

$$
T_{s,g}(H)=\sum_{i=1}^{m-1}(t_{i+1}-t_i)\frac{S_{s,g}(t_i)+S_{s,g}(t_{i+1})}{2}.
$$

 The one-sided alternative is a smaller mean GMM RMST than under neutral drift. For an experiment with $n$ GMM seeds, simulate $M$ independent groups of $n$ neutral paths from the matched initial vector. Comparing their group means $T_i^0$ to the observed GMM mean $\bar T_G$ gives 

$$
p_{\mathrm{MC}}=\frac{1+\sum_{i=1}^M\mathbf1\{T_i^0\le\bar T_G\}}{M+1}.
$$

 In the exploratory pilot, $n=5$ and $M=1{,}000$; in the independent early experiment, $n=60$ (seeds 5--64) and $M=10{,}000$. The new seeds are not pooled with the exploratory five. The early simulation combines the twenty common probabilities into one remainder category, which leaves the marginal joint law of the five rare counts unchanged. Table 2 summarizes all three tests.

| Group/window | GMM seeds | Neutral | GMM | Null 95% interval | $p_{\mathrm{MC}}$ |
| --- | --- | --- | --- | --- | --- |
| Rare, 1--2000 | 5 | 182.38 | 159.30 | \[72.89,343.66\] | 0.420 |
| Common, 1--2000 | 5 | 523.63 | 566.15 | \[455.64,590.89\] | 0.891 |
| Rare, 1--100 | 60 | 59.02 | 59.60 | \[55.20,62.78\] | 0.619 |

**Table 2.** RMST tests conditional on the generation-one fit. The null intervals describe the simulated group mean, not a confidence interval for the underlying GMM process.

# Appendix B. Recursive GMM and programming procedure

The known target density is 

$$
p(x)=\sum_{k=1}^{25}w_k\mathcal N(x;\mu_k,0.01I_2),\qquad
 \{\mu_k\}=\{-2,-1,0,1,2\}^2.
$$

 The five diagonal weights are $0.01$, and normalization allocates the remaining $0.95$ equally among twenty modes. The shared first-generation model fits 2,000 independent target observations. At each subsequent generation, sample from the previous GMM with label $Z_i\sim\mathrm{Categorical}(\boldsymbol\pi_t)$ and 

$$
X_i=\mu_{t,Z_i}+\sqrt{\lambda}\,L_{t,Z_i}z_i,\qquad
 z_i\sim\mathcal N(0,I_2),\quad L_{t,k}L_{t,k}^{\mathsf T}=\Sigma_{t,k}.
$$

 The conditional covariance is consequently $\lambda\Sigma_{t,Z_i}$. Mixture weights and centers remain unchanged during sampling; all parameters are subsequently refitted. Within each seed, the fixed pool contains 200 independently drawn target observations, reused after generation one. Fresh real observations are independently redrawn each generation and shared by the matched control; the Fixed/Fresh pools coincide at generation two for that seed.

For observations $x_i$, the EM responsibilities and updates [3] are 

$$
\begin{aligned}
r_{ik}&=\frac{\pi_k\mathcal N(x_i;\mu_k,\Sigma_k)}{\sum_j\pi_j\mathcal N(x_i;\mu_j,\Sigma_j)},\qquad N_k=\sum_i r_{ik},\\
 \pi_k^{\mathrm{new}}&=N_k/n,\qquad \mu_k^{\mathrm{new}}=\frac{1}{N_k}\sum_i r_{ik}x_i,\\
 \Sigma_k^{\mathrm{new}}&=\frac{1}{N_k}\sum_i r_{ik}(x_i-\mu_k^{\mathrm{new}})(x_i-\mu_k^{\mathrm{new}})^{\mathsf T}+10^{-6}I_2.
\end{aligned}
$$

 The covariance ridge prevents numerical degeneracy. Training uses 25 full-covariance components, three k-means initializations (highest fitted likelihood selected), at most 300 EM iterations and tolerance $10^{-4}$. A fixed Python seed identifies separate deterministic streams for training draws and EM initialization at each generation. CPU k-means and batched float64 CUDA EM retain the same statistical recipe.

| Regime | Real per generation | Synthetic per generation | Covariance scale |
| --- | --- | --- | --- |
| Collapse | 0 | 2,000 | 1 |
| Fixed augmentation | Same pool of 200 | 0, 200, 800, 1,800, 3,800 | 1, .95, .90, .80, .60, .50 |
| Fresh augmentation | New 200 | 0, 200, 800, 1,800, 3,800 | 1, .95, .90, .80, .60, .50 |

**Table 3.** Training design after generation one. Synthetic draws use the predecessor fit; the covariance scale applies only to synthetic observations.

Each positive synthetic budget combines with six scales, giving 24 conditions per supply regime plus a zero-synthetic control (Table 3). For each seed and condition: initialize the common first fit, prepare real and synthetic draws, fit the next GMM, evaluate on shared checkpoints, then repeat. Checkpoints preserve model parameters and metrics; interrupted runs can resume with deterministic generation-indexed random streams.

# Appendix C. Density error, paired benefit and calibration

## Population evaluation

The 25 fixed regions $A_k$ are nearest-center Cartesian cells, separated at grid midpoints; the outer boundaries are unbounded. This definition avoids label switching when fitted components merge or move. Write $P_k=\int_{A_k}p$, $Q_k=\int_{A_k}q$, and $O_k=P_k^{-1}\int_{A_k}\min(p,q)$. From $|p-q|=p+q-2\min(p,q)$, 

$$
D_k = 1+Q_k/P_k-2O_k.
$$

 Region mass uses 80-point Gauss--Legendre quadrature of the bivariate normal CDF. The overlap uses 2,048 fixed, independently generated scrambled Sobol reference points from $p(x\mid A_k)$, estimating $O_k=\mathbb E_{p(\cdot\mid A_k)}[\min(1,q(X)/p(X))]$. The estimate is clipped to exact population bounds $0\le O_k\le\min(1,Q_k/P_k)$. This is an evaluation of fitted population densities, not an empirical nearest-neighbor score. Numerical integration is finite, so it is an approximation rather than an exact density-error computation.

Rare and common errors are equal-weight averages over their respective regions, $D_g(t)=|g|^{-1}\sum_{k\in g}D_k(t)$. The overall density error weights each region by true mass, $D_{\mathrm{overall}}=\sum_k P_k D_k$, which equals the global $L_1$ error. Figure 6 gives the supplementary overall result; its probability weighting can obscure changes specific to rare modes.

## Matched comparisons and effective sample size

Let $\bar D_{s,g,0}$ and $\bar D_{s,g,\mathrm{aug}}$ be the seed-level means of group errors at the 25 checkpoints $t=1520,1540,\dots,2000$. Define the paired reduction $\Delta_{s,g}=\bar D_{s,g,0}-\bar D_{s,g,\mathrm{aug}}$. Our reported relative benefit is $\overline\Delta_g/\bar D_{g,0}$, where the bars denote seed means, not the mean of individual ratios. We estimate an unadjusted paired interval for the absolute reduction, 

$$
\overline\Delta_g\pm t_{0.975,4}\,s_{\Delta_g}/\sqrt 5.
$$

 Only five seed-level differences are independent; treating all modes and time points as independent would understate uncertainty. These intervals are descriptive class-wise comparisons, not simultaneous bounds or an interaction test across the parameter grid.

For calibration, fit 50 direct real-only models at each sample size: 100, 200, 400, 800, 1,600, 3,200, 6,400 and 12,800. Let $d_g(n)$ be the mean density error. For a unique in-range crossing $d_g(n_a)\ge D_g\ge d_g(n_b)$ (or the reverse direction), interpolate: 

$$
\log n_{\mathrm{eq}}=\log n_a+\frac{D_g-d_g(n_a)}{d_g(n_b)-d_g(n_a)}\bigl(\log n_b-\log n_a\bigr).
$$

 The quantity is the equivalent *total* real-only training size; comparing it with the actual 200-real budget shows relative utility. Nonunique or out-of-range matches are not extrapolated. An estimate is flagged when any seed fails the finite-tail stability screen $|D_{\mathrm{first\ half}}-D_{\mathrm{second\ half}}|/D_{\mathrm{tail}}\le0.2$. Passing the screen does not prove stationarity. The highlighted pair in Fig. 5 passes in both groups.

## Reproducibility and supplementary results

The implementation uses `code/run_rare_study.py`, `code/rare_metrics.py`, `code/gmm_experiment_common.py` and `code/run_collapse_validation.py`. Manifests record initial-model and target hashes, parameters, seeds and observation schedules. The report's figures use the saved pilot, matched augmentation and calibration summaries. The figure builder checks 540 raw regional-mass checkpoints against the 60 early trajectories and reproduces their neutral test with RNG seed 83772. Six numerical unit tests pass, covering identity, missing modes, shape contraction, correlated regional probabilities, matched real-data supply and calibration interpolation. No new GMM training enters this report; incomplete long-run validation is excluded.

![Figure 6](figures/revised/FA1_overall_benefit.png)

**Figure 6.** Supplementary overall relative benefits for Fixed and Fresh data. The colour and confidence-interval conventions match Fig. 4. Unlike the rare/common panels, the overall error uses target probability weights.
