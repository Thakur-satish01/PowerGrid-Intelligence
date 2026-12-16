# Mathematical Foundations — PowerGrid Intelligence

This reference consolidates all mathematical formulations implemented across Modules 1–7.

---

## 1. Hourly Power Aggregation & Energy Accounting

Each raw 15-minute observation $P_{m, q}$ represents average active power ($\text{kW}$) over $\Delta t = 0.25\text{ h}$. For an hour-ending interval $(t - 1\text{h}, t]$ with four valid quarter-hour readings $q \in \{1, 2, 3, 4\}$:
$$\bar{P}_{m, t} = \frac{1}{4}\sum_{q=1}^{4} P_{m, q}\text{ kW}, \qquad E_{m, t} = \sum_{q=1}^{4} P_{m, q}\cdot 0.25\text{ h} = \bar{P}_{m, t}\text{ kWh}$$
Summing raw $\text{kW}$ values instead of averaging would overestimate load by $4\times$. Any bucket with valid count $< 4$ is set to `NaN` (`SQL NULL`).

---

## 2. Cyclical Calendar Encoding & Autocorrelation

### Cyclical Unit-Circle Mapping
For a periodic integer $x \in \{0, \dots, P - 1\}$ with period $P \in \{24, 7, 12\}$:
$$x_{\sin} = \sin\!\left(\frac{2\pi x}{P}\right), \qquad x_{\cos} = \cos\!\left(\frac{2\pi x}{P}\right)$$
This guarantees unit norm ($x_{\sin}^2 + x_{\cos}^2 = 1$), injective angle recovery ($\operatorname{atan2}(x_{\sin}, x_{\cos})$), and wrap-around continuity ($\| \phi(23) - \phi(0) \|_2 = \| \phi(0) - \phi(1) \|_2$).

### Grid-Aligned Autocorrelation
On a meter's uniform hourly grid with invalid targets masked to `NaN`, the lag-$k$ sample autocorrelation over pairs $(y_t, y_{t-k})$ where both are valid is:
$$\operatorname{ACF}(k) = \frac{\sum_{t \in \mathcal{P}_k}(y_t - \bar{y})(y_{t-k} - \bar{y}')}{\sqrt{\sum_{t \in \mathcal{P}_k}(y_t - \bar{y})^2}\sqrt{\sum_{t \in \mathcal{P}_k}(y_{t-k} - \bar{y}')^2}}$$
Preserving `NaN`s ensures $k$ always denotes $k$ real clock hours ($k \in \{1, 24, 48, 168\}$).

---

## 3. One-Hour-Ahead Forecasting Objective & XGBoost Mathematics

### Supervised Task
At origin $t - 1\text{h}$, learn $f(\mathbf{x}_{m, t}) \approx y_{m, t} \in \mathbb{R}_{\ge 0}$ using 34 causal features $\mathbf{x}_{m, t}$ (`meter_code`, calendar/cyclical terms from $t - 1\text{h}$, lags $\{1,2,3,6,12,24,48,72,168\}$, and `shift(1)` rolling stats), followed by physical clipping $\hat{y}_{m, t} = \max(0.0, f(\mathbf{x}_{m, t}))$.

### Regularized Objective & Second-Order Taylor Expansion
XGBoost trains an additive ensemble $\hat{y}_i^{(K)} = \sum_{k=1}^{K} \eta f_k(\mathbf{x}_i)$ minimizing at step $t$:
$$\mathcal{L}^{(t)} = \sum_{i=1}^{n} \ell\!\left(y_i, \hat{y}_i^{(t-1)} + f_t(\mathbf{x}_i)\right) + \Omega(f_t), \qquad \Omega(f) = \gamma T + \alpha \sum_{j=1}^{T}|w_j| + \frac{1}{2}\lambda \sum_{j=1}^{T}w_j^2$$
Expanding $\ell$ to second order around $\hat{y}_i^{(t-1)}$ and dropping constants:
$$\tilde{\mathcal{L}}^{(t)} = \sum_{i=1}^{n}\left[ g_i f_t(\mathbf{x}_i) + \frac{1}{2}h_i f_t(\mathbf{x}_i)^2 \right] + \gamma T + \alpha\sum_{j=1}^{T}|w_j| + \frac{1}{2}\lambda\sum_{j=1}^{T}w_j^2$$
where **first-order gradient** and **second-order Hessian** are:
$$g_i = \frac{\partial \ell(y_i, \hat{y})}{\partial \hat{y}}\Big|_{\hat{y}=\hat{y}_i^{(t-1)}}, \qquad h_i = \frac{\partial^2 \ell(y_i, \hat{y})}{\partial \hat{y}^2}\Big|_{\hat{y}=\hat{y}_i^{(t-1)}}$$
For `objective="reg:squarederror"`, $\ell(y, \hat{y}) = \frac{1}{2}(y - \hat{y})^2 \implies g_i = \hat{y}_i^{(t-1)} - y_i$ and $h_i = 1$.

### Optimal Leaf Weights & Split Gain
Grouping observations in leaf $j$ ($I_j = \{i : q(\mathbf{x}_i) = j\}$) with $G_j = \sum_{i \in I_j} g_i$ and $H_j = \sum_{i \in I_j} h_i$, minimizing over $w_j$ yields (with L1 soft-thresholding $S_\alpha(G_j) = \operatorname{sign}(G_j)\max(0, |G_j| - \alpha)$):
$$w_j^* = -\frac{S_\alpha(G_j)}{H_j + \lambda}, \qquad \tilde{\mathcal{L}}^{(t)} = -\frac{1}{2}\sum_{j=1}^{T}\frac{S_\alpha(G_j)^2}{H_j + \lambda} + \gamma T$$
Splitting a node into Left ($L$) and Right ($R$) produces **Split Gain**:
$$\operatorname{Gain} = \frac{1}{2}\left[\frac{S_\alpha(G_L)^2}{H_L + \lambda} + \frac{S_\alpha(G_R)^2}{H_R + \lambda} - \frac{S_\alpha(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma$$
Constraints such as `min_child_weight` require $H_L \ge w_{\min}$ and $H_R \ge w_{\min}$.

---

## 4. Forecasting Evaluation Metrics

Let $e_i = y_i - \hat{y}_i$ be the signed residual (`actual - predicted`):
- **MAE:** $\frac{1}{n}\sum_{i=1}^{n}|e_i|$ (kW; includes valid `0.0 kW` observations).
- **RMSE:** $\sqrt{\frac{1}{n}\sum_{i=1}^{n} e_i^2}$ (kW; emphasizes large errors).
- **WAPE:** $\frac{\sum_{i=1}^{n}|e_i|}{\sum_{i=1}^{n}|y_i|}\times 100\%$ (volume-weighted percentage error).
- **Positive-Load MAPE:** $\frac{100}{|I_+|}\sum_{i \in I_+}\frac{|e_i|}{y_i}$ where $I_+ = \{i : y_i > 0\}$ (no arbitrary $\epsilon$; undefined if $|I_+|=0$).
- **Coefficient of Determination ($R^2$):** $1 - \frac{\sum_{i=1}^{n} e_i^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}$ (undefined if $\operatorname{Var}(y)=0$).
- **Mean Signed Error:** $\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)$ (positive = under-prediction, negative = over-prediction).

---

## 5. Isolation Forest Anomaly Scoring

For an isolation tree grown on a random subsample of size $\psi$ (`max_samples = 512`), let $h(\mathbf{x})$ be the path length from root to isolating leaf. Normalizing by the expected path length of an unsuccessful BST search:
$$c(\psi) = 2H(\psi - 1) - \frac{2(\psi - 1)}{\psi}, \qquad H(k) \approx \ln(k) + 0.5772156649$$
the anomaly score across $t = 200$ trees is:
$$s(\mathbf{x}, \psi) = 2^{-\frac{E[h(\mathbf{x})]}{c(\psi)}} \in (0, 1]$$
Scikit-learn's `score_samples(X)` returns $-s(\mathbf{x}, \psi)$; therefore we define `if_score = -model.score_samples(X)` so higher scores strictly denote stronger anomaly candidates.

---

## 6. Per-Meter Median, MAD & Modified Z-Score

To resist outlier masking during detector fitting (`Jan–Mar 2014`), we compute per-meter Median and Median Absolute Deviation (MAD):
$$\tilde{r}_m = \operatorname{median}(r_{m, \text{fit}}), \qquad \operatorname{MAD}_m = \operatorname{median}(|r_{m, \text{fit}} - \tilde{r}_m|)$$
Using the Gaussian consistency factor $1 / \Phi^{-1}(0.75) \approx 1.4826$ (equivalently $0.6745 = 1 / 1.4826$) and a positive scale floor $\delta_{\text{floor}} = \max(10^{-4}, \, 0.05 \min_{\text{MAD}>0}\text{MAD}_m)$ learned strictly on fitting data:
$$Z_{\text{rob}, t} = \frac{r_t - \tilde{r}_m}{1.4826 \cdot \max(\operatorname{MAD}_m, \, \delta_{\text{floor}})}$$
Stage-2 validation gates Stage-1 candidate alerts via:
$$\text{Validated}_t = \mathbb{I}\!\left(\text{if\_score}_t \ge \tau_{\text{IF}}\right) \land \mathbb{I}\!\left(|Z_{\text{rob}, t}| \ge \tau_{Z}\right), \qquad (\tau_{\text{IF}} = 0.589059, \; \tau_Z = 4.0)$$

---

## 7. Anomaly Classification & Calibration Metrics

- **Precision:** $\frac{TP}{TP + FP}$, **Recall:** $\frac{TP}{TP + FN}$, **$F_1$:** $\frac{2PR}{P + R}$, **FPR:** $\frac{FP}{FP + TN}$.
- **PR-AUC:** Average precision across all continuous `if_score` thresholds (`average_precision_score`).
- **False Alarm Reduction (FAR):** $\frac{FP_{\text{base}} - FP_{\text{opt}}}{FP_{\text{base}}} \times 100\%$.
- **Recall Difference:** $(\text{Recall}_{\text{opt}} - \text{Recall}_{\text{base}}) \times 100\text{ pp}$.
- **Bayes Base-Rate Relationship:** At low prevalence $\pi = 0.01$:
  $$\text{Precision} = \frac{\pi \cdot \text{Recall}}{\pi \cdot \text{Recall} + (1 - \pi)\cdot \text{FPR}}$$
  explaining why $\text{FPR} = 0.02374$ with $\text{Recall} = 0.8923$ yields $\text{Precision} \approx 27.53\%$ rather than $\ge 89\%$.
