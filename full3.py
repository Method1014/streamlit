import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import matplotlib
from sklearn.impute import SimpleImputer
from sklearn.utils import resample
from collections import Counter
import statsmodels.api as sm
from patsy.highlevel import dmatrix
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import multivariate_logrank_test
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve
from joblib import Parallel, delayed
import seaborn as sns


st.set_page_config(page_title="Systemic FI-M Survival Analysis System", layout="wide")

@st.cache_resource(show_spinner=False)
def build_systemic_pipeline():

    # Step 1: Data Loading & Preprocessing (No Data Leakage)
    try:
        df_raw = pd.read_csv('data0.csv')
        nmr_info = pd.read_excel('NMR Information.xlsx')
    except:
        st.error("Missing core files: data0.csv or NMR Information.xlsx - ALL.csv")
        return None

    covariates = ['age', 'sex', 'bmi', 'ses', 'nosmoking', 'sleeph']

    df_raw = df_raw.dropna(subset=['death', 'follow']+ covariates)
    if df_raw['sex'].dtype.name in ['category', 'object']:
        df_raw['sex'] = df_raw['sex'].astype(str).str.lower().map({'male': 1, 'female': 0})
    if df_raw['nosmoking'].dtype.name in ['category', 'object']:
        df_raw['nosmoking'] = df_raw['nosmoking'].astype(str).str.lower().map({'yes': 1, 'no': 0})
    if df_raw['sleeph'].dtype.name in ['category', 'object']:
        df_raw['sleeph'] = df_raw['sleeph'].astype(str).str.lower().map({'yes': 1, 'no': 0})

    df_raw['sex'] = df_raw['sex'].astype(float)
    df_raw['nosmoking'] = df_raw['nosmoking'].astype(float)
    df_raw['sleeph'] = df_raw['sleeph'].astype(float)

    available_metas = [m for m in nmr_info['name'].tolist() if m in df_raw.columns]

    group_labels = {
        'amino': 'Amino Acids',
        'infla': 'Inflammation',
        'lipid': 'Base Lipids',
        'fatty': 'Fatty Acids',
        'lipop': 'Lipoproteins'
    }

    df_discovery, df_validation = train_test_split(df_raw, test_size=0.3, random_state=42)
    # st.write(f"训练集人数: {len(df_discovery)}")
    # st.write(f"验证集人数: {len(df_validation)}")

    for col in available_metas:
        l_b, u_b = df_discovery[col].quantile(0.01), df_discovery[col].quantile(0.99)
        df_discovery[col] = df_discovery[col].clip(l_b, u_b)
        df_validation[col] = df_validation[col].clip(l_b, u_b)

    imputer = SimpleImputer(strategy='median').fit(df_discovery[available_metas])
    df_discovery[available_metas] = imputer.transform(df_discovery[available_metas])
    df_validation[available_metas] = imputer.transform(df_validation[available_metas])


    # Step 2: Systemic Feature Selection (Cox-LASSO)
    forced_lipids = ['Total_C', 'Total_TG', 'LDL_C', 'HDL_C']

    def run_single_lasso(df_sub, g_list):
        try:
            c_lasso = CoxPHFitter(penalizer=0.1, l1_ratio=1.0).fit(df_sub, 'follow', 'death')
            return [f for f, c in c_lasso.params_.items() if c != 0]
        except:
            return []

    stable_features = []
    for g in nmr_info['group1'].unique():
        g_list = [m for m in nmr_info[nmr_info['group1'] == g]['name'].tolist() if
                  m in available_metas and m not in forced_lipids]
        if not g_list: continue

        results = Parallel(n_jobs=-1)(
            delayed(run_single_lasso)(
                resample(df_discovery[g_list + ['follow', 'death']], n_samples=5000, random_state=i),
                g_list
            ) for i in range(50)
        )

        counts = Counter([item for sublist in results for item in sublist])
        stable_features.extend([feat for feat, count in counts.most_common(5)])

    final_metas = list(set(forced_lipids + stable_features))


    # Step 3: Deficit Rules & FI-M Calculation
    thresholds, directions, rules_log = {}, {}, []

    for m in final_metas:
        c_dir = CoxPHFitter().fit(df_discovery[[m, 'follow', 'death']], 'follow', 'death')
        d = 1 if c_dir.params_[m] > 0 else -1
        t = df_discovery[m].quantile(0.8 if d == 1 else 0.2)
        txt = f"Top 20% Risk (> {t:.2f})" if d == 1 else f"Bottom 20% Risk (< {t:.2f})"

        thresholds[m], directions[m] = t, d
        group_name = group_labels.get(nmr_info[nmr_info['name'] == m]['group1'].iloc[0], 'Other')
        rules_log.append({"Biomarker": m, "System Category": group_name, "Deficit Criterion (Z-score)": txt})

    def calc_fim(df):
        hits = np.zeros(len(df))
        for m in final_metas:
            hits += (df[m] > thresholds[m]).astype(int) if directions[m] == 1 else (df[m] < thresholds[m]).astype(int)
        return hits / len(final_metas)

    df_discovery['FI_M'] = calc_fim(df_discovery)
    df_validation['FI_M'] = calc_fim(df_validation)


    # Step 4: Model Training & Discrimination Metrics
    cph_base = CoxPHFitter().fit(df_validation[covariates + ['follow', 'death']], 'follow', 'death')
    cph_full = CoxPHFitter().fit(df_validation[covariates + ['FI_M', 'follow', 'death']], 'follow', 'death')

    metrics = {
        "C_index_Base": cph_base.concordance_index_,
        "C_index_Full": cph_full.concordance_index_,
        "Delta_C": cph_full.concordance_index_ - cph_base.concordance_index_
    }

    xgb_m = xgb.train({'objective': 'survival:cox'}, xgb.DMatrix(df_discovery[covariates + ['FI_M']].astype(float),
                                                                 label=np.where(df_discovery['death'] == 1,
                                                                                df_discovery['follow'],
                                                                                -df_discovery['follow'])),
                      num_boost_round=100)

    explainer = shap.TreeExplainer(xgb_m)
    shap_v = explainer(df_validation[covariates + ['FI_M']])
    base_v = df_validation[covariates + final_metas].median().to_dict()

    return df_validation, rules_log, thresholds, directions, shap_v, xgb_m, explainer, base_v, covariates, final_metas, metrics

# UI Rendering
res = build_systemic_pipeline()
if res:
    df_v, r_log, th_d, dir_d, s_v, model, exp_m, b_v, covs, f_metas, stats = res

    st.title("Systemic FI-M Survival Prediction & Validation Platform")

    t1, t2, t3, t4 = st.tabs(
        ["📊 Index Construction", "📈 Discrimination & Survival", "🎯 Attribution Model", "🎛️ Simulator"])

    with t1:
        st.subheader("Metabolic Deficit Criteria (Discovery Set)")
        st.markdown(
            "All biomarkers, including key lipids, utilize the 80th or 20th percentile threshold derived via univariate Cox regression. This standardizes deficit definitions across Z-score normalized data.")
        st.dataframe(pd.DataFrame(r_log).sort_values("System Category"), use_container_width=True, hide_index=True)

        st.subheader("Model Discrimination Metrics (C-index)")
        col1, col2, col3 = st.columns(3)
        col1.metric("Base Model (Covariates only)", f"{stats['C_index_Base']:.3f}")
        col2.metric("Full Model (+ FI-M)", f"{stats['C_index_Full']:.3f}")
        col3.metric("Incremental Value (Delta C)", f"+{stats['Delta_C']:.3f}")

    with t2:
        st.subheader("📊 代谢脆弱性指数 (FI-M) 的人群分布")
        st.markdown("该直方图显示了验证集中受试者代谢赤字的累积分布情况，虚线代表划分 Q1-Q4 组的四分位数。")

        q1 = df_v['FI_M'].quantile(0.25)
        q2 = df_v['FI_M'].quantile(0.50)
        q3 = df_v['FI_M'].quantile(0.75)

        fig_dist, ax_dist = plt.subplots(figsize=(10, 5))
        sns.histplot(df_v['FI_M'], bins=30, kde=True, color='#4C72B0', alpha=0.6, ax=ax_dist)
        ax_dist.axvline(q1, color='#55A868', linestyle='--', label=f'Q1 (25%): {q1:.2f}')
        ax_dist.axvline(q2, color='#F28E2B', linestyle='--', label=f'Median: {q2:.2f}')
        ax_dist.axvline(q3, color='#C44E52', linestyle='--', label=f'Q3 (75%): {q3:.2f}')
        ax_dist.set_title("Distribution of FI-M in Validation Set")
        ax_dist.set_xlabel("FI-M Score (Proportion of Deficits)")
        ax_dist.set_ylabel("Count")
        ax_dist.legend()
        ylim = ax_dist.get_ylim()[1]
        ax_dist.text(q1 / 2, ylim * 0.1, 'Q1\n(Robust)', ha='center', weight='bold')
        ax_dist.text((q3 + df_v['FI_M'].max()) / 2, ylim * 0.1, 'Q4\n(Frail)', ha='center', weight='bold')
        st.pyplot(fig_dist)

        st.subheader("2. Validation Set Survival Trajectories (Kaplan-Meier)")
        df_v['Group'] = pd.qcut(df_v['FI_M'], q=4, labels=['Q1 (Robust)', 'Q2', 'Q3', 'Q4 (Frail)'])
        fig_km, ax_km = plt.subplots(figsize=(10, 6))
        kmf = KaplanMeierFitter()
        for g in sorted(df_v['Group'].unique()):
            idx = df_v['Group'] == g
            kmf.fit(df_v['follow'][idx], df_v['death'][idx], label=f"{g}")
            kmf.plot_survival_function(ax=ax_km)

        ax_km.set_xlabel("Follow-up Time")
        ax_km.set_ylabel("Cumulative Survival Probability")
        ax_km.set_title(
            f"Log-rank P-value: {multivariate_logrank_test(df_v['follow'], df_v['Group'], df_v['death']).p_value:.4e}")
        st.pyplot(fig_km)

        st.subheader("3. Independent Risk Assessment (Cox Proportional Hazards)")

        # 1. 拟合模型
        cph = CoxPHFitter().fit(df_v[['follow', 'death', 'FI_M', 'age', 'sex', 'ses', 'bmi', 'nosmoking', 'sleeph']],
                                'follow', 'death')

        # 2. 稳健提取置信区间
        # 提取 log(HR) 尺度的置信区间
        ci_df = cph.confidence_intervals_

        # 构建展示表格
        disp_df = cph.summary[['exp(coef)', 'p']].copy()
        disp_df['95% CI Lower'] = np.exp(ci_df.iloc[:, 0])
        disp_df['95% CI Upper'] = np.exp(ci_df.iloc[:, 1])
        st.dataframe(disp_df[['exp(coef)', '95% CI Lower', '95% CI Upper', 'p']])

        # 3. 计算每增加 10% (0.1单位) FI-M 的 HR 及其 95% CI
        beta_fim = cph.params_['FI_M']
        # 提取 FI_M 对应的 log 尺度置信区间
        ci_lower_log = ci_df.loc['FI_M'].iloc[0]
        ci_upper_log = ci_df.loc['FI_M'].iloc[1]

        hr_01 = np.exp(beta_fim * 0.1)
        hr_01_l = np.exp(ci_lower_log * 0.1)
        hr_01_u = np.exp(ci_upper_log * 0.1)

        p_val = cph.summary.loc['FI_M', 'p']
        p_txt = f"< 0.001" if p_val < 0.001 else f"= {p_val:.3f}"

        st.success(
            f"**Key Result**: 在独立验证集中，FI-M 指数每增加 10% (0.1单位)，全因死亡风险显著增加 {(hr_01 - 1) * 100:.1f}% "
            f"(HR = {hr_01:.2f}, 95% CI: {hr_01_l:.2f}–{hr_01_u:.2f}, P {p_txt})。")

        st.divider()
        st.subheader("4. Bootstrap C-index Validation (B=100)")


        @st.cache_data(show_spinner=False)
        def bootstrap_cindex(_df, features, n_boot=100):
            c_vals = []
            success_count = 0

            for seed in range(n_boot):
                sample = _df.sample(frac=1.0, replace=True, random_state=seed).reset_index(drop=True)

                try:
                    # 加入微小的 penalizer=0.01
                    # 防止抽样导致个别变量方差为0引发矩阵奇异(Singular Matrix)，进而导致系数归零
                    cph_boot = CoxPHFitter(penalizer=0.01)
                    cph_boot.fit(sample[features + ['follow', 'death']], duration_col='follow', event_col='death')

                    c_vals.append(cph_boot.concordance_index_)
                    success_count += 1
                except Exception as e:
                    # 静默跳过无法收敛的极端抽样批次
                    pass

            if success_count == 0:
                return 0.500, 0.500, 0.500

            arr = np.array(c_vals)
            return arr.mean(), np.percentile(arr, 2.5), np.percentile(arr, 97.5)

        features_full = covs + ['FI_M']
        features_base = covs

        mean_f, lo_f, hi_f = bootstrap_cindex(df_v, features_full)
        mean_b, lo_b, hi_b = bootstrap_cindex(df_v, features_base)

        col_b1, col_b2, col_b3 = st.columns(3)
        col_b1.metric("Base Model C-index", f"{mean_b:.3f}", help=f"95% CI: [{lo_b:.3f}, {hi_b:.3f}]")
        col_b2.metric("Full Model C-index", f"{mean_f:.3f}", help=f"95% CI: [{lo_f:.3f}, {hi_f:.3f}]")
        col_b3.metric("ΔC (Bootstrap)", f"+{mean_f - mean_b:.3f}")

        st.caption(f"Base 95% CI: [{lo_b:.3f}–{hi_b:.3f}] | Full 95% CI: [{lo_f:.3f}–{hi_f:.3f}]")


        # 5. 校准曲线 (预测风险 vs 实际观测)
        st.divider()
        st.subheader("5. Calibration Curve (Predicted vs. Observed Risk)")

        @st.cache_data(show_spinner=False)
        def make_calibration(_df, features, n_bins=10):
            cph_cal = CoxPHFitter().fit(_df[features + ['follow', 'death']], 'follow', 'death')
            lp = cph_cal.predict_partial_hazard(_df[features])
            lp_norm = (lp - lp.min()) / (lp.max() - lp.min())

            bins = pd.qcut(lp_norm, q=n_bins, labels=False, duplicates='drop')
            pred_mid, obs_rate = [], []
            for b in sorted(bins.unique()):
                mask = bins == b
                pred_mid.append(lp_norm[mask].mean())
                obs_rate.append(_df.loc[mask, 'death'].mean())
            return np.array(pred_mid), np.array(obs_rate)

        pred_x, obs_y = make_calibration(df_v, features_full)

        fig_cal, ax_cal = plt.subplots(figsize=(6, 5))
        ax_cal.plot([0, 1], [0, 1], 'k--', lw=1, label='Perfect calibration')
        ax_cal.scatter(pred_x, obs_y, color='#2196F3', s=60, zorder=3, label='Observed (decile bins)')
        ax_cal.plot(pred_x, obs_y, color='#2196F3', alpha=0.4)
        ax_cal.set_xlabel("Mean Predicted Relative Risk (normalised)")
        ax_cal.set_ylabel("Observed Mortality Rate in Bin")
        ax_cal.legend()
        st.pyplot(fig_cal)

        # 6. Youden 最佳截断点寻找
        st.divider()
        st.subheader("6. Data-Driven Risk Stratification (Youden Optimal Cutpoint)")

        @st.cache_data(show_spinner=False)
        def find_youden_cut(_df):
            fpr, tpr, thresholds = roc_curve(_df['death'], _df['FI_M'])
            youden = tpr - fpr
            best_idx = np.argmax(youden)
            return thresholds[best_idx], fpr, tpr, np.trapz(tpr, fpr)

        best_cut, fpr, tpr, auc_val = find_youden_cut(df_v)

        below_cut = df_v.loc[df_v['FI_M'] < best_cut, 'FI_M']
        mid_cut = below_cut.median() if len(below_cut) > 0 else best_cut / 2

        def assign_tier(score):
            if score >= best_cut: return 'High Risk'
            elif score >= mid_cut: return 'Moderate Risk'
            else: return 'Low Risk'

        df_v['RiskTier'] = df_v['FI_M'].apply(assign_tier)

        fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
        ax_roc.plot(fpr, tpr, color='#E91E63', lw=2, label=f'AUC = {auc_val:.3f}')
        ax_roc.plot([0, 1], [0, 1], 'k--', lw=1)
        ax_roc.scatter(fpr[np.argmax(tpr - fpr)], tpr[np.argmax(tpr - fpr)], color='red', s=80, zorder=4, label=f'Youden cut = {best_cut:.3f}')
        ax_roc.set_xlabel("1 - Specificity (FPR)")
        ax_roc.set_ylabel("Sensitivity (TPR)")
        ax_roc.legend()
        st.pyplot(fig_roc)

        tier_counts = df_v['RiskTier'].value_counts()
        col_r1, col_r2, col_r3 = st.columns(3)
        col_r1.metric(f"Low Risk (FI-M < {mid_cut:.3f})", f"n = {tier_counts.get('Low Risk', 0):,}")
        col_r2.metric(f"Moderate ({mid_cut:.3f}–{best_cut:.3f})", f"n = {tier_counts.get('Moderate Risk', 0):,}")
        col_r3.metric(f"High Risk (FI-M ≥ {best_cut:.3f})", f"n = {tier_counts.get('High Risk', 0):,}")


        # 7. KM 绝对生存率计算
        st.divider()
        st.subheader("7. Kaplan-Meier by Risk Tier (Absolute Survival)")

        fig_km2, ax_km2 = plt.subplots(figsize=(10, 6))
        kmf2 = KaplanMeierFitter()
        colors = {'Low Risk': '#4CAF50', 'Moderate Risk': '#FF9800', 'High Risk': '#F44336'}
        abs_surv_rows = []

        timepoints = [5, 10]
        tp_labels  = ['5-year', '10-year']

        for tier in ['Low Risk', 'Moderate Risk', 'High Risk']:
            mask = df_v['RiskTier'] == tier
            if mask.sum() > 0:
                kmf2.fit(df_v.loc[mask, 'follow'], df_v.loc[mask, 'death'], label=f"{tier} (n={mask.sum():,})")
                kmf2.plot_survival_function(ax=ax_km2, color=colors[tier], ci_show=True)

                row = {'Risk Tier': tier, 'N': int(mask.sum()), 'Death Rate (%)': f"{df_v.loc[mask, 'death'].mean()*100:.1f}%"}
                for tp, lbl in zip(timepoints, tp_labels):
                    try:
                        row[f'{lbl} Survival'] = f"{kmf2.predict(tp)*100:.1f}%"
                    except:
                        row[f'{lbl} Survival'] = 'N/A'
                abs_surv_rows.append(row)

        lr_p = multivariate_logrank_test(df_v['follow'], df_v['RiskTier'], df_v['death']).p_value
        ax_km2.set_title(f"KM Survival Curves by Risk Tier  (Log-rank p = {lr_p:.2e})")
        st.pyplot(fig_km2)

        st.dataframe(pd.DataFrame(abs_surv_rows), use_container_width=True, hide_index=True)


    with t3:
        st.subheader("Global Risk Attribution (SHAP Summary Plot)")
        fig_s, ax_s = plt.subplots()
        shap.summary_plot(s_v, df_v[covs + ['FI_M']], show=False)
        st.pyplot(fig_s)

        st.subheader("FI-M Risk Trend Continuum (Restricted Cubic Splines)")
        knots = np.nanpercentile(df_v['FI_M'], [5, 27.5, 50, 72.5, 95])
        formula = f"bs(x, knots={tuple(knots[1:-1])}, degree=3, include_intercept=False)"
        x_rcs = dmatrix(formula, {"x": df_v['FI_M']}, return_type='dataframe')
        model_rcs = sm.Logit(df_v['death'], sm.add_constant(x_rcs)).fit(disp=0)

        x_rng = np.linspace(df_v['FI_M'].min(), df_v['FI_M'].max(), 100)
        y_rng = model_rcs.predict(sm.add_constant(dmatrix(formula, {"x": x_rng})))

        fig_r, ax_r = plt.subplots()
        ax_r.plot(x_rng, y_rng, color='red', lw=2)
        ax_r.set_xlabel("FI-M Frailty Score")
        ax_r.set_ylabel("Predicted Mortality Risk Probability")
        st.pyplot(fig_r)

    with t4:
        st.subheader("🎛️ Individualized Intervention Simulator")
        st.markdown(
            "Adjust the Z-score normalized biomarkers below to observe changes in **FI-M Score** and **Hazard Ratio (HR)**.")

        fixed_lipids = ['Total_C', 'Total_TG', 'LDL_C', 'HDL_C']

        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown("#### 1. Clinical Covariates")
            u_age = st.slider("Age", 30, 95, int(b_v['age']))
            u_bmi = st.slider("BMI", 15.0, 45.0, float(b_v['bmi']))
            u_sex = st.selectbox("Sex", [1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
            u_smoking = st.selectbox("Smoking", [1, 0], format_func=lambda x: "No" if x == 1 else "Yes")
            u_sleep = st.selectbox("sleeph", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")

            st.markdown("#### 2. Key Metabolic Targets")
            dynamic_features = [m for m in f_metas if m not in fixed_lipids]
            display_list = dynamic_features[:8]

            u_metas = {}
            for m in display_list:
                t_val = th_d[m]
                d_str = ">" if dir_d[m] == 1 else "<"
                label = f"{m} (Deficit if {d_str} {t_val:.2f})"
                u_metas[m] = st.slider(label, float(df_v[m].min()), float(df_v[m].quantile(0.99)), float(b_v[m]))

        with c2:
            current_p = b_v.copy()
            current_p.update({'age': u_age, 'bmi': u_bmi, 'sex': u_sex, 'nosmoking': u_smoking, 'sleeph': u_sleep})
            for m, val in u_metas.items():
                current_p[m] = val

            hits = 0
            for m in f_metas:
                val = current_p[m]
                if dir_d[m] == 1 and val > th_d[m]:
                    hits += 1
                elif dir_d[m] == -1 and val < th_d[m]:
                    hits += 1

            current_p['FI_M'] = hits / len(f_metas)

            input_df = pd.DataFrame([current_p])[covs + ['FI_M']]
            pred_log_hr = model.predict(xgb.DMatrix(input_df.astype(float)))[0]
            pred_hr = np.exp(pred_log_hr)

            st.markdown("#### 📊 Risk Dashboard")
            m1, m2 = st.columns(2)
            m1.metric("Dynamic FI-M Score", f"{current_p['FI_M']:.3f}", delta=f"{hits} Deficits")
            m2.metric("Mortality Risk (HR)", f"{pred_hr:.2f}x", delta="High Risk" if pred_hr > 1.3 else "Normal")

            p_shap = exp_m(input_df)
            fig_w, ax_w = plt.subplots(figsize=(8, 5))
            shap.plots.waterfall(p_shap[0], show=False)
            st.pyplot(fig_w)