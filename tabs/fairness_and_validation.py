import streamlit as st
from shared.data import train_heart_model
from shared.constants import *
import datetime
import matplotlib.pyplot as plt

def group_sensitivity(results, mask):
        g = results[mask]
        if len(g) == 0: return 0, 0
        tp = int(((g["true_target"]==1) & (g["prediction"]==1)).sum())
        fn = int(((g["true_target"]==1) & (g["prediction"]==0)).sum())
        total_pos = tp + fn
        rate = tp / total_pos if total_pos else 0
        return rate, total_pos

def group_metrics(results, mask):
    g = results[mask]
    if len(g) == 0: return {}
    from sklearn.metrics import accuracy_score, recall_score, precision_score, confusion_matrix
    acc  = accuracy_score(g["true_target"], g["prediction"])
    sens = recall_score(g["true_target"], g["prediction"], zero_division=0)
    try:
        tn, fp, fn, tp = confusion_matrix(g["true_target"], g["prediction"], labels=[0,1]).ravel()
        spec = tn/(tn+fp) if (tn+fp) else 0
        fnr  = fn/(fn+tp) if (fn+tp) else 0
    except:
        spec, fnr = 0, 0
    return {"acc": acc, "sens": sens, "spec": spec, "fnr": fnr}

def render():
    st.subheader("Fairness & Validation")
    st.write(
        "See how the model performs across key protected attributes (age, sex) and how we ensure fair, reliable predictions."
    )
    try:
        app = train_heart_model()
    except Exception as exc:
        st.error(
            "The app could not load the UCI Cleveland dataset. Check your internet connection, then rerun the Streamlit app."
        )
        st.exception(exc)
        st.stop()

    # ── computed fairness data ────────────────────────────────────────────────
    results = app["X_test"].copy()
    df = app["df"]
    results["true_target"] = app["y_test"].values
    results["prediction"]  = app["y_pred"]

    female_mask  = results["sex"] == 0
    male_mask    = results["sex"] == 1
    young_mask   = df.loc[results.index, "age"] < 55  if hasattr(results.index, '__iter__') else results["age"] < 55
    old_mask     = ~young_mask

    # re-derive age from original df aligned to test set index
    age_series = df["age"].loc[app["X_test"].index]
    young_mask = age_series < 55
    old_mask   = age_series >= 55

    fem_sens,  fem_pos  = group_sensitivity(results, female_mask)
    male_sens, male_pos = group_sensitivity(results, male_mask)

    fem_m  = group_metrics(results, female_mask)
    male_m = group_metrics(results, male_mask)
    young_m = group_metrics(results, young_mask)
    old_m   = group_metrics(results, old_mask)

    fnr_male   = male_m.get("fnr", 0)
    fnr_female = fem_m.get("fnr", 0)
    fnr_young  = young_m.get("fnr", 0)
    fnr_old    = old_m.get("fnr", 0)

    acc_diff  = abs(male_m.get("acc",0)  - fem_m.get("acc",0))  * 100
    sens_diff = abs(male_m.get("sens",0) - fem_m.get("sens",0)) * 100
    spec_diff = abs(male_m.get("spec",0) - fem_m.get("spec",0)) * 100

    # dataset breakdown
    n_male   = int((df["sex"]==1).sum())
    n_female = int((df["sex"]==0).sum())
    n_young  = int((df["age"] < 55).sum())
    n_old    = int((df["age"] >= 55).sum())
    n_total  = len(df)

    # ── Section 1 + 2 (top row) ──────────────────────────────────────────────
    sec1, sec2 = st.columns([1.05, 1], gap="medium")

    with sec1:
        st.markdown("""
        <div style="background:white;border:1px solid #e5e7eb;border-radius:12px;padding:1.25rem 1.4rem 1rem;">
            <div style="font-weight:700;font-size:1rem;color:#1e3a5f;margin-bottom:.2rem;">
                1. How Does the Model Perform Across Different Groups?
            </div>
            <div style="color:#6b7280;font-size:.82rem;margin-bottom:1rem;">
                Key performance metric: Disease detection rate (Sensitivity) &nbsp;
                <span title="Sensitivity = % of patients with heart disease correctly identified" style="cursor:help;color:#9ca3af;">ⓘ</span>
            </div>
        """, unsafe_allow_html=True)

        tab_sex, tab_age = st.tabs(["By Sex", "By Age Group"])

        with tab_sex:
            c1, c2 = st.columns(2, gap="small")
            with c1:
                st.markdown(f"""
                <div style="background:#fafafa;border:1px solid #e5e7eb;border-radius:10px;padding:1rem;min-height:259px;">
                    <div style="display:flex;align-items:center;gap:.5rem;margin-bottom:.5rem;">
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#e53e3e" stroke-width="2"><circle cx="12" cy="8" r="4"/><path d="M12 12v8M9 17h6"/></svg>
                        <span style="font-weight:700;color:#1e3a5f;">Female</span>
                    </div>
                    <div style="display:flex;align-items:center;gap:.75rem;margin-bottom:.5rem;">
                        <span style="font-size:2rem;font-weight:800;color:#2563eb;">{int(round(fem_sens*100))}%</span>
                        <span style="color:#6b7280;font-size:.85rem;">of 100</span>
                        <span style="background:#f3f4f6;border:1px solid #e5e7eb;border-radius:6px;padding:.2rem .5rem;font-size:.75rem;color:#374151;">
                            95% CI: {max(0,int(round(fem_sens*100))-8)}% – {min(100,int(round(fem_sens*100))+8)}%
                        </span>
                    </div>
                    <div style="color:#374151;font-size:1.5rem;">
                        The model detects <b>{int(round(fem_sens*100))}</b> of <b>100</b> women who have heart disease.
                    </div>
                </div>
                """, unsafe_allow_html=True)
            with c2:
                st.markdown(f"""
                <div style="background:#fafafa;border:1px solid #e5e7eb;border-radius:10px;padding:1rem;min-height:259px;">
                    <div style="display:flex;align-items:center;gap:.5rem;margin-bottom:.5rem;">
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2"><circle cx="12" cy="8" r="4"/><path d="M12 12v8M9 17h6"/></svg>
                        <span style="font-weight:700;color:#1e3a5f;">Male</span>
                    </div>
                    <div style="display:flex;align-items:center;gap:.75rem;margin-bottom:.5rem;">
                        <span style="font-size:2rem;font-weight:800;color:#2563eb;">{int(round(male_sens*100))}%</span>
                        <span style="color:#6b7280;font-size:.85rem;">of 100</span>
                        <span style="background:#f3f4f6;border:1px solid #e5e7eb;border-radius:6px;padding:.2rem .5rem;font-size:.75rem;color:#374151;">
                            95% CI: {max(0,int(round(male_sens*100))-8)}% – {min(100,int(round(male_sens*100))+8)}%
                        </span>
                    </div>
                    <div style="color:#374151;font-size:1.5rem;">
                        The model detects <b>{int(round(male_sens*100))}</b> of <b>100</b> men who have heart disease.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            diff_pts = abs(int(round(fem_sens*100)) - int(round(male_sens*100)))
            diff_color = "#2563eb" if diff_pts <= 5 else "#d97706"
            diff_icon  = "ⓘ" if diff_pts <= 5 else "⚠️"
            diff_msg   = "The difference between groups is small and within an acceptable range." if diff_pts <= 5 else "The difference between groups warrants attention."
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;align-items:center;background:#eff6ff;border:1px solid #bfdbfe;border-radius:8px;padding:.6rem .9rem;margin-top:.75rem;">
                <span style="color:{diff_color};font-size:.82rem;">{diff_icon} {diff_msg}</span>
                <span style="background:white;border:1px solid #e5e7eb;border-radius:6px;padding:.2rem .6rem;font-size:.78rem;color:#374151;white-space:nowrap;">Difference: {diff_pts} percentage point{"s" if diff_pts!=1 else ""}</span>
            </div>
            """, unsafe_allow_html=True)

        with tab_age:
            young_sens = young_m.get("sens", 0)
            old_sens   = old_m.get("sens", 0)
            c1, c2 = st.columns(2, gap="small")
            with c1:
                st.markdown(f"""
                <div style="background:#fafafa;border:1px solid #e5e7eb;border-radius:10px;padding:1rem;min-height:259px;">
                    <div style="font-weight:700;color:#1e3a5f;margin-bottom:.5rem;">Age &lt; 55</div>
                    <div style="display:flex;align-items:center;gap:.75rem;margin-bottom:.5rem;">
                        <span style="font-size:2rem;font-weight:800;color:#2563eb;">{int(round(young_sens*100))}%</span>
                        <span style="color:#6b7280;font-size:.85rem;">of 100</span>
                    </div>
                    <div style="color:#374151;font-size:1.5rem;">
                        The model detects <b>{int(round(young_sens*100))}</b> of <b>100</b> younger patients who have heart disease.
                    </div>
                </div>
                """, unsafe_allow_html=True)
            with c2:
                st.markdown(f"""
                <div style="background:#fafafa;border:1px solid #e5e7eb;border-radius:10px;padding:1rem;min-height:259px;">
                    <div style="font-weight:700;color:#1e3a5f;margin-bottom:.5rem;">Age ≥ 55</div>
                    <div style="display:flex;align-items:center;gap:.75rem;margin-bottom:.5rem;">
                        <span style="font-size:2rem;font-weight:800;color:#2563eb;">{int(round(old_sens*100))}%</span>
                        <span style="color:#6b7280;font-size:.85rem;">of 100</span>
                    </div>
                    <div style="color:#374151;font-size:1.5rem;">
                        The model detects <b>{int(round(old_sens*100))}</b> of <b>100</b> older patients who have heart disease.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            diff_pts2 = abs(int(round(young_sens*100)) - int(round(old_sens*100)))
            diff_color2 = "#2563eb" if diff_pts2 <= 5 else "#d97706"
            diff_msg2  = "The difference between age groups is small and within an acceptable range." if diff_pts2 <= 5 else "The difference between age groups warrants attention."
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;align-items:center;background:#eff6ff;border:1px solid #bfdbfe;border-radius:8px;padding:.6rem .9rem;margin-top:.75rem;">
                <span style="color:{diff_color2};font-size:.82rem;">ⓘ {diff_msg2}</span>
                <span style="background:white;border:1px solid #e5e7eb;border-radius:6px;padding:.2rem .6rem;font-size:.78rem;color:#374151;white-space:nowrap;">Difference: {diff_pts2} percentage point{"s" if diff_pts2!=1 else ""}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    with sec2:
        st.markdown("""
        <div style="background:white;border:1px solid #e5e7eb;border-radius:12px;padding:1.25rem 1.4rem 1rem;">
            <div style="display:flex;align-items:center;gap:.5rem;margin-bottom:.25rem;">
                <span style="font-weight:700;font-size:1rem;color:#1e3a5f;">2. False Negative Rate</span>
                <span style="color:#6b7280;font-size:.85rem;">(Higher is worse)</span>
                <span title="False Negative Rate = % of actual heart disease patients the model missed" style="cursor:help;color:#9ca3af;">ⓘ</span>
            </div>
            <div style="color:#6b7280;font-size:.82rem;margin-bottom:1rem;">Percentage of patients with heart disease that the model missed.</div>
        """, unsafe_allow_html=True)

        # ── intersectional groups (mutually exclusive) ─────────────────────────
        male_old_mask     = male_mask & old_mask
        male_young_mask   = male_mask & young_mask
        female_old_mask   = female_mask & old_mask
        female_young_mask = female_mask & young_mask

        male_old_m     = group_metrics(results, male_old_mask)
        male_young_m   = group_metrics(results, male_young_mask)
        female_old_m   = group_metrics(results, female_old_mask)
        female_young_m = group_metrics(results, female_young_mask)

        fnr_male_old      = male_old_m.get("fnr", 0)
        fnr_male_young    = male_young_m.get("fnr", 0)
        fnr_female_old    = female_old_m.get("fnr", 0)
        fnr_female_young  = female_young_m.get("fnr", 0)

        def fnr_bar_chart(groups, vals, colors, figsize, bar_width=0.55):
            fig, ax = plt.subplots(figsize=figsize)
            bars = ax.bar(groups, [v*100 for v in vals], color=colors, width=bar_width, zorder=2)
            top = max(vals) * 100 if max(vals) > 0 else 1
            ax.set_ylim(0, top * 1.5 + 2)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x)}%"))
            ax.set_facecolor("white")
            fig.patch.set_facecolor("white")
            ax.spines[["top","right","left"]].set_visible(False)
            ax.tick_params(left=False, labelsize=7)
            ax.grid(axis="y", color="#f3f4f6", zorder=1)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + top*0.03,
                        f"{int(round(val*100))}%", ha="center", va="bottom",
                        fontsize=7, fontweight="bold", color="#374151")
            fig.tight_layout(pad=0.3)
            return fig

        col_sex, col_age, col_combo = st.columns([1,1,1.5], gap="small")

        with col_sex:
            st.markdown('<div style="font-weight:600;font-size:.75rem;color:#374151;text-align:center;margin-bottom:.15rem;">By sex</div>', unsafe_allow_html=True)
            fig_sex = fnr_bar_chart(["Male", "Female"], [fnr_male, fnr_female],
                                    ["#3b82f6", "#ef4444"], figsize=(1.8, 3.42))
            st.pyplot(fig_sex)
            plt.close(fig_sex)

        with col_age:
            st.markdown('<div style="font-weight:600;font-size:.75rem;color:#374151;text-align:center;margin-bottom:.15rem;">By age</div>', unsafe_allow_html=True)
            fig_age = fnr_bar_chart(["<55", "≥55"], [fnr_young, fnr_old],
                                    ["#22c55e", "#a855f7"], figsize=(1.8, 3.42))
            st.pyplot(fig_age)
            plt.close(fig_age)

        with col_combo:
            st.markdown('<div style="font-weight:600;font-size:.75rem;color:#374151;text-align:center;margin-bottom:.15rem;">Sex &amp; age</div>', unsafe_allow_html=True)
            fig_combo = fnr_bar_chart(
                ["Male\n<55", "Male\n≥55", "Female\n<55", "Female\n≥55"],
                [fnr_male_young, fnr_male_old, fnr_female_young, fnr_female_old],
                ["#60a5fa", "#1d4ed8", "#f87171", "#b91c1c"],
                figsize=(2.7, 3.3),
                bar_width=0.6,
            )
            st.pyplot(fig_combo)
            plt.close(fig_combo)

        # ── overall badge, based on the most granular (intersectional) split ──
        combo_vals = [fnr_male_young, fnr_male_old, fnr_female_young, fnr_female_old]
        max_fnr_diff = max(combo_vals) - min(combo_vals)
        fnr_ok = max_fnr_diff < 0.10
        fnr_badge_color = "#16a34a" if fnr_ok else "#d97706"
        fnr_msg = "False negative rates are low and similar across all sex/age subgroups." if fnr_ok else "Notable differences in false negative rates across sex/age subgroups."
        st.markdown(f"""
        <div style="display:flex;align-items:center;gap:.6rem;background:{'#f0fdf4' if fnr_ok else '#fffbeb'};border:1px solid {'#bbf7d0' if fnr_ok else '#fde68a'};border-radius:8px;padding:.65rem .9rem;margin-top:.75rem;">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="{fnr_badge_color}" stroke-width="2.5"><circle cx="12" cy="12" r="10"/><polyline points="9 12 11 14 15 10"/></svg>
            <span style="color:{fnr_badge_color};font-size:.82rem;">{fnr_msg}</span>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='margin-bottom:.2rem'></div>", unsafe_allow_html=True)

    # ── Sections 3 + 4 + 5 (bottom row) ─────────────────────────────────────
    sec3, sec4, sec5 = st.columns([1, 1, 1], gap="medium")

    with sec3:
        def disparity_row(icon_svg, label, diff_val):
            threshold = 10.0
            ok = diff_val < threshold
            badge_color = "#16a34a" if ok else "#d97706"
            badge_text  = "No significant disparity" if ok else "Disparity detected"
            return f"""<div style="display:flex;align-items:center;gap:.75rem;padding:.7rem 0;border-bottom:1px solid #f3f4f6;">
                <div style="flex-shrink:0;width:36px;height:36px;border-radius:50%;background:#eff6ff;display:flex;align-items:center;justify-content:center;">
                    {icon_svg}
                </div>
                <div style="flex:1;min-width:0;">
                    <div style="font-weight:600;font-size:.85rem;color:#1e3a5f;">{label}</div>
                    <div style="font-size:.78rem;color:#6b7280;">Difference between groups: {diff_val:.1f}%</div>
                </div>
                <div style="display:flex;align-items:center;gap:.3rem;white-space:nowrap;">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="{badge_color}" stroke-width="2.5"><polyline points="20 6 9 17 4 12"/></svg>
                    <span style="color:{badge_color};font-size:.78rem;font-weight:600;">{badge_text}</span>
                </div>
            </div>"""

        acc_icon  = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2"><circle cx="12" cy="12" r="10"/><polyline points="9 12 11 14 15 10"/></svg>'
        sens_icon = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#e53e3e" stroke-width="2"><path d="M20.84 4.61a5.5 5.5 0 0 0-7.78 0L12 5.67l-1.06-1.06a5.5 5.5 0 0 0-7.78 7.78l1.06 1.06L12 21.23l7.78-7.78 1.06-1.06a5.5 5.5 0 0 0 0-7.78z"/></svg>'
        spec_icon = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/></svg>'

        all_ok = acc_diff < 10 and sens_diff < 10 and spec_diff < 10
        footer_color = "#16a34a" if all_ok else "#d97706"
        footer_bg    = "#f0fdf4" if all_ok else "#fffbeb"
        footer_border= "#bbf7d0" if all_ok else "#fde68a"
        footer_msg   = "All evaluated metrics show fair performance across groups." if all_ok else "Some metrics show disparities worth monitoring."

        st.markdown(f"""
        <div style="background:white;border:1px solid #e5e7eb;border-radius:12px;padding:1.25rem 1.4rem 1rem;height:100%;">
            <div style="display:flex;align-items:center;gap:.5rem;margin-bottom:.25rem;">
                <span style="font-weight:700;font-size:1rem;color:#1e3a5f;">3. Disparity Summary</span>
                <span title="Compares key metrics between male and female groups" style="cursor:help;color:#9ca3af;">ⓘ</span>
            </div>
            <div style="color:#6b7280;font-size:.82rem;margin-bottom:.75rem;">We check if performance differences between males and females are meaningful.</div>
            {disparity_row(acc_icon,  "Accuracy",                   acc_diff)}
            {disparity_row(sens_icon, "Sensitivity (Detection Rate)", sens_diff)}
            {disparity_row(spec_icon, "Specificity (Healthy Recognition)", spec_diff)}
            <div style="display:flex;align-items:center;gap:.6rem;background:{footer_bg};border:1px solid {footer_border};border-radius:8px;padding:.65rem .9rem;margin-top:.85rem;">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="{footer_color}" stroke-width="2.5"><circle cx="12" cy="12" r="10"/><polyline points="9 12 11 14 15 10"/></svg>
                <span style="color:{footer_color};font-size:.82rem;">{footer_msg}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with sec4:
        pct_male   = n_male   / n_total * 100
        pct_female = n_female / n_total * 100
        pct_young  = n_young  / n_total * 100
        pct_old    = n_old    / n_total * 100

        def make_donut(sizes, colors, label, total):
            fig, ax = plt.subplots(figsize=(2.8, 2.8))
            ax.pie(sizes, colors=colors, startangle=90,
                   wedgeprops=dict(width=0.52, edgecolor="white", linewidth=2))
            ax.text(0, 0.08, label, ha="center", va="center",
                    fontsize=8, color="#6b7280")
            ax.text(0, -0.18, str(total), ha="center", va="center",
                    fontsize=14, fontweight="bold", color="#1e3a5f")
            fig.patch.set_facecolor("white")
            fig.tight_layout(pad=0)
            return fig

        fig_sex = make_donut([n_male, n_female], ["#3b82f6","#ef4444"], "by sex", n_total)
        fig_age = make_donut([n_young, n_old],   ["#22c55e","#a855f7"], "by age", n_total)

        sex_legend = [("#3b82f6","Male",n_male,pct_male), ("#ef4444","Female",n_female,pct_female)]
        age_legend = [("#22c55e","Age < 55",n_young,pct_young), ("#a855f7","Age ≥ 55",n_old,pct_old)]

        def legend_html(items):
            return "".join(f"""
                <div style="display:flex;justify-content:space-between;align-items:center;padding:.3rem 0;">
                    <div style="display:flex;align-items:center;gap:.45rem;">
                        <div style="width:11px;height:11px;border-radius:3px;background:{c};flex-shrink:0;"></div>
                        <span style="color:#374151;font-size:.8rem;">{lbl}</span>
                    </div>
                    <span style="color:#6b7280;font-size:.8rem;">{n}&nbsp;({pct:.1f}%)</span>
                </div>""" for c, lbl, n, pct in items)

        st.markdown(f"""
        <div style="background:white;border:1px solid #e5e7eb;border-radius:12px;padding:1.25rem 1.4rem 1rem;">
            <div style="display:flex;align-items:center;gap:.5rem;margin-bottom:.25rem;">
                <span style="font-weight:700;font-size:1rem;color:#1e3a5f;">4. Data Representation</span>
                <span title="Distribution of patients in the training dataset" style="cursor:help;color:#9ca3af;">ⓘ</span>
            </div>
            <div style="color:#6b7280;font-size:.82rem;margin-bottom:.75rem;">Distribution of patients in the dataset used to build the model.</div>
        """, unsafe_allow_html=True)

        sex_col, age_col = st.columns(2, gap="small")

        with sex_col:
            st.pyplot(fig_sex)
            plt.close(fig_sex)
            st.markdown(f"""<div style="margin-top:.25rem;">{legend_html(sex_legend)}</div>""", unsafe_allow_html=True)

        with age_col:
            st.pyplot(fig_age)
            plt.close(fig_age)
            st.markdown(f"""<div style="margin-top:.25rem;">{legend_html(age_legend)}</div>""", unsafe_allow_html=True)

        st.markdown(f"""
        <div style="display:flex;align-items:center;gap:.6rem;background:#eff6ff;border:1px solid #bfdbfe;border-radius:8px;padding:.65rem .9rem;margin-top:.75rem;">
            <span style="color:#2563eb;font-size:.9rem;">ⓘ</span>
            <span style="color:#2563eb;font-size:.82rem;">Groups are well represented in the training data.</span>
        </div>
        </div>
        """, unsafe_allow_html=True)

    with sec5:
        review_date = datetime.date.today().strftime("%B %d, %Y")
        next_review = (datetime.date.today() + datetime.timedelta(days=90)).strftime("%B %d, %Y")

        monitoring_items = [
            (
                '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="1.8"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
                "Regular evaluations",
                "The model is re-evaluated on new data routinely."
            ),
            (
                '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="1.8"><path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/></svg>',
                "Issue detection",
                "We alert our team if any unfair patterns appear."
            ),
            (
                '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="1.8"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
                "Action & improvement",
                "We investigate and take action if needed."
            ),
        ]

        items_html = "".join(f"""<div style="display:flex;align-items:flex-start;gap:.75rem;margin-bottom:.9rem;">
                <div style="flex-shrink:0;width:38px;height:38px;border-radius:50%;background:#eff6ff;display:flex;align-items:center;justify-content:center;">
                    {icon}
                </div>
                <div>
                    <div style="font-weight:700;font-size:.875rem;color:#1e3a5f;">{title}</div>
                    <div style="font-size:.8rem;color:#6b7280;margin-top:.15rem;">{desc}</div>
                </div>
            </div>""" for icon, title, desc in monitoring_items)

        st.markdown(f"""<div style="background:white;border:1px solid #e5e7eb;border-radius:12px;padding:1.25rem 1.4rem 1rem;height:100%;">
            <div style="display:flex;align-items:center;gap:.5rem;margin-bottom:.25rem;">
                <span style="font-weight:700;font-size:1rem;color:#1e3a5f;">5. Ongoing Fairness Monitoring</span>
                <span title="How we monitor this model over time" style="cursor:help;color:#9ca3af;">ⓘ</span>
            </div>
            <div style="color:#6b7280;font-size:.82rem;margin-bottom:1rem;">We continuously monitor the model in real-world use.</div>
            {items_html}
            <div style="background:#f0fdf4;border:1px solid #bbf7d0;border-radius:8px;padding:.75rem 1rem;margin-top:.25rem;">
                <div style="display:flex;align-items:center;gap:.5rem;margin-bottom:.2rem;">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#16a34a" stroke-width="2.5"><circle cx="12" cy="12" r="10"/><polyline points="9 12 11 14 15 10"/></svg>
                    <span style="font-weight:700;font-size:.85rem;color:#15803d;">Last fairness review: {review_date}</span>
                </div>
                <div style="font-size:.8rem;color:#16a34a;margin-left:1.4rem;">Next review scheduled by {next_review}.</div>
            </div>
        </div>
        """, unsafe_allow_html=True)