# Heart Disease Risk Explorer

An interpretable clinical decision-support prototype that estimates a patient's heart disease risk, explains *why* in plain language, and audits its own predictions for fairness across sex and age.

<!--![Patient Assessment screenshot](docs/screenshot-patient-assessment.png) -->

## Overview

This project explores what it takes to make a machine learning model usable and trustworthy inside a real clinical decision-making context, not just accurate. It's built around three ideas that don't usually appear together in a portfolio ML project:

- **Interpretability by design** — logistic regression was chosen deliberately over higher-capacity models because its coefficients can be explained directly to a physician, which matters more than a few points of accuracy in a clinical setting.
- **Explanation, not just prediction** — every prediction comes with a breakdown of which patient-specific factors pushed the risk score up or down.
- **Fairness as a first-class check, not an afterthought** — the app includes a dedicated tab that evaluates whether the model performs equitably across demographic groups, built from real stakeholder research into what a physician would actually need to trust a tool like this.

The app is built with [Streamlit](https://streamlit.io/) and trained on the [UCI Cleveland Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease).

## Features

**Patient Assessment**
Enter a patient's clinical values and get a risk classification (Low / Medium / High), an estimated probability with a confidence range, and a plain-language explanation of the top factors increasing and decreasing that specific patient's risk. Results can be exported as a text report.

**Model Information**
Performance metrics (accuracy, sensitivity, precision, ROC-AUC) explained in plain language rather than raw numbers, plus explicit guidance on when the model's output should and shouldn't be trusted.

**Fairness & Validation**
Sensitivity, specificity, and false-negative rate broken down by sex and age group, disparity checks against a threshold, and a view of how well each demographic group is represented in the training data.

## Tech Stack

Python · Streamlit · scikit-learn · pandas · NumPy · Matplotlib

## Running Locally

```bash
git clone https://github.com/AlirezaAmini81/Heart-Disease-CDSS-project.git
cd Heart-Disease-CDSS-project
pip install -r requirements.txt
streamlit run app.py
```

Requires Python 3.10+. The app downloads the UCI dataset on first run and caches it locally.

## Results

Model: binary logistic regression, evaluated with 5-fold stratified cross-validation on the UCI Cleveland dataset — 303 patients collected, 297 retained after dropping rows with missing values (13 clinical features).

| Metric | Score |
|---|---|
| Accuracy | 82.2% |
| Recall (Sensitivity) | 76.6% |
| Precision | 83.3% |
| ROC-AUC | 0.89 |

### Fairness across sex

| Group | Sensitivity | 95% CI | n with disease | n total |
|---|---|---|---|---|
| Male | 78.6% | 70.1% – 85.2% | 112 | 201 |
| Female | 68.0% | 48.4% – 82.8% | 25 | 96 |

There is a ~10.6-point sensitivity gap between men and women in this evaluation, with the model detecting disease less reliably in the (smaller, 96-patient) female group. The confidence intervals overlap substantially, so this reads as a real signal worth investigating further — directly answering the project's own Research Question 1 — rather than a conclusively proven disparity. It should not be reported as "no disparity detected."

### Fairness across age

| Group | Sensitivity | 95% CI | n with disease | n total |
|---|---|---|---|---|
| Age < 55 | 71.4% | 56.4% – 82.8% | 42 | 138 |
| Age ≥ 55 | 78.9% | 69.7% – 85.9% | 95 | 159 |

A smaller, overlapping gap — less evidence of a meaningful age-based disparity than the sex-based one above.

*Note: subgroup sizes in this dataset are modest, particularly for female patients (the minority class), so all of the above should be read as indicative rather than conclusive. The confidence intervals reflect that uncertainty rather than hiding it.*

## Methodology & Design Process

This project treated the model as one part of a larger decision-support system, not the end product. The sections below document the dataset, the intended decision-making context, the stakeholders it was designed for, and the user research that shaped the interface.

### Dataset

**Source:** [UCI Machine Learning Repository – Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) (Cleveland subset), created June 30, 1988 by Andras Janosi, William Steinbrunn, Matthias Pfisterer, and Robert Detrano, and donated to UCI by Peter Turney. Licensed under CC BY 4.0.

**Size:** 303 instances, 76 raw attributes (14 of which — the standard Cleveland subset — are used here). Patient names and SSNs were removed and replaced with dummy values prior to release.

**Target variable:** `num` — presence of heart disease, collapsed to binary (0 = no significant disease, 1 = disease present, corresponding to >50% diameter narrowing).

**Features used:**

| Attribute | Description |
|---|---|
| age | Age of the patient in years |
| sex | Sex of the patient (1 = male, 0 = female) |
| cp | Chest pain type |
| trestbps | Resting blood pressure |
| chol | Serum cholesterol (mg/dL) |
| fbs | Fasting blood sugar > 120 mg/dL |
| restecg | Resting electrocardiogram results |
| thalach | Maximum heart rate achieved |
| exang | Exercise-induced angina |
| oldpeak | ST depression induced by exercise relative to rest |
| slope | Slope of peak exercise ST segment |
| ca | Number of major vessels colored by fluoroscopy |
| thal | Thalassemia test result |

**Protected attributes for fairness analysis:** sex (male/female) and age (above/below 55), chosen because both can plausibly affect model performance independent of true disease risk.

### Decision-Making Scenario

The intended use case is a hospital evaluating whether a logistic regression model should support (not replace) clinical decisions about heart disease risk. Before deployment, such a model needs to be both accurate and equitable — a false negative can delay diagnosis and treatment, a false positive can trigger unnecessary procedures and cost, and unequal error rates across demographic groups can compound existing healthcare disparities. Logistic regression was chosen specifically because its coefficients let the interface show *why* a prediction was made, which matters as much as raw accuracy when the audience is a physician who has to defend the decision.

### Research Questions

The fairness analysis in this project was designed around four questions:

1. Does the model underdiagnose heart disease risk in women (i.e., more false negatives for female patients)?
2. Does performance differ meaningfully across age groups?
3. Does improving fairness come at a measurable cost to predictive performance?
4. Are there meaningful differences in false positive and false negative rates across demographic groups?

### Stakeholder Analysis

Three primary stakeholders were analyzed to shape what the interface needed to communicate and to whom:

**Patient** — no formal ML or medical training, but deep personal knowledge of their own history and context. Primary need: understanding what drove their score and how much to trust it, in order to act on it (lifestyle changes, follow-up).

**Healthcare Provider (Doctor)** — the primary intended user. High domain expertise, low-to-medium ML literacy. Needs to assess prediction reliability at a glance, understand which features drove a specific score, know where the model's accuracy tends to break down, and be able to override or flag a prediction that conflicts with clinical judgment.

**ML Developer / Expert** — high technical expertise, low clinical domain knowledge. Needs to debug errors on specific patient cohorts, check for collinearity inflating feature importance, and monitor how threshold choices trade off sensitivity against specificity.

Each stakeholder's key questions directly shaped a UI decision — for example, the doctor's need to "assess the reliability and confidence bounds of a prediction" is why the Patient Assessment tab shows a risk range alongside the point estimate, not just a single probability.

### Prototyping

Design started from low-fidelity sketches exploring how to present a risk score, its uncertainty, and its explanation to a non-technical clinical user without overwhelming them with raw model internals. The chosen direction: a large, color-coded risk classification with the probability underneath, paired with a ranked, plain-language list of the top factors driving that specific patient's score — "This patient's maximum heart rate of 142 bpm increased their risk score by 15%" rather than exposing raw coefficients.

### User Interview Protocol

To validate the design direction, a semi-structured interview was designed for healthcare providers, covering:

- **Warm-up:** current use of digital/AI tools in clinical decision-making, and general attitudes toward algorithmic recommendations.
- **Task-based scenarios walked through on the prototype:** interpreting a high-risk result, deciding what to do with a borderline 55% score, reacting when the model's stated top risk drivers conflict with clinical intuition, handling a low-risk prediction alongside a patient reporting symptoms, and comparing two patients with different confidence levels.
- **Open-ended feedback:** clarity of the risk display, whether the explanations help or overwhelm, how much uncertainty information is needed to trust a prediction, what would cause distrust, and how the tool would fit into an existing clinical workflow.

Participants were informed the study was for academic purposes, that participation was voluntary, and that no personally identifying information would be stored; explicit consent was requested before each session.

## Limitations & Disclaimer

- **Small dataset.** 303 patients from a single study collected in 1988 across four institutions — not large or recent enough to support real clinical claims, and not externally validated on a separate population.
- **Not a diagnostic tool.** This is a prototype for exploring interpretable, fairness-aware clinical decision support. It is not validated for and must not be used for real patient care.
- **Explanations are coefficient-based**, not a model-agnostic method like SHAP or LIME — they reflect the linear model's own weights, which is appropriate for logistic regression specifically but wouldn't generalize to a more complex model.
- **Fairness metrics rely on small subgroups**, particularly for the minority-class female group. Treat disparities (or the absence of them) as directional signals to investigate further, not final conclusions.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
