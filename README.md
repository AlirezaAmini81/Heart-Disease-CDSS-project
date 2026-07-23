
## 1. Dataset description

### Summary:

**Dataset Name**: Heart Disease

**Source / Link**: University of California Irvine (UCI) Machine Learning Repository; Dataset URL: https://archive.ics.uci.edu/dataset/45/heart+disease

**Domain / Context**: Heart Disease 

**Number of Instances**: 303

**Number of Features**: 76

**Possible Target Variable(s)**: num represents the presence of heart disease (0 = Less than 50% diameter narrowing = no significant heart disease; 1 = Greater than 50% diameter narrowing = heart disease present)

**Data Access & License**: This dataset is licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license.
This allows for the sharing and adaptation of the datasets for any purpose, provided that the appropriate credit is given.

**Short Description**:  This database contains 76 attributes, but all published experiments refer to using a subset of 14 of them.  In particular, the Cleveland database is the only one that has been used by ML researchers to date.  The "goal" field refers to the presence of heart disease in the patient.  It is integer valued from 0 (no presence) to 4. Experiments with the Cleveland database have concentrated on simply attempting to distinguish presence (values 1,2,3,4) from absence (value 0).

---

### Dataset Information

#### Dataset Source

This project uses the **Heart Disease Dataset** from the University of California Irvine (UCI) Machine Learning Repository.

Dataset URL: https://archive.ics.uci.edu/dataset/45/heart+disease

#### Dataset Creators

The dataset was created by:

* Andras Janosi
* William Steinbrunn
* Matthias Pfisterer
* Robert Detrano

The dataset was later donated to the UCI Machine Learning Repository by Peter Turney.

The dataset combines patient records collected from four medical institutions:

* Cleveland Clinic Foundation (USA)
* Hungarian Institute of Cardiology (Hungary)
* University Hospital Zurich (Switzerland)
* VA Medical Center, Long Beach (USA)

#### Date Created

The dataset was created on **June 30, 1988**.

#### Funding Information

No information is provided regarding the funding source or organization that paid for the dataset's creation.

---

### Data Processing

Several preprocessing steps were performed before the dataset was released:

* Patient names were removed and replaced with dummy values.
* Social Security numbers were removed and replaced with dummy values.
* A processed version of the Cleveland dataset was created.
* Unprocessed versions of all four original hospital datasets are also available.

These modifications were performed to protect patient privacy and facilitate machine learning research.

---

### Attribute Description

The dataset contains 76 attributes describing patient demographics, medical history, diagnostic measurements, exercise test results, and heart disease outcomes.

Some of the most important attributes used in heart disease prediction include:

| Attribute | Description                                        |
| --------- | -------------------------------------------------- |
| age       | Age of the patient in years                        |
| sex       | Sex of the patient (1 = male, 0 = female)          |
| cp        | Chest pain type                                    |
| trestbps  | Resting blood pressure                             |
| chol      | Serum cholesterol (mg/dL)                          |
| fbs       | Fasting blood sugar > 120 mg/dL                    |
| restecg   | Resting electrocardiogram results                  |
| thalach   | Maximum heart rate achieved                        |
| exang     | Exercise-induced angina                            |
| oldpeak   | ST depression induced by exercise relative to rest |
| slope     | Slope of peak exercise ST segment                  |
| ca        | Number of major vessels colored by fluoroscopy     |
| thal      | Thalassemia test result                            |
| num       | Diagnosis of heart disease (target variable)       |

#### Target Variable

**num** represents the presence of heart disease:

* 0 = Less than 50% diameter narrowing (no significant heart disease)
* 1 = Greater than 50% diameter narrowing (heart disease present)

The target variable will be used to train classification models that predict the presence of heart disease.

---

### Protected Attributes

For the fairness and ethics component of this project, we focus on the following protected attributes:

#### Sex

* Male
* Female

#### Age

Age may influence both disease prevalence and model performance, making it an important attribute for fairness analysis.

---

### Proposed Research Questions

The goal of this project is not only to predict heart disease but also to evaluate whether machine learning models behave fairly across demographic groups.

#### Research Question 1

**Does a model trained on this dataset underdiagnose the risk of heart disease in women?**

This question investigates whether female patients are more likely to receive false negative predictions than male patients.

#### Research Question 2

**Does model performance differ across age groups?**

This question examines whether prediction accuracy, sensitivity, specificity, or error rates vary between younger and older patients.

#### Research Question 3

**Does improving fairness reduce predictive performance?**

This question evaluates the trade-off between fairness and clinical effectiveness by comparing model performance before and after fairness interventions.

#### Research Question 4

**Are there measurable differences in false positive and false negative rates between demographic groups?**

This question investigates whether certain groups experience disproportionate prediction errors.

---

### Project Goal

The primary goal of this project is to develop a machine learning model that predicts the presence of heart disease and to evaluate whether that model performs fairly across demographic groups defined by sex and age.

The project will analyze both predictive performance and fairness metrics to understand potential biases that may affect clinical decision-making.

---

## 2. Decision-Making Scenario

This project will be using logistic regression to support heart disease risk assessment. The model predicts whether a patient is likely to have clinically significant heart disease based on demographic information, medical history, and diagnostic measurements.

The main decision-making scenario is a hospital evaluating whether a logistic regression model should be deployed as part of a clinical decision-support system. Before being deployed the model must produce accurate predictions and be equitable across different demographic groups. 

The machine learning task is a binary classification problem. The model estimates the probability that a patient has heart disease and classifies patients into either a heart disease or no heart disease category. Because logistic regression is easily interpretable, the explanation interface can display the contribution of individual features through model coefficients and feature importance analysis. 

Several constraints must be considered. Any incorrect decisions can negatively affect patient outcomes. Because of this the decision requires transparency and accountability. False negative predictions may delay diagnosis and treatment, while false positive predictions may result in unnecessary medical procedures and increased healthcare costs. Additionally it is critical that the model preforms fairly because if not it can further contribute to existing healthcare disparities. 

---

## 3. Stakeholder Analysis

### Overview of Key Stakeholders
1. **Patient:** The primary subject of the heart disease prediction model.
2. **Healthcare Provider (Doctor):** The primary user integrating model insights into clinical practice.
3. **ML Developer / Expert:** The technical creator responsible for building, tuning, and maintaining the model.

---

### 3.1 Stakeholder Analysis: Patient

#### A. Stakeholder Expertise Matrix
* **ML Context:**
    * *Formal:* None. Does not understand algorithmic operations, training mechanics, or mathematical modeling.
    * *Instrumental:* Low. Minimal familiarity with technical model interfaces; needs basic web/app navigation.
    * *Personal:* Varies. May possess preconceived anxiety, skepticism, or blind trust regarding automated systems.
* **Data Domain Context (Cardiology):**
    * *Formal:* None. Lacks official medical training.
    * *Instrumental:* Low. Limited to using basic home tools like consumer-grade blood pressure monitors.
    * *Personal:* High. Profound knowledge of their own lived experience, personal medical history, habits, and symptoms.
* **Milieu Context:**
    * *Formal:* None.
    * *Instrumental:* None.
    * *Personal:* High. Deeply integrated into their own daily socio-cultural environment, financial limitations, and lifestyle constraints.

#### B. Stakeholder Needs Pyramid
* **Goal:** Building trust in the model (G2)
* **Objectives:** 
    * *O3:* Understand how to incorporate the model’s output into downstream actions (e.g., lifestyle changes).
    * *O5:* Understand how one’s personal health data is being used.
* **Tasks:** 
    * *T4:* Understand the influence of different factors on the model's output (e.g., identifying which daily habits heavily weighted the score).

#### C. Key Questions
* **[T4]** What specific factors or behaviors increased my heart disease risk score?
* **[G2/T1]** How reliable is this prediction, and can I genuinely trust it to make health choices?
* **[O3]** What concrete, actionable things can I do now to lower my risk?
* **[O5]** Who has access to the medical data I input into this app?

---

### 3.2 Stakeholder Analysis: Healthcare Provider (Doctor)

#### A. Stakeholder Expertise Matrix
* **ML Context:**
    * *Formal:* Low to None. Typically lacks rigorous computer science training or knowledge of loss functions/weightings.
    * *Instrumental:* Medium. Accustomed to operating standard clinical software tools and interpreting digital dashboards.
    * *Personal:* Low to Medium. Varies based on individual openness to clinical AI tools.
* **Data Domain Context (Cardiology):**
    * *Formal:* High. Certified medical degrees, deep expertise in cardiac risk factors, pathology, and therapeutics.
    * *Instrumental:* High. Proficient in diagnostic tools (ECGs, stress tests) and interpreting lab reports.
    * *Personal:* High. Rich experiential knowledge derived from diagnosing and treating thousands of unique patients.
* **Milieu Context:**
    * *Formal:* High. Deep awareness of legal clinical guidelines, medical accountability, and hospital compliance protocols.
    * *Instrumental:* High. Masters the practical workflows, time constraints, and software architectures of hospital operations.
    * *Personal:* High. Expert in patient interaction dynamics, empathy, and professional communication.

#### B. Stakeholder Needs Pyramid
* **Goal:** Understanding the model (G1) to maintain clinical safety and diagnostic accuracy.
* **Objectives:**
    * *O4:* Justify or explain actions influenced by a model’s output (e.g., explaining to a patient or a peer why a certain aggressive treatment is chosen).
    * *O7:* Contest a decision or risk score made by the model if it conflicts with physical clinical observations.
* **Tasks:**
    * *T1:* Assess the reliability and confidence bounds of a given prediction.
    * *T5:* Understand the model's underlying strengths, edge cases, and systemic limitations.

#### C. Key Questions
* **[T4/O4]** Which features or physiological markers contributed most to this patient being classified as high-risk?
* **[T1]** What is the exact confidence level or uncertainty interval of this specific prediction?
* **[T5]** Are there specific demographics or co-morbidities where this model's accuracy drops significantly?
* **[O7]** How can I override or flag an erroneous model prediction within the clinical report?

---

### 3.3 Stakeholder Analysis: ML Developer / Expert

#### A. Stakeholder Expertise Matrix
* **ML Context:**
    * *Formal:* High. Advanced education in mathematics, data science pipelines, algorithms, and training optimization.
    * *Instrumental:* High. Seamless use of coding environments (Python, PyTorch), version control, and model monitoring architectures.
    * *Personal:* High. Deep understanding of systemic algorithmic quirks, optimization constraints, and bias patterns.
* **Data Domain Context (Cardiology):**
    * *Formal:* Low to Medium. Relies on mapped definitions of feature columns; lacks foundational medical training.
    * *Instrumental:* Low. Knows how to preprocess or clean a medical dataset, but cannot interpret raw diagnostic images or biological signs natively.
    * *Personal:* None. No lived experience treating or managing patient care.
* **Milieu Context:**
    * *Formal:* Medium. Basic awareness of tech ethics frameworks, open-source compliance, and general data regulation (GDPR / AI Act).
    * *Instrumental:* High. Embedded inside development agile cycles, software engineering standards, and deployment pipelines.
    * *Personal:* High. Shares the culture, vocabulary, and values of the technical software engineering community.

#### B. Stakeholder Needs Pyramid
* **Goal:** Understanding the model (G1) for optimization, validation, and system debugging.
* **Objectives:**
    * *O1:* Debug a model or understand why it makes errors on specific patient cohorts.
    * *O2:* Ensure compliance with fair housing, safety, or non-discriminatory regulatory laws.
* **Tasks:**
    * *T3:* Understand the global extent of information and feature dependencies the model relies on.
    * *T5:* Continually document and audit the model's core strengths and limitations.

#### C. Key Questions
* **[O1]** Why did the model produce false negatives for this particular sub-population of patients?
* **[T3]** Are there highly correlated features causing colinearity and inflating certain feature importance scores?
* **[O2]** Does the prediction output exhibit any statistical or historical bias across different demographic groups?
* **[T5]** How does shifting the decision threshold affect the trade-off between sensitivity and specificity?

---



## 4. Prototyping

### Defining Target Audience

* Healthcare provider / Doctor

### Individual sketches (crazy 4)

* Uploaded to the repo

### Group low-fideility prototype sketch

* Uploaded to the repo

### Scenario Walkthrough
Our interactive explanation interface is designed to support a **Healthcare Provider (Doctor)** in evaluating whether to trust the model’s heart disease risk prediction for a specific patient. 

* **First Contact**: The doctor logs into the clinical dashboard and opens a patient's electronic health record. Individual patient information is on the left sidebar
* **Decision Support:** In the center of the screen, there is a clear binary prediction: **"High Risk of Heart Disease"** or **"Low Risk of Heart Disease"** along with a raw risk probability (e.g., 78%). The score is color-coded (Red for High Risk, Green for Low Risk) to give immediate clinical situational awareness.
* **Uncertainty:** The risk score is accompanied by a 95% Confidence Interval (e.g., `[72% - 84%]`). 
* **Explanations:** The interface provides two levels of explanation:
   * *Global Context:* A baseline chart showing the most heavily weighted risk factors across the entire underlying Logistic Regression model.
   * *Local Context:* A patient-specific breakdown showing exactly which of the patient's measurements (e.g., an elevated `oldpeak` ST depression or high cholesterol) drove this specific high-risk score.
5. **Detail:** Raw mathematical model weights are hidden. Instead, weights are converted into simple relative impact bars and plain language explanations (e.g., *"This patient's maximum heart rate of 142 beats/min increased their risk score by 15%"*), allowing the doctor to quickly cross-examine the AI with their own clinical experience.


---

## 5. Interview

### A. Goal of the User Study

The goal of this interview is to understand how healthcare providers perceive and interact with an AI-based heart disease risk prediction tool. We aim to explore trust, interpretability needs, decision-making behavior, and potential concerns regarding safety, fairness, and usability.

### B. Consent

Before starting the interview, participants will be informed that:

The session is part of a student research project
Their responses will be used for analysis and presentation
Participation is voluntary and they may stop at any time
No personal identifying information will be stored

Consent will be explicitly requested:
“Do you agree to participate and allow us to use your answers for academic evaluation and presentation purposes?”

### C. Introduction to the Scenario

We are developing a clinical decision-support tool that uses a logistic regression model to estimate the risk of heart disease in patients.

Logistic regression is a statistical machine learning model that is commonly used for binary classification tasks, meaning it predicts one of two possible outcomes (in this case: presence or absence of heart disease). It estimates the probability of an outcome by modeling how different patient features (such as age, cholesterol, and blood pressure) contribute to the likelihood of disease. One key advantage of logistic regression is that it is interpretable, meaning we can directly understand how each feature influences the final prediction through model coefficients.

We chose logistic regression for this project because it is:

- Clinically interpretable, which is essential in healthcare settings where transparency is required
- Simple and well-understood, making it easier for medical professionals to trust and validate
- Suitable for small-to-medium datasets, such as the UCI heart disease dataset
- A strong baseline model for binary medical risk prediction tasks

The tool is designed to assist healthcare professionals by providing:

- A predicted probability of heart disease
- A binary risk classification (high / low risk)
- Explanations of which medical factors influenced the prediction
- An indication of model uncertainty

The final medical decision always remains with the doctor.

### D. Warm-up Questions (Semi-structured)
 1. Do you currently use any digital tools or software in clinical decision-making?
 2. Have you ever used AI-based or automated decision support systems before?
 3. What do you think makes a clinical tool trustworthy?
 4. How comfortable are you with relying on algorithmic recommendations in medical contexts?

### E. Prototype Interaction 

Participants will be shown a simulated interface of the heart disease risk dashboard. They will be asked to think aloud while exploring the system.

#### E.1 Task-based Scenarios :
 1. You are reviewing a patient with a predicted high risk of heart disease. How would you interpret this result?
 2. A patient has a 55% risk score. What would you do next based on this information?
 3. The system shows that cholesterol and ST depression are the main risk drivers. Does this influence your decision?
 4. The model predicts low risk, but the patient reports chest pain. What would you do?
 5. Compare two patients: one high risk with narrow confidence, one medium risk with wide confidence. Which would you prioritize?

 Follow-up prompt after each task:

 “What would you do next?”
 “What information would you need to feel confident?”
    
#### E.2 Open-ended Feedback Questions
 1. What do you think about the way the risk score is displayed?
 2. Are the explanations of feature importance helpful or overwhelming?
 3. How much uncertainty information do you need to trust a prediction?
 4. What would make you distrust this system?
 5. How would you integrate this tool into your current workflow?
 6. What information is missing that you would expect in a real clinical system?
 7. Do you think this system could reduce or increase clinical workload? Why?

### F. Closing:
At the end of the interview, we will thank the participant for their time and participation, give them the opportunity to share any final thoughts or concerns, and briefly ask if they have any additional feedback about the system or the interview. We will then confirm once more that their responses will be used only for academic evaluation and presentation purposes, and formally conclude the session.
