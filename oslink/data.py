import numpy as np, pandas as pd

def generate_synthetic_cohort(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 85, size=n)
    sex = rng.choice(['F','M'], size=n, p=[0.52,0.48])
    smoker = rng.binomial(1, p=0.22 + 0.002*(age-40).clip(min=0), size=n)
    bmi = rng.normal(26 + 0.06*(age-40), 4.5, size=n).clip(16, 48)
    # systemic: diabetes, hypertension (linked to bmi/age)
    diabetes_prob = 1/(1+np.exp(-( -6 + 0.07*(age-45) + 0.15*(bmi-27) + 0.8*smoker )))
    diabetes = rng.binomial(1, diabetes_prob)
    htn_prob = 1/(1+np.exp(-( -2.5 + 0.06*(age-50) + 0.05*(bmi-27) + 0.3*smoker )))
    htn = rng.binomial(1, htn_prob)
    # oral conditions: periodontitis, caries; mediators: HbA1c proxy
    hba1c = rng.normal(5.4 + 0.9*diabetes + 0.02*(bmi-27), 0.5, size=n)
    perio_prob = 1/(1+np.exp(-( -4 + 0.04*(age-40) + 0.12*(bmi-27) + 0.6*smoker + 0.35*diabetes )))
    perio = rng.binomial(1, perio_prob)
    caries_prob = 1/(1+np.exp(-( -1.5 + 0.02*(age-35) + 0.25*smoker - 0.03*(bmi-27) )))
    caries = rng.binomial(1, caries_prob)
    # time-to-event for tooth loss (years), influenced by perio, diabetes
    base_hazard = np.exp(-3 + 0.9*perio + 0.5*diabetes + 0.02*(age-50))
    tloss = rng.exponential(1/(base_hazard+1e-6), size=n)
    cens = rng.binomial(1, 0.7, size=n)
    followup = np.minimum(tloss, rng.uniform(0.5, 8, size=n))  # observed time
    event = (tloss <= followup).astype(int)
    df = pd.DataFrame(dict(
        age=age, sex=sex, smoker=smoker, bmi=bmi.round(1),
        diabetes=diabetes, htn=htn, hba1c=hba1c.round(2),
        periodontitis=perio, caries=caries,
        t_years=followup.round(2), event=event
    ))
    return df
