from oslink.data import generate_synthetic_cohort
def test_synth_shape():
    df = generate_synthetic_cohort(n=100, seed=0)
    assert df.shape[0] == 100
    for col in ['age','bmi','diabetes','periodontitis','t_years','event']:
        assert col in df.columns
