# Simple mediation using two regressions (Baron & Kenny-style + indirect effect via Sobel)
import numpy as np
import statsmodels.api as sm

def sobel_indirect_effect(X, M, Y):
    X = sm.add_constant(X)
    a_model = sm.OLS(M, X).fit()
    b_model = sm.OLS(Y, sm.add_constant(np.column_stack([M, X[:,1:]]))).fit()
    a = a_model.params[1]; b = b_model.params[1]
    sa = a_model.bse[1]; sb = b_model.bse[1]
    indirect = a*b
    se = np.sqrt(b*b*sa*sa + a*a*sb*sb)
    z = indirect / se if se>0 else np.nan
    return {'a':a, 'b':b, 'indirect':indirect, 'z':z, 'p':2*(1-0.5*abs(z)) if np.isfinite(z) else np.nan}
