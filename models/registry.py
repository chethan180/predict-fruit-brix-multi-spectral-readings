# every model with the small grid of settings that is tried by the inner CV
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, ElasticNet, HuberRegressor, Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

ALPHAS = list(np.logspace(-3, 3, 13))


def scaled(model):
    return make_pipeline(StandardScaler(), model)


# name -> (family, function that builds the model, grid)
MODELS = {
    "Linear regression": ("linear", lambda: scaled(LinearRegression()), {}),
    "Ridge": ("linear", lambda: scaled(Ridge()), {"ridge__alpha": ALPHAS}),
    "Lasso": ("linear", lambda: scaled(Lasso(max_iter=20000)), {"lasso__alpha": ALPHAS[:10]}),
    "Elastic net": ("linear", lambda: scaled(ElasticNet(max_iter=20000)),
                    {"elasticnet__alpha": ALPHAS[:10], "elasticnet__l1_ratio": [0.2, 0.5, 0.8]}),
    "Bayesian ridge": ("linear", lambda: scaled(BayesianRidge()), {}),
    "Huber": ("linear", lambda: scaled(HuberRegressor(max_iter=2000)), {"huberregressor__alpha": [0.001, 0.1, 10]}),
    "PCR": ("latent", lambda: make_pipeline(StandardScaler(), PCA(), LinearRegression()),
            {"pca__n_components": list(range(1, 13))}),
    "PLS": ("latent", lambda: scaled(PLSRegression(scale=False)),
            {"plsregression__n_components": list(range(1, 13))}),
    "k nearest neighbours": ("neighbours", lambda: scaled(KNeighborsRegressor()),
                             {"kneighborsregressor__n_neighbors": [3, 5, 9, 15, 25],
                              "kneighborsregressor__weights": ["uniform", "distance"]}),
    "SVR linear": ("SVM", lambda: scaled(SVR(kernel="linear")), {"svr__C": [0.01, 0.1, 1, 10]}),
    "SVR rbf": ("SVM", lambda: scaled(SVR(kernel="rbf")),
                {"svr__C": [0.1, 1, 10, 100], "svr__gamma": [0.005, 0.02, 0.1]}),
    "Kernel ridge rbf": ("kernel", lambda: scaled(KernelRidge(kernel="rbf")),
                         {"kernelridge__alpha": [0.01, 0.1, 1, 10], "kernelridge__gamma": [0.005, 0.02, 0.1]}),
    "Gaussian process": ("kernel", lambda: scaled(GaussianProcessRegressor(
        kernel=ConstantKernel() * RBF(3.0) + WhiteKernel(1.0), normalize_y=True)), {}),
    "Decision tree": ("trees", lambda: DecisionTreeRegressor(random_state=0),
                      {"max_depth": [1, 2, 3, 5], "min_samples_leaf": [5, 15]}),
    "Random forest": ("trees", lambda: RandomForestRegressor(200, random_state=0),
                      {"min_samples_leaf": [3, 10], "max_features": [0.33, 1.0]}),
    "Extra trees": ("trees", lambda: ExtraTreesRegressor(200, random_state=0),
                    {"min_samples_leaf": [3, 10], "max_features": [0.33, 1.0]}),
    "Gradient boosting": ("trees", lambda: GradientBoostingRegressor(n_estimators=150, random_state=0),
                          {"max_depth": [1, 2], "learning_rate": [0.01, 0.05]}),
    "Hist gradient boosting": ("trees", lambda: HistGradientBoostingRegressor(max_iter=150, random_state=0),
                               {"max_depth": [1, 3], "learning_rate": [0.02, 0.1]}),
}
