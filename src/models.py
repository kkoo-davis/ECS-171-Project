from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def get_model(model_name, random_state):
  if model_name == "lr":
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=random_state))
  if model_name == "lr_weak_reg":
    return make_pipeline(StandardScaler(), LogisticRegression(C=1e4, max_iter=5000, random_state=random_state))
  if model_name == "mlp_small":
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(20,), activation="logistic"))
  if model_name == "mlp_large":
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 64), activation="logistic"))
  if model_name == "rf":
    return RandomForestClassifier(n_estimators=100, random_state=random_state)

