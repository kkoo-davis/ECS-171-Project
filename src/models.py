from sklearn.linear_model import LogisticRegression

def get_model(model_name, random_state):
  if model_name == "lr":
    return LogisticRegression(max_iter=1000, random_state=random_state)
  if model_name == "lr_weak_reg":
    return LogisticRegression(C=1e4, max_iter=5000, random_state=random_state)
  if model_name == "rf":
    return None # TODO

