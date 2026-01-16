import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression

def train_and_save_model():
    # training data
    x = np.array([[1],[2],[3],[4],[5],[6]])
    y = np.array([0,0,0,1,1,1])

    model = LogisticRegression()
    model.fit(x,y)

    # save the model
    with open('model/model.pkl','wb') as file:
        pickle.dump(model, file)

    print("Model trained and saved successfully")

if __name__ == "__main__":
    train_and_save_model()