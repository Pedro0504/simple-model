"importar librerías"
import pickle
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

"Necesito crear un conjunto de variables a medir"

X,y = fetch_openml("mnist_784", version=1, return_X_y=True)
"""
Se utiliza el método train_test_split para dividir los datasets en pedazos
para entrenar y otros para probar
"""
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2)

"Se declara el modelo y las porciones del dataset que se emplea"
clf = RandomForestClassifier(n_jobs=-1)
clf.fit(X_train, y_train)

print(clf.score(X_test, y_test))

"Hacer el dump del modelo"
with open('mnist_model.pkl', 'wb') as f:
    pickle.dump(clf, f)
