import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

print("Incarcarea setului de date")

statlog_image_segmentation = fetch_ucirepo(id=147) 
  
X = statlog_image_segmentation.data.features 
y = statlog_image_segmentation.data.targets 

print(statlog_image_segmentation.metadata) 
print(statlog_image_segmentation.variables) 

df = pd.concat([X, y], axis=1)

print("Curatarea datelor")
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

X = df[X.columns]

y = df[y.columns[0]]

print("Generare grafice")

plt.figure(figsize=(10, 6))
sns.countplot(x=y, palette='viridis')
plt.title('Distributia Claselor în Setul de Date')
plt.xlabel('Clasa')
plt.ylabel('Numar de instante')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('1_distributie_clase.png')
plt.show()

print("\nAbaliza statistica descriptiva")
stats_desc = X.describe()
print(stats_desc)
stats_desc.to_csv('analiza_statistica.csv')

variante = X.var().sort_values(ascending=False)
top_caracteristici = variante.head(4).index

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()
for i, feature in enumerate(top_caracteristici):
    sns.histplot(X[feature], kde=True, ax=axes[i], color='skyblue')
    axes[i].set_title(f'Distributia pentru {feature}')
    axes[i].set_xlabel('Valoare')
    axes[i].set_ylabel('Frecventa')
plt.tight_layout()
plt.savefig('2_histograme_caracteristici.png')
plt.show()

le = LabelEncoder()
y_encoded = le.fit_transform(y)

X_corr = X.copy()
X_corr['Tinta_Codificata'] = y_encoded

plt.figure(figsize=(16, 12))
corr_matrix = X_corr.corr(method='pearson')
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm')
plt.title('Matrice de Corelatie (Pearson)')
plt.tight_layout()
plt.savefig('3_heatmap_corelatie.png')
plt.show()

X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

n_features = len(X_train.columns) 

jumate = max(1, n_features // 2)
sfert = max(1, n_features // 4)

arhitecturi_straturi = [
    (n_features,),
    (jumate,),
    
    (n_features, n_features),
    (n_features, jumate),
    (jumate, jumate),
    (jumate, sfert)
]

param_grid = {
    'hidden_layer_sizes': arhitecturi_straturi,
    'learning_rate_init': [0.1, 0.01],
    'activation': ['relu'],
    'solver': ['adam'],
    'max_iter': [500]
}

print("\nCautare hiperparametri")
mlp = MLPClassifier(random_state=42)

grid_search = GridSearchCV(estimator=mlp, param_grid=param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=1)
grid_search.fit(X_train_scaled, y_train)

#mlp = MLPClassifier(hidden_layer_sizes=(10,), activation='relu', solver='adam')

print(f"\nCei mai buni parametri gasiti: {grid_search.best_params_}")

best_mlp = grid_search.best_estimator_
y_pred = best_mlp.predict(X_test_scaled)

print("\nRaport de Clasificare pe setul de test:")
print(classification_report(y_test, y_pred, target_names=[str(c) for c in le.classes_]))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[str(c) for c in le.classes_])
disp.plot(cmap='Blues', ax=plt.gca(), xticks_rotation=45)
plt.title('Matricea de Confuzie')
plt.tight_layout()
plt.savefig('4_matrice_confuzie.png')
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(best_mlp.loss_curve_, color='red', linewidth=2)
plt.title('Evolutia Functiei de Pierdere (Loss Curve)')
plt.xlabel('Număr de Epoci (Iterații)')
plt.ylabel('Loss (Eroare)')
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('5_loss_curve.png')
plt.show()