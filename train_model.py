import pandas as pd
import pickle
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import numpy as np

def train_and_save():
    print("=" * 50)
    print("🚀 Starting Model Training...")
    print("=" * 50)
    
    print("\n📂 Loading dataset...")
    df = pd.read_csv("job_dataset.csv")
    print(f"✅ Loaded {len(df)} rows")
    
    print("\n🔢 Encoding categorical data...")
    le_degree = LabelEncoder()
    le_spec = LabelEncoder()
    le_job = LabelEncoder()
    
    df['Degree_Encoded'] = le_degree.fit_transform(df['Degree'])
    df['Spec_Encoded'] = le_spec.fit_transform(df['Specialization'])
    df['JobRole_Encoded'] = le_job.fit_transform(df['JobRole'])
    
    print(f"✅ Degrees: {list(le_degree.classes_)}")
    print(f"✅ Specializations: {list(le_spec.classes_)}")
    print(f"✅ Job Roles: {list(le_job.classes_)}")
    
    X = df[['Degree_Encoded', 'Spec_Encoded', 'CGPA']]
    y = df['JobRole_Encoded']
    
    print("\n📊 Splitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("\n🤖 Training Decision Tree Classifier...")
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    print("✅ Model trained successfully!")
    
    print("\n📈 Evaluating model...")
    train_accuracy = accuracy_score(y_train, model.predict(X_train))
    test_accuracy = accuracy_score(y_test, model.predict(X_test))
    
    print(f"✅ Training Accuracy: {train_accuracy:.2%}")
    print(f"✅ Testing Accuracy: {test_accuracy:.2%}")
    
    print("\n📋 Confusion Matrix:")
    cm = confusion_matrix(y_test, model.predict(X_test))
    print(cm)
    
    print("\n💾 Saving model and encoders...")
    
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print("✅ model.pkl saved")
    
    encoders = {
        'degree': le_degree,
        'specialization': le_spec,
        'job': le_job
    }
    with open('encoders.pkl', 'wb') as f:
        pickle.dump(encoders, f)
    print("✅ encoders.pkl saved")
    
    with open('model_accuracy.txt', 'w') as f:
        f.write(f"{test_accuracy}")
    print("✅ model_accuracy.txt saved")
    
    print("\n" + "=" * 50)
    print("🎉 TRAINING COMPLETE!")
    print("✅ You can now run: streamlit run app.py")
    print("=" * 50)

if __name__ == "__main__":
    train_and_save()