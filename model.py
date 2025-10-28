import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

class StudentPerformanceModel:
    def __init__(self):
        self.model = LinearRegression()
        self.is_trained = False
        
    def load_data(self, file_path):
        """Load and explore the dataset"""
        try:
            self.df = pd.read_csv(file_path)
            print("Dataset loaded successfully!")
            print(f"Dataset shape: {self.df.shape}")
            print("\nFirst 5 rows:")
            print(self.df.head())
            print("\nDataset info:")
            print(self.df.info())
            print("\nDescriptive statistics:")
            print(self.df.describe())
            return True
        except Exception as e:
            print(f"Error loading data: {e}")
            return False
    
    def explore_data(self):
        """Explore the data with visualizations"""
        # Check for missing values
        print("\nMissing values:")
        print(self.df.isnull().sum())
        
        # Visualize correlations
        plt.figure(figsize=(10, 8))
        numeric_columns = self.df.select_dtypes(include=[np.number]).columns
        correlation_matrix = self.df[numeric_columns].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        plt.show()
        
        # Distribution of target variable (grades)
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 3, 1)
        target_col = 'Performance Index' if 'Performance Index' in self.df.columns else self.df.columns[-1]
        sns.histplot(self.df[target_col], kde=True)
        plt.title('Distribution of Performance Index')
        
        plt.subplot(1, 3, 2)
        study_col = 'Hours Studied' if 'Hours Studied' in self.df.columns else self.df.columns[0]
        sns.scatterplot(x=study_col, y=target_col, data=self.df)
        plt.title('Study Hours vs Performance')
        
        plt.subplot(1, 3, 3)
        if 'Sleep Hours' in self.df.columns:
            sns.scatterplot(x='Sleep Hours', y=target_col, data=self.df)
            plt.title('Sleep Hours vs Performance')
        elif 'Extracurricular Activities' in self.df.columns:
            sns.boxplot(x='Extracurricular Activities', y=target_col, data=self.df)
            plt.title('Performance by Extracurricular Activities')
        
        plt.tight_layout()
        plt.show()

    def preprocess_data(self):
        """Preprocess the data for training"""
        # Handle missing values
        self.df = self.df.dropna()
        
        print("Column names in dataset:", self.df.columns.tolist())
        print("\nData types:")
        print(self.df.dtypes)
        
        # Convert categorical variables - handle different possible column names
        extracurricular_columns = [
            'Extracurricular Activities', 
            'Extracurricular_Activities',
            'extracurricular',
            'activities'
        ]
        
        for col in extracurricular_columns:
            if col in self.df.columns:
                print(f"Converting column '{col}' from categorical to numeric")
                print(f"Unique values before conversion: {self.df[col].unique()}")
                
                # Map different possible values to numeric
                if self.df[col].dtype == 'object':
                    # Handle different string representations
                    value_mapping = {
                        'Yes': 1, 'yes': 1, 'YES': 1, '1': 1, 1: 1,
                        'No': 0, 'no': 0, 'NO': 0, '0': 0, 0: 0
                    }
                    self.df[col] = self.df[col].map(value_mapping)
                    
                    # Handle any unmapped values by setting to 0
                    self.df[col] = self.df[col].fillna(0).astype(int)
                
                print(f"Unique values after conversion: {self.df[col].unique()}")
                break
        
        # Select features and target based on your actual dataset
        feature_columns = []
        target_column = ''
        
        # Map common column names from your dataset
        column_mapping = {
            'study': ['Hours Studied', 'Study_Hours', 'study_hours', 'hours_studied'],
            'attendance': ['Attendance', 'attendance_rate', 'Attendance_Rate'],
            'extracurricular': ['Extracurricular Activities', 'Extracurricular_Activities'],
            'sleep': ['Sleep Hours', 'sleep_hours', 'Sleep_Hours'],
            'performance': ['Performance Index', 'Grades', 'Score', 'Performance']
        }
        
        # Find matching columns
        for feature_type, possible_names in column_mapping.items():
            for name in possible_names:
                if name in self.df.columns:
                    if feature_type == 'performance':
                        target_column = name
                    else:
                        feature_columns.append(name)
                    break
        
        # If we didn't find the expected columns, use all numeric columns except the target
        if not feature_columns or not target_column:
            numeric_columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
            if not target_column:
                target_column = 'Performance Index' if 'Performance Index' in self.df.columns else numeric_columns[-1]
            if not feature_columns:
                feature_columns = [col for col in numeric_columns if col != target_column]
        
        self.X = self.df[feature_columns]
        self.y = self.df[target_column]
        
        print(f"Final Features: {feature_columns}")
        print(f"Final Target: {target_column}")
        print(f"Feature data types: {self.X.dtypes}")
        print(f"Feature shape: {self.X.shape}")
        print(f"Target shape: {self.y.shape}")
        
        # Verify all features are numeric
        for col in feature_columns:
            if self.X[col].dtype == 'object':
                print(f"WARNING: Column '{col}' is still object type. Attempting to convert to numeric...")
                self.X[col] = pd.to_numeric(self.X[col], errors='coerce')
        
        # Drop any rows with NaN values that might have been created during conversion
        self.X = self.X.dropna()
        self.y = self.y.loc[self.X.index]
        
        print(f"Final feature shape after cleaning: {self.X.shape}")
        print(f"Final target shape after cleaning: {self.y.shape}")

    def train_model(self, test_size=0.2, random_state=42):
        """Train the linear regression model"""
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state
        )
        
        # Train the model
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        
        # Calculate metrics
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        print("\nModel Performance Metrics:")
        print(f"Mean Absolute Error (MAE): {mae:.2f}")
        print(f"Mean Squared Error (MSE): {mse:.2f}")
        print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
        print(f"R² Score: {r2:.2f}")
        
        # Plot actual vs predicted
        plt.figure(figsize=(10, 4))
        
        plt.subplot(1, 2, 1)
        plt.scatter(y_test, y_pred, alpha=0.7)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual Performance')
        plt.ylabel('Predicted Performance')
        plt.title('Actual vs Predicted Performance')
        
        plt.subplot(1, 2, 2)
        residuals = y_test - y_pred
        plt.scatter(y_pred, residuals, alpha=0.7)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Performance')
        plt.ylabel('Residuals')
        plt.title('Residual Plot')
        
        plt.tight_layout()
        plt.show()
        
        return X_train, X_test, y_train, y_test, y_pred

    def predict_performance(self, hours_studied, sleep_hours, extracurricular):
        """Predict student performance based on input features"""
        if not self.is_trained:
            raise Exception("Model not trained yet. Please train the model first.")
        
        # Get the actual feature names used during training
        feature_names = self.X.columns.tolist()
        print(f"Model expects features in this order: {feature_names}")
        
        # Create input array in the correct order
        input_data = []
        for feature in feature_names:
            if 'study' in feature.lower() or 'hour' in feature.lower() and 'sleep' not in feature.lower():
                input_data.append(hours_studied)
            elif 'sleep' in feature.lower():
                input_data.append(sleep_hours)
            elif 'extra' in feature.lower() or 'activity' in feature.lower():
                input_data.append(extracurricular)
            else:
                # Default value for unexpected features
                input_data.append(0)
        
        input_array = np.array([input_data])
        prediction = self.model.predict(input_array)
        
        return prediction[0]

    def save_model(self, file_path='student_performance_model.pkl'):
        """Save the trained model"""
        joblib.dump(self.model, file_path)
        print(f"Model saved as {file_path}")

    def load_model(self, file_path='student_performance_model.pkl'):
        """Load a trained model"""
        self.model = joblib.load(file_path)
        self.is_trained = True
        print(f"Model loaded from {file_path}")