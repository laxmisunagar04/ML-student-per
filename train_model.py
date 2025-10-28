from model import StudentPerformanceModel

def main():
    # Initialize model
    student_model = StudentPerformanceModel()
    
    # Load data
    if student_model.load_data('data/student_data.csv'):
        # Explore data
        student_model.explore_data()
        
        # Preprocess data
        student_model.preprocess_data()
        
        # Train model
        student_model.train_model()
        
        # Save model
        student_model.save_model()
        
        # Test prediction with your actual features
        try:
            prediction = student_model.predict_performance(
                hours_studied=5, 
                sleep_hours=7,  # Added sleep hours parameter
                extracurricular=1
            )
            print(f"\nSample Prediction: {prediction:.2f}")
        except Exception as e:
            print(f"Prediction test failed: {e}")

if __name__ == "__main__":
    main()