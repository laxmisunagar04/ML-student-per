import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from model import StudentPerformanceModel
import joblib

# Page configuration
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

def initialize_model():
    """Initialize the model in session state if it doesn't exist"""
    if 'student_model' not in st.session_state:
        st.session_state.student_model = StudentPerformanceModel()
    return st.session_state.student_model

def main():
    # Header
    st.markdown('<h1 class="main-header">🎓 Student Performance Predictor</h1>', unsafe_allow_html=True)
    
    # Initialize model using session state
    student_model = initialize_model()
    
    # Sidebar
    st.sidebar.title("Navigation")
    app_mode = st.sidebar.selectbox("Choose the app mode",
        ["Home", "Data Exploration", "Performance Prediction", "About"])
    
    if app_mode == "Home":
        show_home()
    elif app_mode == "Data Exploration":
        show_data_exploration(student_model)
    elif app_mode == "Performance Prediction":
        show_prediction(student_model)
    elif app_mode == "About":
        show_about()

def show_home():
    st.write("""
    ## Welcome to the Student Performance Prediction System!
    
    This application predicts student academic performance based on various factors 
    using machine learning.
    
    ### Features:
    - 📊 **Data Exploration**: Visualize and understand student data
    - 🔮 **Performance Prediction**: Predict performance based on input parameters
    - 📈 **Model Insights**: View model performance and statistics
    
    ### How to use:
    1. Start with **Data Exploration** to understand the dataset
    2. Use **Performance Prediction** to get performance predictions
    3. Train or load the model as needed
    
    **Important**: After training the model, it will be available for predictions until you clear the session.
    
    Get started by selecting an option from the sidebar!
    """)

def show_data_exploration(student_model):
    st.header("📊 Data Exploration")
    
    if st.button("Load and Explore Data"):
        with st.spinner("Loading data..."):
            if student_model.load_data('data/student_data.csv'):
                student_model.preprocess_data()
                
                # Show basic statistics
                st.subheader("Dataset Overview")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Total Students", student_model.df.shape[0])
                with col2:
                    st.metric("Number of Features", student_model.df.shape[1])
                with col3:
                    st.metric("Target Variable", "Performance Index")
                with col4:
                    st.metric("Features Used", len(student_model.X.columns))
                
                # Show dataframe
                st.subheader("Student Data Sample")
                st.dataframe(student_model.df.head(10))
                
                # Show dataset info
                st.subheader("Dataset Information")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Data Types:**")
                    st.write(student_model.df.dtypes)
                
                with col2:
                    st.write("**Missing Values:**")
                    missing_data = student_model.df.isnull().sum()
                    st.write(missing_data[missing_data > 0])
                
                # Visualizations
                st.subheader("Data Visualizations")
                
                # Create tabs for different visualizations
                tab1, tab2, tab3 = st.tabs(["Distributions", "Correlations", "Relationships"])
                
                with tab1:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        fig, ax = plt.subplots(figsize=(8, 6))
                        student_model.df['Performance Index'].hist(bins=20, ax=ax)
                        ax.set_title('Distribution of Performance Index')
                        ax.set_xlabel('Performance Index')
                        ax.set_ylabel('Frequency')
                        st.pyplot(fig)
                    
                    with col2:
                        fig, ax = plt.subplots(figsize=(8, 6))
                        student_model.df['Hours Studied'].hist(bins=20, ax=ax)
                        ax.set_title('Distribution of Study Hours')
                        ax.set_xlabel('Hours Studied')
                        ax.set_ylabel('Frequency')
                        st.pyplot(fig)
                
                with tab2:
                    fig, ax = plt.subplots(figsize=(10, 8))
                    numeric_df = student_model.df.select_dtypes(include=[np.number])
                    correlation_matrix = numeric_df.corr()
                    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, ax=ax, fmt='.2f')
                    ax.set_title('Feature Correlation Matrix')
                    st.pyplot(fig)
                
                with tab3:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        fig, ax = plt.subplots(figsize=(8, 6))
                        sns.scatterplot(data=student_model.df, x='Hours Studied', y='Performance Index', ax=ax)
                        ax.set_title('Study Hours vs Performance')
                        st.pyplot(fig)
                    
                    with col2:
                        fig, ax = plt.subplots(figsize=(8, 6))
                        sns.scatterplot(data=student_model.df, x='Sleep Hours', y='Performance Index', ax=ax)
                        ax.set_title('Sleep Hours vs Performance')
                        st.pyplot(fig)
                    
                    # Extracurricular activities impact
                    if 'Extracurricular Activities' in student_model.df.columns:
                        fig, ax = plt.subplots(figsize=(8, 6))
                        # Convert back to Yes/No for better visualization
                        plot_df = student_model.df.copy()
                        plot_df['Extracurricular Activities'] = plot_df['Extracurricular Activities'].map({1: 'Yes', 0: 'No'})
                        sns.boxplot(data=plot_df, x='Extracurricular Activities', y='Performance Index', ax=ax)
                        ax.set_title('Performance by Extracurricular Activities')
                        st.pyplot(fig)

def show_prediction(student_model):
    st.header("🔮 Performance Prediction")
    
    # Model management
    st.subheader("Model Management")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🚀 Train New Model", use_container_width=True):
            with st.spinner("Training model... This may take a few moments."):
                try:
                    # Load and train the model
                    success = student_model.load_data('data/student_data.csv')
                    if success:
                        student_model.preprocess_data()
                        student_model.train_model()
                        student_model.save_model()
                        
                        # Update session state
                        st.session_state.student_model = student_model
                        st.session_state.model_trained = True
                        
                        st.success("✅ Model trained and saved successfully!")
                        st.rerun()  # Refresh to update the status
                    else:
                        st.error("❌ Failed to load data. Please check if the dataset exists.")
                except Exception as e:
                    st.error(f"❌ Error training model: {e}")
    
    with col2:
        if st.button("📥 Load Existing Model", use_container_width=True):
            with st.spinner("Loading model..."):
                try:
                    student_model.load_model()
                    # Update session state
                    st.session_state.student_model = student_model
                    st.session_state.model_trained = True
                    st.success("✅ Model loaded successfully!")
                    st.rerun()  # Refresh to update the status
                except Exception as e:
                    st.error(f"❌ Error loading model: {e}")
    
    with col3:
        if st.button("🔄 Clear Session", use_container_width=True):
            # Clear the model from session state
            if 'student_model' in st.session_state:
                del st.session_state.student_model
            if 'model_trained' in st.session_state:
                del st.session_state.model_trained
            st.rerun()
    
    # Display model status
    model_status = "✅ Trained & Ready" if student_model.is_trained else "❌ Not Trained"
    status_color = "green" if student_model.is_trained else "red"
    
    st.markdown(f"""
    <div class="metric-card">
        <h4>Model Status: <span style="color: {status_color}">{model_status}</span></h4>
        <p>Features available: {', '.join(student_model.X.columns.tolist()) if student_model.is_trained else 'N/A'}</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Show training instructions if model is not trained
    if not student_model.is_trained:
        st.warning("""
        ⚠️ **Before making predictions:**
        1. Click **"Train New Model"** to train a new model on your dataset
        2. Or click **"Load Existing Model"** to load a previously trained model
        """)
    
    # Prediction interface
    st.subheader("Make a Prediction")
    st.write("Adjust the parameters below to predict student performance:")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        hours_studied = st.slider(
            "📚 Hours Studied",
            min_value=0.0,
            max_value=20.0,
            value=5.0,
            step=0.5,
            help="Number of hours spent studying per day"
        )
        st.metric("Selected", f"{hours_studied} hours")
    
    with col2:
        sleep_hours = st.slider(
            "😴 Sleep Hours",
            min_value=0.0,
            max_value=12.0,
            value=7.0,
            step=0.5,
            help="Number of hours slept per night"
        )
        st.metric("Selected", f"{sleep_hours} hours")
    
    with col3:
        extracurricular = st.selectbox(
            "⚽ Extracurricular Activities",
            options=["No", "Yes"],
            help="Participation in extracurricular activities"
        )
        st.metric("Selected", extracurricular)
    
    # Convert extracurricular to numeric
    extracurricular_numeric = 1 if extracurricular == "Yes" else 0
    
    # Make prediction
    if st.button("🎯 Predict Performance", type="primary", use_container_width=True):
        if not student_model.is_trained:
            st.error("🚫 **Please train or load a model first!**")
            st.info("💡 Click the **'Train New Model'** button above to train the model on your dataset.")
        else:
            with st.spinner("Making prediction..."):
                try:
                    prediction = student_model.predict_performance(
                        hours_studied, sleep_hours, extracurricular_numeric
                    )
                    
                    # Display prediction
                    st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
                    st.subheader("📊 Prediction Result")
                    
                    # Create a performance interpretation
                    if prediction >= 90:
                        performance_level = "Excellent"
                        feedback = "Outstanding performance! Keep up the great work!"
                        color = "green"
                        emoji = "🎉"
                    elif prediction >= 80:
                        performance_level = "Very Good"
                        feedback = "Strong performance! You're doing great!"
                        color = "blue"
                        emoji = "👍"
                    elif prediction >= 70:
                        performance_level = "Good"
                        feedback = "Good performance! There's room for improvement."
                        color = "orange"
                        emoji = "✅"
                    elif prediction >= 60:
                        performance_level = "Average"
                        feedback = "Average performance. Consider adjusting your study habits."
                        color = "orange"
                        emoji = "📝"
                    else:
                        performance_level = "Needs Improvement"
                        feedback = "Below average. Focus on improving study consistency."
                        color = "red"
                        emoji = "📚"
                    
                    # Display metrics in columns
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Predicted Score", f"{prediction:.1f}%")
                    
                    with col2:
                        st.metric("Performance Level", performance_level)
                    
                    with col3:
                        st.metric("Status", emoji)
                    
                    # Feedback
                    st.write(f"**Feedback**: :{color}[{feedback}]")
                    
                    # Suggestions for improvement
                    st.subheader("💡 Suggestions for Improvement")
                    
                    if hours_studied < 3:
                        st.write("- **Increase study hours**: Aim for at least 3-4 hours daily")
                    elif hours_studied > 8:
                        st.write("- **Balance study time**: Consider shorter, more focused sessions")
                    
                    if sleep_hours < 6:
                        st.write("- **Improve sleep**: Aim for 7-9 hours of quality sleep")
                    elif sleep_hours > 9:
                        st.write("- **Maintain sleep schedule**: Consistent sleep is key")
                    
                    if extracurricular_numeric == 0:
                        st.write("- **Consider activities**: Extracurricular activities can boost overall performance")
                    
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                except Exception as e:
                    st.error(f"❌ Error making prediction: {e}")
                    st.info("💡 Try training the model again or check the console for detailed error messages.")

def show_about():
    st.header("About This Project")
    
    st.write("""
    ### Student Performance Prediction System
    
    **📋 Project Overview:**
    This project uses machine learning to predict student academic performance 
    based on factors like study hours, sleep hours, and extracurricular activities.
    
    **🛠️ Technology Stack:**
    - **Python** - Core programming language
    - **Pandas & NumPy** - Data manipulation and analysis
    - **Scikit-learn** - Machine learning library
    - **Streamlit** - Web application framework
    - **Matplotlib & Seaborn** - Data visualization
    
    **🤖 Machine Learning:**
    - **Algorithm**: Linear Regression
    - **Features**: Study hours, sleep hours, extracurricular activities
    - **Target**: Performance Index (0-100)
    
    **📊 Dataset Information:**
    - **Source**: Kaggle - Student Performance Dataset
    - **Records**: 10,000 student records
    - **Features**: 
        - Hours Studied
        - Extracurricular Activities
        - Sleep Hours
        - Performance Index (Target)
    
    **🎯 Educational Purpose:**
    This project is designed as an introduction to machine learning and web applications
    for educational data analysis.
    
    **👨‍💻 Developer:**
    Created as a learning project for machine learning beginners to understand:
    - Data preprocessing
    - Model training and evaluation
    - Web application development
    - Data visualization
    """)

if __name__ == "__main__":
    main()