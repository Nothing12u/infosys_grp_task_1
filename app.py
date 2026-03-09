import streamlit as st
import pandas as pd
import json
import os
import pickle
import plotly.express as px
from datetime import datetime

st.set_page_config(
    page_title="CareerAI Portal",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Poppins', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        min-height: 100vh;
    }
    
    .main-container {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 30px;
        margin: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .card {
        background: linear-gradient(145deg, #1e3a5f, #2a4a6f);
        border-radius: 15px;
        padding: 25px;
        margin: 15px 0;
        border-left: 5px solid #00d9ff;
        box-shadow: 0 8px 32px rgba(0, 217, 255, 0.1);
        transition: transform 0.3s ease;
    }
    
    .card:hover {
        transform: translateY(-5px);
    }
    
    .main-header {
        background: linear-gradient(90deg, #00d9ff, #0099ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3em;
        font-weight: 700;
        text-align: center;
        margin-bottom: 30px;
    }
    
    .sub-header {
        color: #00d9ff;
        font-size: 1.5em;
        font-weight: 600;
        margin-bottom: 20px;
    }
    
    .metric-card {
        background: linear-gradient(145deg, #2d4a6f, #1a3a5f);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        border: 1px solid rgba(0, 217, 255, 0.3);
    }
    
    .metric-value {
        font-size: 2.5em;
        font-weight: 700;
        color: #00d9ff;
    }
    
    .metric-label {
        color: #a0a0a0;
        font-size: 0.9em;
        margin-top: 5px;
    }
    
    .stButton>button {
        background: linear-gradient(90deg, #00d9ff, #0099ff);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 12px 30px;
        font-weight: 600;
        font-size: 1em;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0, 217, 255, 0.3);
    }
    
    .stButton>button:hover {
        background: linear-gradient(90deg, #0099ff, #0077cc);
        transform: scale(1.05);
        box-shadow: 0 6px 20px rgba(0, 217, 255, 0.5);
    }
    
    .stTextInput>div>div>input,
    .stNumberInput>div>div>input {
        background: rgba(255, 255, 255, 0.1);
        border: 1px solid rgba(0, 217, 255, 0.3);
        border-radius: 8px;
        color: white;
        padding: 12px;
    }
    
    .stTextInput>div>div>input:focus,
    .stNumberInput>div>div>input:focus {
        border-color: #00d9ff;
        box-shadow: 0 0 10px rgba(0, 217, 255, 0.3);
    }
    
    .stSelectbox>div>div>select {
        background: rgba(255, 255, 255, 0.1);
        border: 1px solid rgba(0, 217, 255, 0.3);
        border-radius: 8px;
        color: white;
        padding: 12px;
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
        border-right: 1px solid rgba(0, 217, 255, 0.2);
    }
    
    .stSuccess {
        background: rgba(0, 255, 136, 0.1);
        border-left: 4px solid #00ff88;
        padding: 15px;
        border-radius: 8px;
    }
    
    .stError {
        background: rgba(255, 71, 87, 0.1);
        border-left: 4px solid #ff4757;
        padding: 15px;
        border-radius: 8px;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        padding: 10px 20px;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #00d9ff, #0099ff);
    }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_model_and_encoders():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
    with open('model_accuracy.txt', 'r') as f:
        accuracy = float(f.read())
    return model, encoders, accuracy

USER_DB_FILE = "users.json"

def load_users():
    if not os.path.exists(USER_DB_FILE):
        return {}
    with open(USER_DB_FILE, 'r') as f:
        return json.load(f)

def save_users(users):
    with open(USER_DB_FILE, 'w') as f:
        json.dump(users, f)

def predict_job(model, encoders, degree, spec, cgpa):
    d_enc = encoders['degree'].transform([degree])[0]
    s_enc = encoders['specialization'].transform([spec])[0]
    
    input_data = pd.DataFrame([[d_enc, s_enc, cgpa]], 
                              columns=['Degree_Encoded', 'Spec_Encoded', 'CGPA'])
    prediction = model.predict(input_data)
    
    return encoders['job'].inverse_transform(prediction)[0]

def display_metric_card(label, value, icon):
    return f"""
    <div class="metric-card">
        <div style="font-size: 2em;">{icon}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """

def display_info_card(title, content, icon="📌"):
    st.markdown(f"""
    <div class="card">
        <h3 style="color: #00d9ff; margin-bottom: 10px;">{icon} {title}</h3>
        <p style="color: #e0e0e0; line-height: 1.6;">{content}</p>
    </div>
    """, unsafe_allow_html=True)

def login_page():
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown('<h1 class="main-header">🚀 CareerAI Portal</h1>', unsafe_allow_html=True)
        st.markdown('<p style="text-align: center; color: #a0a0a0; font-size: 1.2em;">Your AI-Powered Career Guidance System</p>', unsafe_allow_html=True)
        
        st.markdown('<div style="height: 40px;"></div>', unsafe_allow_html=True)
        
        tab1, tab2 = st.tabs(["🔐 Login", "📝 Register"])
        users = load_users()

        with tab1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            l_user = st.text_input("Username", placeholder="Enter your username", key="login_user")
            l_pass = st.text_input("Password", type="password", placeholder="Enter your password", key="login_pass")
            
            col_btn, _ = st.columns([2, 1])
            with col_btn:
                if st.button("🔓 Login to Dashboard", use_container_width=True):
                    if l_user in users and users[l_user]['password'] == l_pass:
                        st.session_state.logged_in = True
                        st.session_state.username = l_user
                        st.session_state.login_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        st.rerun()
                    else:
                        st.error("❌ Invalid username or password")
            st.markdown('</div>', unsafe_allow_html=True)

        with tab2:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            r_user = st.text_input("Choose Username", placeholder="Create a username", key="reg_user")
            r_pass = st.text_input("Choose Password", type="password", placeholder="Create a password", key="reg_pass")
            r_confirm = st.text_input("Confirm Password", type="password", placeholder="Confirm your password", key="reg_confirm")
            
            col_btn, _ = st.columns([2, 1])
            with col_btn:
                if st.button("📧 Create Account", use_container_width=True):
                    if not r_user or not r_pass:
                        st.error("❌ All fields are required")
                    elif r_pass != r_confirm:
                        st.error("❌ Passwords do not match")
                    elif r_user in users:
                        st.error("❌ Username already exists")
                    else:
                        users[r_user] = {
                            "password": r_pass,
                            "profile": {"name": "", "degree": "", "specialization": "", "cgpa": 0.0},
                            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        }
                        save_users(users)
                        st.success("✅ Account created successfully! Please login.")
            st.markdown('</div>', unsafe_allow_html=True)

def dashboard_page(user_data):
    st.markdown('<h1 class="main-header">📊 Dashboard</h1>', unsafe_allow_html=True)
    
    prof = user_data['profile']
    
    st.markdown(f"""
    <div class="card">
        <h2 style="color: white; margin-bottom: 10px;">👋 Welcome back, {prof.get('name', 'Student')}!</h2>
        <p style="color: #a0a0a0;">Last login: {st.session_state.get('login_time', 'N/A')}</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(display_metric_card("Account Status", "Active", "✅"), unsafe_allow_html=True)
    with col2:
        st.markdown(display_metric_card("Profile Completion", "75%" if prof.get('name') else "25%", "📈"), unsafe_allow_html=True)
    with col3:
        st.markdown(display_metric_card("Predictions Made", "0", "🎯"), unsafe_allow_html=True)
    with col4:
        st.markdown(display_metric_card("Member Since", "2024", "📅"), unsafe_allow_html=True)
    
    st.markdown('<div style="height: 30px;"></div>', unsafe_allow_html=True)
    
    if prof.get('name'):
        st.markdown('<h2 class="sub-header">📋 Your Profile Summary</h2>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"""
            <div class="card">
                <h3 style="color: #00d9ff;">🎓 Academic Information</h3>
                <p style="color: #e0e0e0;"><strong>Degree:</strong> {prof.get('degree', 'Not set')}</p>
                <p style="color: #e0e0e0;"><strong>Specialization:</strong> {prof.get('specialization', 'Not set')}</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="card">
                <h3 style="color: #00d9ff;">⭐ Performance</h3>
                <p style="color: #e0e0e0;"><strong>CGPA:</strong> {prof.get('cgpa', 0)}/10</p>
                <p style="color: #e0e0e0;"><strong>Status:</strong> {'Excellent' if prof.get('cgpa', 0) >= 8 else 'Good' if prof.get('cgpa', 0) >= 6 else 'Needs Improvement'}</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        display_info_card("⚠️ Profile Incomplete", "Please complete your profile to unlock all features. Click on 'Edit Profile' in the sidebar.")

def predictor_page(model, encoders, accuracy):
    st.markdown('<h1 class="main-header">🤖 AI Job Predictor</h1>', unsafe_allow_html=True)
    
    st.markdown(f"""
    <div class="card" style="text-align: center; border-left-color: #00ff88;">
        <h2 style="color: #00ff88; margin-bottom: 5px;">📊 Model Performance</h2>
        <p style="color: #e0e0e0; font-size: 1.3em;">Accuracy: <strong style="color: #00d9ff;">{accuracy:.2%}</strong></p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown('<h2 class="sub-header">📝 Enter Your Details</h2>', unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        
        p_degree = st.selectbox("🎓 Degree", encoders['degree'].classes_)
        p_spec = st.selectbox("📚 Specialization", encoders['specialization'].classes_)
        p_cgpa = st.number_input("⭐ CGPA", min_value=0.0, max_value=10.0, step=0.1, value=7.5)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        if st.button("🔮 Predict My Career", use_container_width=True):
            if p_cgpa < 0 or p_cgpa > 10:
                st.error("❌ CGPA must be between 0 and 10")
            else:
                result = predict_job(model, encoders, p_degree, p_spec, p_cgpa)
                st.markdown(f"""
                <div class="card" style="border-left-color: #00ff88; text-align: center;">
                    <h2 style="color: #00ff88; margin-bottom: 10px;">🎯 Prediction Result</h2>
                    <p style="color: white; font-size: 2em; font-weight: 700;">{result}</p>
                </div>
                """, unsafe_allow_html=True)

    with col2:
        st.markdown('<h2 class="sub-header">📈 Job Market Insights</h2>', unsafe_allow_html=True)
        df = pd.read_csv("job_dataset.csv")
        job_counts = df['JobRole'].value_counts().reset_index()
        job_counts.columns = ['JobRole', 'Count']
        fig = px.bar(job_counts, x='JobRole', y='Count', 
                     color='Count',
                     color_continuous_scale='Blues',
                     title="Job Distribution")
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white'),
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)

def profile_page(user_data):
    st.markdown('<h1 class="main-header">👤 Edit Profile</h1>', unsafe_allow_html=True)
    
    prof = user_data['profile']
    
    st.markdown('<div class="card">', unsafe_allow_html=True)
    
    with st.form("edit_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            name = st.text_input("👤 Full Name", value=prof.get('name', ''), placeholder="John Doe")
            degree = st.text_input("🎓 Degree", value=prof.get('degree', ''), placeholder="B.Tech")
        
        with col2:
            spec = st.text_input("📚 Specialization", value=prof.get('specialization', ''), placeholder="Computer Science")
            cgpa = st.number_input("⭐ CGPA", min_value=0.0, max_value=10.0, value=prof.get('cgpa', 0.0), step=0.1)
        
        st.markdown('<div style="height: 20px;"></div>', unsafe_allow_html=True)
        
        col_btn1, col_btn2 = st.columns([2, 1])
        with col_btn1:
            submitted = st.form_submit_button("💾 Save Changes", use_container_width=True)
        
        if submitted:
            if not name or not degree or not spec:
                st.error("❌ All fields are required!")
            elif cgpa < 0 or cgpa > 10:
                st.error("❌ CGPA must be between 0 and 10")
            else:
                users = load_users()
                users[st.session_state.username]['profile'] = {
                    "name": name,
                    "degree": degree,
                    "specialization": spec,
                    "cgpa": cgpa
                }
                save_users(users)
                st.success("✅ Profile updated successfully!")
                st.rerun()
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<h2 class="sub-header">📋 Profile Preview</h2>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size: 1.5em;">👤</div>
            <div class="metric-value" style="font-size: 1.2em;">{prof.get('name', 'Not set')}</div>
            <div class="metric-label">Name</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size: 1.5em;">🎓</div>
            <div class="metric-value" style="font-size: 1.2em;">{prof.get('degree', 'Not set')}</div>
            <div class="metric-label">Degree</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size: 1.5em;">⭐</div>
            <div class="metric-value" style="font-size: 1.2em;">{prof.get('cgpa', 0)}</div>
            <div class="metric-label">CGPA</div>
        </div>
        """, unsafe_allow_html=True)

def main():
    if not os.path.exists('model.pkl'):
        st.error("""
        ### ❌ Model Not Found!
        
        Please run the training script first:
        ```bash
        python train_model.py
        ```
        """)
        st.stop()
    
    model, encoders, accuracy = load_model_and_encoders()
    
    if 'logged_in' not in st.session_state:
        st.session_state.logged_in = False
    if 'username' not in st.session_state:
        st.session_state.username = ""

    if st.session_state.logged_in:
        with st.sidebar:
            st.markdown('<h2 style="color: #00d9ff; text-align: center;">🚀 CareerAI</h2>', unsafe_allow_html=True)
            st.markdown('<div style="border-bottom: 1px solid rgba(0, 217, 255, 0.3); padding-bottom: 20px; margin-bottom: 20px;"></div>', unsafe_allow_html=True)
            
            st.markdown(f'**👤 {st.session_state.username}**')
            st.markdown('<div style="height: 20px;"></div>', unsafe_allow_html=True)
            
            page = st.radio(
                "Navigation",
                ["📊 Dashboard", "🤖 Job Predictor", "👤 Edit Profile"],
                label_visibility="collapsed"
            )
            
            st.markdown('<div style="height: 40px;"></div>', unsafe_allow_html=True)
            
            if st.button("🚪 Logout", use_container_width=True):
                st.session_state.logged_in = False
                st.session_state.username = ""
                st.rerun()
            
            st.markdown('<div style="border-top: 1px solid rgba(0, 217, 255, 0.3); padding-top: 20px; margin-top: 20px;"></div>', unsafe_allow_html=True)
            st.markdown('<p style="color: #a0a0a0; font-size: 0.8em; text-align: center;">© 2024 CareerAI Portal</p>', unsafe_allow_html=True)

    if not st.session_state.logged_in:
        login_page()
    else:
        users = load_users()
        current_user_data = users[st.session_state.username]
        
        if page == "📊 Dashboard":
            dashboard_page(current_user_data)
        elif page == "🤖 Job Predictor":
            predictor_page(model, encoders, accuracy)
        elif page == "👤 Edit Profile":
            profile_page(current_user_data)

if __name__ == "__main__":
    main()