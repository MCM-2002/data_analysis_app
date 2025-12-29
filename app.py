import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Data Analysis Dashboard",
    page_icon="📊",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.8rem;
        color: #2563EB;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .info-box {
        background-color: #534194;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .step-button {
        margin: 5px;
        padding: 10px 20px;
    }
</style>
""", unsafe_allow_html=True)

class DataAnalysisApp:
    def __init__(self):
        # Initialize session state for persistence
        if 'df' not in st.session_state:
            st.session_state.df = None
        if 'numerical_cols' not in st.session_state:
            st.session_state.numerical_cols = []
        if 'categorical_cols' not in st.session_state:
            st.session_state.categorical_cols = []
        if 'step' not in st.session_state:
            st.session_state.step = "load_data"
        
        # Initialize class attributes from session state
        self.df = st.session_state.df
        self.numerical_cols = st.session_state.numerical_cols
        self.categorical_cols = st.session_state.categorical_cols
    
    def load_data(self):
        """Load data from various file formats"""
        st.markdown('<h1 class="main-header">📊 Data Analysis Dashboard</h1>', unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Upload your dataset",
            type=['csv', 'xlsx', 'xls', 'txt', 'json'],
            help="Supported formats: CSV, Excel, TXT, JSON"
        )
        
        if uploaded_file is not None:
            try:
                # Determine file type
                if uploaded_file.name.endswith('.csv'):
                    df = pd.read_csv(uploaded_file)
                elif uploaded_file.name.endswith(('.xlsx', '.xls')):
                    df = pd.read_excel(uploaded_file)
                elif uploaded_file.name.endswith('.json'):
                    df = pd.read_json(uploaded_file)
                elif uploaded_file.name.endswith('.txt'):
                    df = pd.read_csv(uploaded_file, delimiter='\t')
                
                # Store in session state
                st.session_state.df = df
                self.df = df
                
                # Auto-detect variable types
                st.session_state.numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                st.session_state.categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
                self.numerical_cols = st.session_state.numerical_cols
                self.categorical_cols = st.session_state.categorical_cols
                
                st.success(f" Data loaded successfully! Shape: {df.shape}")
                
                # Display data preview
                with st.expander("🔍 Preview Data", expanded=True):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.write("**First 5 Rows:**")
                        st.dataframe(df.head(), use_container_width=True)
                    with col2:
                        st.write("**Last 5 Rows:**")
                        st.dataframe(df.tail(), use_container_width=True)
                    with col3:
                        st.write("**Data Types:**")
                        dtype_df = pd.DataFrame({
                            'Column': df.columns,
                            'Data Type': df.dtypes.values,
                            'Non-Null Count': df.notnull().sum().values
                        })
                        st.dataframe(dtype_df, use_container_width=True, hide_index=True)
                
                return True
            except Exception as e:
                st.error(f"Error loading file: {str(e)}")
                return False
        elif self.df is not None:
            st.info("Data already loaded. You can proceed to next step.")
            return True
        return False
    
    def identify_variables(self):
        """Let user identify categorical and numerical variables"""
        st.markdown('<h2 class="section-header"> Identify Variable Types</h2>', unsafe_allow_html=True)
        
        if self.df is not None:
            # Get auto-detected variable types
            auto_numerical = self.df.select_dtypes(include=[np.number]).columns.tolist()
            auto_categorical = self.df.select_dtypes(exclude=[np.number]).columns.tolist()
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("###  Numerical Variables")
                st.write("Variables containing numerical data (integers, floats)")
                
                numerical_options = st.multiselect(
                    "Select numerical variables:",
                    options=self.df.columns.tolist(),
                    default=st.session_state.numerical_cols if st.session_state.numerical_cols else auto_numerical,
                    help="Hold Ctrl to select multiple variables",
                    key="num_vars_select"
                )
                st.session_state.numerical_cols = numerical_options
                
                if numerical_options:
                    st.markdown("**Selected Numerical Variables:**")
                    for var in numerical_options:
                        st.write(f"• {var}")
            
            with col2:
                st.markdown("###  Categorical Variables")
                st.write("Variables containing text/categorical data")
                
                categorical_options = st.multiselect(
                    "Select categorical variables:",
                    options=self.df.columns.tolist(),
                    default=st.session_state.categorical_cols if st.session_state.categorical_cols else auto_categorical,
                    help="Hold Ctrl to select multiple variables",
                    key="cat_vars_select"
                )
                st.session_state.categorical_cols = categorical_options
                
                if categorical_options:
                    st.markdown("**Selected Categorical Variables:**")
                    for var in categorical_options:
                        st.write(f"• {var}")
            
            # Update class attributes
            self.numerical_cols = st.session_state.numerical_cols
            self.categorical_cols = st.session_state.categorical_cols
            
            # Show selection summary
            if self.numerical_cols or self.categorical_cols:
                st.markdown(f"""
                <div class="info-box">
                <strong>Selection Summary:</strong><br>
                 Numerical Variables: {len(self.numerical_cols)}<br>
                 Categorical Variables: {len(self.categorical_cols)}<br>
                <br>
                <small>You can modify selections and click Confirm below</small>
                </div>
                """, unsafe_allow_html=True)
                
                # Confirmation button
                if st.button(" Confirm Variable Selection", type="primary", use_container_width=True):
                    st.success("Variables saved! You can now proceed to next step.")
                    st.balloons()
            
            # Show unselected columns warning
            all_cols = set(self.df.columns)
            selected_cols = set(self.numerical_cols + self.categorical_cols)
            unselected_cols = list(all_cols - selected_cols)
            
            if unselected_cols:
                st.warning(f" {len(unselected_cols)} columns not selected: {', '.join(unselected_cols)}")
            
            return len(self.numerical_cols) > 0 or len(self.categorical_cols) > 0
        else:
            st.warning("Please load data first!")
            return False
    
    def handle_missing_values(self):
        """Handle missing values using different strategies"""
        st.markdown('<h2 class="section-header"> Handle Missing Values</h2>', unsafe_allow_html=True)
        
        if self.df is not None and (self.numerical_cols or self.categorical_cols):
            # Show missing values summary
            missing_values = self.df.isnull().sum()
            missing_percentage = (missing_values / len(self.df)) * 100
            
            # Create DataFrame for display
            missing_df = pd.DataFrame({
                'Missing Values': missing_values,
                'Percentage (%)': missing_percentage.round(2)
            })
            
            # Filter to show only columns with missing values
            missing_df = missing_df[missing_df['Missing Values'] > 0]
            
            if not missing_df.empty:
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.write("**Missing Values Summary:**")
                    st.dataframe(missing_df, use_container_width=True)
                    
                    # Show missing values visualization
                    fig = px.bar(
                        missing_df.reset_index(), 
                        x='index', 
                        y='Missing Values',
                        title="Missing Values by Column",
                        labels={'index': 'Column', 'Missing Values': 'Count'},
                        color='Missing Values',
                        color_continuous_scale='reds'
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    st.write("**Select Imputation Strategy:**")
                    
                    # Create a container for imputation settings
                    imputation_container = st.container()
                    
                    with imputation_container:
                        # Dictionary to store strategies
                        imputation_strategies = {}
                        
                        # For numerical columns
                        if self.numerical_cols:
                            st.markdown("##### For Numerical Variables:")
                            num_strategy = st.selectbox(
                                "Choose strategy for numerical columns:",
                                ['mean', 'median', 'mode', 'constant', 'drop'],
                                key='num_strat'
                            )
                            
                            if num_strategy == 'constant':
                                num_fill_value = st.number_input(
                                    "Enter fill value for numerical columns:",
                                    value=0.0,
                                    key='num_const'
                                )
                                imputation_strategies['numerical'] = {
                                    'strategy': num_strategy,
                                    'fill_value': num_fill_value
                                }
                            else:
                                imputation_strategies['numerical'] = {
                                    'strategy': num_strategy,
                                    'fill_value': None
                                }
                        
                        # For categorical columns
                        if self.categorical_cols:
                            st.markdown("##### For Categorical Variables:")
                            cat_strategy = st.selectbox(
                                "Choose strategy for categorical columns:",
                                ['mode', 'constant', 'drop'],
                                key='cat_strat'
                            )
                            
                            if cat_strategy == 'constant':
                                cat_fill_value = st.text_input(
                                    "Enter fill value for categorical columns:",
                                    value='Unknown',
                                    key='cat_const'
                                )
                                imputation_strategies['categorical'] = {
                                    'strategy': cat_strategy,
                                    'fill_value': cat_fill_value
                                }
                            else:
                                imputation_strategies['categorical'] = {
                                    'strategy': cat_strategy,
                                    'fill_value': None
                                }
                
                # Apply Imputation button
                if st.button(" Apply Imputation", type="primary", key="apply_impute", use_container_width=True):
                    with st.spinner("Applying imputation..."):
                        # Create a copy for imputation
                        df_imputed = self.df.copy()
                        
                        # Track what was imputed
                        imputation_report = []
                        
                        # Impute numerical columns
                        if 'numerical' in imputation_strategies and self.numerical_cols:
                            num_strat = imputation_strategies['numerical']
                            numerical_missing = [
                                col for col in self.numerical_cols 
                                if df_imputed[col].isnull().any()
                            ]
                            
                            if numerical_missing:
                                if num_strat['strategy'] == 'drop':
                                    df_imputed = df_imputed.dropna(subset=numerical_missing)
                                    imputation_report.append(f"Dropped rows with missing values in {len(numerical_missing)} numerical columns")
                                elif num_strat['strategy'] == 'constant':
                                    for col in numerical_missing:
                                        original_missing = self.df[col].isnull().sum()
                                        df_imputed[col].fillna(num_strat['fill_value'], inplace=True)
                                        imputation_report.append(
                                            f"**{col}**: {original_missing} missing values filled with {num_strat['fill_value']}"
                                        )
                                else:
                                    for col in numerical_missing:
                                        original_missing = self.df[col].isnull().sum()
                                        if num_strat['strategy'] == 'mean':
                                            fill_value = df_imputed[col].mean()
                                        elif num_strat['strategy'] == 'median':
                                            fill_value = df_imputed[col].median()
                                        elif num_strat['strategy'] == 'mode':
                                            fill_value = df_imputed[col].mode()[0]
                                        df_imputed[col].fillna(fill_value, inplace=True)
                                        imputation_report.append(
                                            f"**{col}**: {original_missing} missing values filled with {num_strat['strategy']} ({fill_value:.2f})"
                                        )
                        
                        # Impute categorical columns
                        if 'categorical' in imputation_strategies and self.categorical_cols:
                            cat_strat = imputation_strategies['categorical']
                            categorical_missing = [
                                col for col in self.categorical_cols 
                                if df_imputed[col].isnull().any()
                            ]
                            
                            if categorical_missing:
                                if cat_strat['strategy'] == 'drop':
                                    df_imputed = df_imputed.dropna(subset=categorical_missing)
                                    imputation_report.append(f"Dropped rows with missing values in {len(categorical_missing)} categorical columns")
                                elif cat_strat['strategy'] == 'constant':
                                    for col in categorical_missing:
                                        original_missing = self.df[col].isnull().sum()
                                        df_imputed[col].fillna(cat_strat['fill_value'], inplace=True)
                                        imputation_report.append(
                                            f" **{col}**: {original_missing} missing values filled with '{cat_strat['fill_value']}'"
                                        )
                                else:
                                    for col in categorical_missing:
                                        original_missing = self.df[col].isnull().sum()
                                        fill_value = df_imputed[col].mode()[0]
                                        df_imputed[col].fillna(fill_value, inplace=True)
                                        imputation_report.append(
                                            f"**{col}**: {original_missing} missing values filled with mode ('{fill_value}')"
                                        )
                        
                        # Update the main dataframe
                        st.session_state.df = df_imputed
                        self.df = df_imputed
                        
                        # Show success message with report
                        st.success(" Missing values imputed successfully!")
                        
                        if imputation_report:
                            st.markdown("### Imputation Report")
                            for report in imputation_report:
                                st.markdown(f"- {report}")
                        
                        # Show after imputation status
                        remaining_missing = self.df.isnull().sum().sum()
                        if remaining_missing == 0:
                            st.success(" All missing values have been handled!")
                        else:
                            st.warning(f"{remaining_missing} missing values still remain in columns not selected for imputation.")
                        
                        # Force rerun to update the UI
                        st.rerun()
            else:
                st.success(" No missing values found in the dataset!")
        else:
            st.warning("Please identify variables first!")
    
    def plot_distributions(self):
        """Plot distribution charts"""
        if self.df is not None:
            col1, col2 = st.columns(2)
            
            with col1:
                # Numerical distributions
                if self.numerical_cols:
                    st.markdown("###  Numerical Variables Distribution")
                    selected_num = st.selectbox(
                        "Select numerical variable:", 
                        self.numerical_cols,
                        key="dist_num_select"
                    )
                    
                    fig = px.histogram(
                        self.df,
                        x=selected_num,
                        marginal="box",
                        title=f"Distribution of {selected_num}",
                        template="plotly_white",
                        nbins=50,
                        opacity=0.8
                    )
                    fig.update_layout(
                        xaxis_title=selected_num,
                        yaxis_title="Frequency",
                        showlegend=False
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Show statistics
                    with st.expander(f" Statistics for {selected_num}"):
                        col_stat1, col_stat2 = st.columns(2)
                        with col_stat1:
                            st.write("**Descriptive Stats:**")
                            st.write(f"Mean: {self.df[selected_num].mean():.2f}")
                            st.write(f"Median: {self.df[selected_num].median():.2f}")
                            st.write(f"Std Dev: {self.df[selected_num].std():.2f}")
                            st.write(f"Min: {self.df[selected_num].min():.2f}")
                            st.write(f"Max: {self.df[selected_num].max():.2f}")
                        with col_stat2:
                            st.write("**Distribution Stats:**")
                            st.write(f"Skewness: {self.df[selected_num].skew():.3f}")
                            st.write(f"Kurtosis: {self.df[selected_num].kurtosis():.3f}")
                            st.write(f"Missing: {self.df[selected_num].isnull().sum()}")
            
            with col2:
                # Categorical distributions
                if self.categorical_cols:
                    st.markdown("###  Categorical Variables Distribution")
                    selected_cat = st.selectbox(
                        "Select categorical variable:", 
                        self.categorical_cols,
                        key="dist_cat_select"
                    )
                    
                    value_counts = self.df[selected_cat].value_counts().reset_index()
                    value_counts.columns = [selected_cat, 'Count']
                    value_counts['Percentage'] = (value_counts['Count'] / len(self.df) * 100).round(2)
                    
                    # Create two visualizations
                    tab1, tab2 = st.tabs(["Pie Chart", "Bar Chart"])
                    
                    with tab1:
                        fig = px.pie(
                            value_counts,
                            values='Count',
                            names=selected_cat,
                            title=f"Distribution of {selected_cat}",
                            template="plotly_white",
                            hole=0.3
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with tab2:
                        fig = px.bar(
                            value_counts,
                            x=selected_cat,
                            y='Count',
                            title=f"Distribution of {selected_cat}",
                            template="plotly_white",
                            color='Count',
                            text='Percentage'
                        )
                        fig.update_traces(texttemplate='%{text}%', textposition='outside')
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Show value counts table
                    with st.expander(f" Value Counts for {selected_cat}"):
                        st.dataframe(value_counts, use_container_width=True, hide_index=True)
    
    def correlation_analysis(self):
        """Perform correlation analysis"""
        if self.numerical_cols and len(self.numerical_cols) > 1:
            st.markdown("###  Correlation Analysis")
            
            # Calculate correlation matrix
            correlation_matrix = self.df[self.numerical_cols].corr()
            
            # Heatmap visualization
            fig = px.imshow(
                correlation_matrix,
                text_auto=True,
                aspect="auto",
                title="Correlation Matrix Heatmap",
                color_continuous_scale="RdBu_r",
                template="plotly_white",
                labels=dict(color="Correlation")
            )
            fig.update_layout(width=800, height=600)
            st.plotly_chart(fig, use_container_width=True)
            
            # Pairplot for selected variables
            st.markdown("###  Pair Plot (Select up to 4 variables)")
            selected_for_pair = st.multiselect(
                "Select variables for pair plot:",
                self.numerical_cols,
                default=self.numerical_cols[:3] if len(self.numerical_cols) >= 3 else self.numerical_cols,
                max_selections=4,
                key="pair_select"
            )
            
            if len(selected_for_pair) >= 2:
                fig = px.scatter_matrix(
                    self.df,
                    dimensions=selected_for_pair,
                    title="Pair Plot",
                    template="plotly_white"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Correlation details table
            st.markdown("###  Correlation Details")
            correlation_pairs = []
            for i in range(len(self.numerical_cols)):
                for j in range(i+1, len(self.numerical_cols)):
                    var1 = self.numerical_cols[i]
                    var2 = self.numerical_cols[j]
                    corr_value = correlation_matrix.loc[var1, var2]
                    
                    # Determine strength
                    if abs(corr_value) > 0.7:
                        strength = "Strong"
                    elif abs(corr_value) > 0.3:
                        strength = "Moderate"
                    else:
                        strength = "Weak"
                    
                    correlation_pairs.append({
                        'Variable 1': var1,
                        'Variable 2': var2,
                        'Correlation': corr_value,
                        'Strength': strength,
                        'Relationship': 'Positive' if corr_value > 0 else 'Negative'
                    })
            
            corr_df = pd.DataFrame(correlation_pairs)
            st.dataframe(
                corr_df.sort_values('Correlation', key=abs, ascending=False), 
                use_container_width=True,
                hide_index=True
            )
            
            # Top correlations
            st.markdown("###  Top Correlations")
            top_positive = corr_df.nlargest(5, 'Correlation')
            top_negative = corr_df.nsmallest(5, 'Correlation')
            
            col_pos, col_neg = st.columns(2)
            with col_pos:
                st.write("**Top Positive Correlations:**")
                st.dataframe(top_positive, use_container_width=True, hide_index=True)
            
            with col_neg:
                st.write("**Top Negative Correlations:**")
                st.dataframe(top_negative, use_container_width=True, hide_index=True)
        else:
            st.info("Need at least 2 numerical variables for correlation analysis.")
    
    def plot_relationships_smart(self):
        """Smart relationship plots with automatic plot type selection"""
        st.markdown('<h2 class="section-header"> Smart Relationship Visualization</h2>', unsafe_allow_html=True)
        
        if self.df is not None:
            # Create three columns for variable selection
            col1, col2, col3 = st.columns(3)
            
            with col1:
                x_var = st.selectbox(
                    "Select X variable:", 
                    self.df.columns.tolist(),
                    key="x_smart"
                )
                # Show variable type
                x_is_numeric = pd.api.types.is_numeric_dtype(self.df[x_var])
                x_type = " Numerical" if x_is_numeric else " Categorical"
                st.caption(f"Type: {x_type}")
            
            with col2:
                y_var = st.selectbox(
                    "Select Y variable:", 
                    self.df.columns.tolist(),
                    key="y_smart"
                )
                # Show variable type
                y_is_numeric = pd.api.types.is_numeric_dtype(self.df[y_var])
                y_type = " Numerical" if y_is_numeric else " Categorical"
                st.caption(f"Type: {y_type}")
            
            with col3:
                hue_var = st.selectbox(
                    "Color/Hue variable (optional):", 
                    ["None"] + self.df.columns.tolist(),
                    key="hue_smart"
                )
                if hue_var != "None":
                    hue_is_numeric = pd.api.types.is_numeric_dtype(self.df[hue_var])
                    hue_type = " Numerical" if hue_is_numeric else " Categorical"
                    st.caption(f"Type: {hue_type}")
            
            # Determine best plot type automatically based on variable types
            if x_is_numeric and y_is_numeric:
                # Both numerical
                plot_types = ["Scatter Plot", "Hexbin Plot", "Contour Plot", "2D Histogram", "Line Plot"]
                default_plot = "Scatter Plot"
                plot_desc = "Best for numerical vs numerical relationships"
            elif (x_is_numeric and not y_is_numeric) or (not x_is_numeric and y_is_numeric):
                # One numerical, one categorical
                plot_types = ["Box Plot", "Violin Plot", "Bar Plot", "Strip Plot", "Swarm Plot"]
                default_plot = "Box Plot"
                plot_desc = "Best for comparing groups (e.g., Age vs Sex)"
            else:
                # Both categorical
                plot_types = ["Bar Plot", "Heatmap", "Stacked Bar", "Grouped Bar"]
                default_plot = "Bar Plot"
                plot_desc = "Best for categorical vs categorical relationships"
            
            st.info(f"💡 **Recommended**: {plot_desc}")
            
            # Plot type selection
            plot_type = st.selectbox(
                "Select plot type:", 
                plot_types,
                index=plot_types.index(default_plot) if default_plot in plot_types else 0,
                key="plot_type_select"
            )
            
            # Generate plot button
            if st.button(" Generate Visualization", type="primary", key="gen_plot", use_container_width=True):
                st.markdown(f"###  {plot_type}: {y_var} vs {x_var}")
                
                try:
                    fig = None
                    
                    # Create appropriate plot based on types
                    if plot_type == "Scatter Plot":
                        if hue_var != "None":
                            fig = px.scatter(
                                self.df, 
                                x=x_var, 
                                y=y_var, 
                                color=hue_var,
                                title=f"Scatter Plot: {y_var} vs {x_var}",
                                template="plotly_white",
                                opacity=0.7,
                                hover_data=self.df.columns.tolist()
                            )
                        else:
                            fig = px.scatter(
                                self.df, 
                                x=x_var, 
                                y=y_var,
                                title=f"Scatter Plot: {y_var} vs {x_var}",
                                template="plotly_white",
                                opacity=0.7,
                                hover_data=self.df.columns.tolist()
                            )
                        
                        # Add trend line
                        if x_is_numeric and y_is_numeric:
                            try:
                                # Remove NaN values for trend line calculation
                                clean_df = self.df[[x_var, y_var]].dropna()
                                if len(clean_df) > 1:
                                    z = np.polyfit(clean_df[x_var], clean_df[y_var], 1)
                                    p = np.poly1d(z)
                                    
                                    fig.add_trace(go.Scatter(
                                        x=clean_df[x_var],
                                        y=p(clean_df[x_var]),
                                        mode='lines',
                                        name='Trend Line',
                                        line=dict(color='red', dash='dash', width=2)
                                    ))
                            except:
                                pass
                    
                    elif plot_type == "Box Plot":
                        # Ensure categorical on x-axis for box plots
                        if x_is_numeric and not y_is_numeric:
                            # Swap if x is numeric and y is categorical
                            fig = px.box(
                                self.df, 
                                x=y_var, 
                                y=x_var, 
                                color=hue_var if hue_var != "None" else None,
                                title=f"Box Plot: {x_var} by {y_var}",
                                template="plotly_white"
                            )
                        else:
                            fig = px.box(
                                self.df, 
                                x=x_var, 
                                y=y_var, 
                                color=hue_var if hue_var != "None" else None,
                                title=f"Box Plot: {y_var} by {x_var}",
                                template="plotly_white"
                            )
                    
                    elif plot_type == "Violin Plot":
                        if x_is_numeric and not y_is_numeric:
                            fig = px.violin(
                                self.df, 
                                x=y_var, 
                                y=x_var, 
                                color=hue_var if hue_var != "None" else None,
                                box=True,
                                title=f"Violin Plot: {x_var} by {y_var}",
                                template="plotly_white"
                            )
                        else:
                            fig = px.violin(
                                self.df, 
                                x=x_var, 
                                y=y_var, 
                                color=hue_var if hue_var != "None" else None,
                                box=True,
                                title=f"Violin Plot: {y_var} by {x_var}",
                                template="plotly_white"
                            )
                    
                    elif plot_type == "Bar Plot":
                        if not x_is_numeric and not y_is_numeric:
                            # Categorical vs categorical
                            crosstab = pd.crosstab(self.df[x_var], self.df[y_var])
                            fig = px.bar(
                                crosstab.reset_index().melt(id_vars=x_var), 
                                x=x_var, 
                                y='value', 
                                color=y_var,
                                barmode='group',
                                title=f"Bar Plot: {x_var} vs {y_var}",
                                template="plotly_white"
                            )
                        elif not x_is_numeric and y_is_numeric:
                            # Categorical x, Numerical y - show average
                            avg_data = self.df.groupby(x_var)[y_var].mean().reset_index()
                            fig = px.bar(
                                avg_data, 
                                x=x_var, 
                                y=y_var,
                                color=hue_var if hue_var != "None" else None,
                                title=f"Bar Plot: Average {y_var} by {x_var}",
                                template="plotly_white"
                            )
                        else:
                            # Numerical x, Categorical y
                            avg_data = self.df.groupby(y_var)[x_var].mean().reset_index()
                            fig = px.bar(
                                avg_data, 
                                x=y_var, 
                                y=x_var,
                                color=hue_var if hue_var != "None" else None,
                                title=f"Bar Plot: Average {x_var} by {y_var}",
                                template="plotly_white"
                            )
                    
                    elif plot_type == "Heatmap":
                        # For categorical vs categorical
                        crosstab = pd.crosstab(self.df[x_var], self.df[y_var], normalize='columns')
                        fig = px.imshow(
                            crosstab, 
                            title=f"Heatmap: {x_var} vs {y_var}",
                            template="plotly_white",
                            labels=dict(x=y_var, y=x_var, color="Proportion"),
                            color_continuous_scale="Blues"
                        )
                    
                    elif plot_type == "Hexbin Plot":
                        fig = px.density_heatmap(
                            self.df, 
                            x=x_var, 
                            y=y_var,
                            title=f"Hexbin Plot: {y_var} vs {x_var}",
                            template="plotly_white",
                            nbinsx=30,
                            nbinsy=30
                        )
                    
                    elif plot_type == "Contour Plot":
                        fig = px.density_contour(
                            self.df, 
                            x=x_var, 
                            y=y_var,
                            title=f"Contour Plot: {y_var} vs {x_var}",
                            template="plotly_white"
                        )
                        fig.update_traces(contours_coloring="fill", contours_showlabels=True)
                    
                    elif plot_type == "Line Plot":
                        if hue_var != "None":
                            fig = px.line(
                                self.df.sort_values(x_var), 
                                x=x_var, 
                                y=y_var, 
                                color=hue_var,
                                title=f"Line Plot: {y_var} vs {x_var}",
                                template="plotly_white"
                            )
                        else:
                            fig = px.line(
                                self.df.sort_values(x_var), 
                                x=x_var, 
                                y=y_var,
                                title=f"Line Plot: {y_var} vs {x_var}",
                                template="plotly_white"
                            )
                    
                    elif plot_type == "Strip Plot" or plot_type == "Swarm Plot":
                        if x_is_numeric and not y_is_numeric:
                            fig = px.strip(
                                self.df, 
                                x=y_var, 
                                y=x_var, 
                                color=hue_var if hue_var != "None" else None,
                                stripmode='overlay' if plot_type == "Swarm Plot" else 'group',
                                title=f"{plot_type}: {x_var} by {y_var}",
                                template="plotly_white"
                            )
                        else:
                            fig = px.strip(
                                self.df, 
                                x=x_var, 
                                y=y_var, 
                                color=hue_var if hue_var != "None" else None,
                                stripmode='overlay' if plot_type == "Swarm Plot" else 'group',
                                title=f"{plot_type}: {y_var} by {x_var}",
                                template="plotly_white"
                            )
                    
                    elif plot_type == "Stacked Bar":
                        # For categorical vs categorical
                        crosstab = pd.crosstab(self.df[x_var], self.df[y_var])
                        fig = px.bar(
                            crosstab.reset_index().melt(id_vars=x_var), 
                            x=x_var, 
                            y='value', 
                            color=y_var,
                            barmode='stack',
                            title=f"Stacked Bar: {x_var} by {y_var}",
                            template="plotly_white"
                        )
                    
                    elif plot_type == "Grouped Bar":
                        if hue_var != "None":
                            grouped = self.df.groupby([x_var, y_var, hue_var]).size().reset_index(name='Count')
                            fig = px.bar(
                                grouped,
                                x=x_var,
                                y='Count',
                                color=hue_var,
                                barmode='group',
                                facet_col=y_var,
                                title=f"Grouped Bar: {x_var} by {y_var} and {hue_var}",
                                template="plotly_white"
                            )
                        else:
                            grouped = self.df.groupby([x_var, y_var]).size().reset_index(name='Count')
                            fig = px.bar(
                                grouped,
                                x=x_var,
                                y='Count',
                                color=y_var,
                                barmode='group',
                                title=f"Grouped Bar: {x_var} by {y_var}",
                                template="plotly_white"
                            )
                    
                    elif plot_type == "2D Histogram":
                        fig = px.density_heatmap(
                            self.df, 
                            x=x_var, 
                            y=y_var,
                            title=f"2D Histogram: {y_var} vs {x_var}",
                            template="plotly_white",
                            histnorm='probability'
                        )
                    
                    # Display the plot
                    if fig:
                        fig.update_layout(template="plotly_white")
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Add statistical insights
                        with st.expander(" Statistical Insights"):
                            self.display_relationship_insights(x_var, y_var, hue_var)
                    
                except Exception as e:
                    st.error(f"Error creating visualization: {str(e)}")
                    st.write("Try selecting different variables or plot type.")
        else:
            st.warning("Please load data first!")
    
    def display_relationship_insights(self, x_var, y_var, hue_var):
        """Display statistical insights about the relationship"""
        df = self.df
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"**{x_var} Summary:**")
            if pd.api.types.is_numeric_dtype(df[x_var]):
                st.write(f"- Mean: {df[x_var].mean():.2f}")
                st.write(f"- Median: {df[x_var].median():.2f}")
                st.write(f"- Std Dev: {df[x_var].std():.2f}")
                st.write(f"- Range: {df[x_var].min():.2f} to {df[x_var].max():.2f}")
                st.write(f"- Missing: {df[x_var].isnull().sum()}")
            else:
                unique_count = df[x_var].nunique()
                st.write(f"- Unique values: {unique_count}")
                if unique_count <= 10:
                    top_values = df[x_var].value_counts().head(5)
                    st.write("Top values:")
                    for val, count in top_values.items():
                        percentage = (count / len(df) * 100)
                        st.write(f"  • {val}: {count} ({percentage:.1f}%)")
        
        with col2:
            st.write(f"**{y_var} Summary:**")
            if pd.api.types.is_numeric_dtype(df[y_var]):
                st.write(f"- Mean: {df[y_var].mean():.2f}")
                st.write(f"- Median: {df[y_var].median():.2f}")
                st.write(f"- Std Dev: {df[y_var].std():.2f}")
                st.write(f"- Range: {df[y_var].min():.2f} to {df[y_var].max():.2f}")
                st.write(f"- Missing: {df[y_var].isnull().sum()}")
            else:
                unique_count = df[y_var].nunique()
                st.write(f"- Unique values: {unique_count}")
                if unique_count <= 10:
                    top_values = df[y_var].value_counts().head(5)
                    st.write("Top values:")
                    for val, count in top_values.items():
                        percentage = (count / len(df) * 100)
                        st.write(f"  • {val}: {count} ({percentage:.1f}%)")
        
        # Correlation for numerical variables
        if pd.api.types.is_numeric_dtype(df[x_var]) and pd.api.types.is_numeric_dtype(df[y_var]):
            # Calculate correlation
            valid_data = df[[x_var, y_var]].dropna()
            if len(valid_data) > 1:
                correlation = valid_data[x_var].corr(valid_data[y_var])
                st.write(f"**Correlation Coefficient:** {correlation:.3f}")
                
                if abs(correlation) > 0.7:
                    st.write(" **Strong relationship**")
                    if correlation > 0:
                        st.write("  • Positive correlation: As X increases, Y tends to increase")
                    else:
                        st.write("  • Negative correlation: As X increases, Y tends to decrease")
                elif abs(correlation) > 0.3:
                    st.write("**Moderate relationship**")
                else:
                    st.write(" **Weak relationship**")
        
        # For categorical vs numerical (e.g., Age vs Sex)
        if (pd.api.types.is_numeric_dtype(df[x_var]) and not pd.api.types.is_numeric_dtype(df[y_var])) or \
           (not pd.api.types.is_numeric_dtype(df[x_var]) and pd.api.types.is_numeric_dtype(df[y_var])):
            
            # Determine which is categorical and which is numerical
            if pd.api.types.is_numeric_dtype(df[x_var]):
                num_var = x_var
                cat_var = y_var
            else:
                num_var = y_var
                cat_var = x_var
            
            # Calculate group statistics
            st.write(f"**{num_var} Statistics by {cat_var}:**")
            group_stats = df.groupby(cat_var)[num_var].agg(['count', 'mean', 'std', 'min', 'max']).round(2)
            st.dataframe(group_stats, use_container_width=True)
            
            # ANOVA test if more than 2 groups
            unique_cats = df[cat_var].dropna().unique()
            if len(unique_cats) >= 2 and len(df) > 10:
                try:
                    groups = [df[df[cat_var] == cat][num_var].dropna() for cat in unique_cats]
                    if all(len(g) > 1 for g in groups):
                        f_stat, p_value = stats.f_oneway(*groups)
                        st.write(f"**ANOVA Test (F-statistic):** {f_stat:.3f}")
                        st.write(f"**P-value:** {p_value:.4f}")
                        if p_value < 0.05:
                            st.write(" **Significant difference** between groups")
                        else:
                            st.write(" **No significant difference** between groups")
                except:
                    pass
    
    def statistical_tests(self):
        """Perform statistical tests including chi-square"""
        st.markdown('<h2 class="section-header"> Statistical Tests</h2>', unsafe_allow_html=True)
        
        if self.df is not None:
            # Create tabs for different tests
            tab1, tab2, tab3 = st.tabs(["Chi-Square Test", "T-Test", "Correlation Test"])
            
            with tab1:
                # Chi-Square Test
                st.markdown("####  Chi-Square Test of Independence")
                st.write("Tests if two categorical variables are independent.")
                
                if len(self.categorical_cols) >= 2:
                    col_chi1, col_chi2 = st.columns(2)
                    
                    with col_chi1:
                        cat_var1 = st.selectbox(
                            "First categorical variable:", 
                            self.categorical_cols,
                            key="chi_var1"
                        )
                    
                    with col_chi2:
                        # Filter out the first selected variable
                        other_cats = [c for c in self.categorical_cols if c != cat_var1]
                        cat_var2 = st.selectbox(
                            "Second categorical variable:", 
                            other_cats,
                            key="chi_var2"
                        )
                    
                    if cat_var1 and cat_var2 and st.button("Perform Chi-Square Test", key="run_chi"):
                        with st.spinner("Calculating chi-square test..."):
                            # Create contingency table
                            contingency_table = pd.crosstab(self.df[cat_var1], self.df[cat_var2])
                            
                            # Perform chi-square test
                            chi2, p, dof, expected = chi2_contingency(contingency_table)
                            
                            # Display results
                            st.markdown(f"""
                            <div class="info-box">
                            <strong>Chi-Square Test Results:</strong><br>
                            - Chi-Square Statistic: {chi2:.4f}<br>
                            - P-value: {p:.6f}<br>
                            - Degrees of Freedom: {dof}<br>
                            - Significance Level: 0.05<br>
                            - Result: <strong>{'Significant' if p < 0.05 else 'Not Significant'}</strong>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Interpretation
                            if p < 0.05:
                                st.success(f" There is a significant relationship between {cat_var1} and {cat_var2}.")
                            else:
                                st.info(f" No significant relationship found between {cat_var1} and {cat_var2}.")
                            
                            # Display contingency table
                            st.write("**Contingency Table:**")
                            st.dataframe(contingency_table, use_container_width=True)
                            
                            # Display expected frequencies
                            with st.expander("View Expected Frequencies"):
                                expected_df = pd.DataFrame(
                                    expected,
                                    index=contingency_table.index,
                                    columns=contingency_table.columns
                                )
                                st.dataframe(expected_df.round(2), use_container_width=True)
                else:
                    st.info("Need at least 2 categorical variables for Chi-Square test.")
            
            with tab2:
                # T-Test
                st.markdown("####  T-Test (Independent Samples)")
                st.write("Compares means between two groups.")
                
                if self.numerical_cols and self.categorical_cols:
                    col_ttest1, col_ttest2 = st.columns(2)
                    
                    with col_ttest1:
                        num_var = st.selectbox(
                            "Numerical variable:", 
                            self.numerical_cols,
                            key="ttest_num"
                        )
                    
                    with col_ttest2:
                        # Find categorical variables with exactly 2 unique values
                        binary_cats = []
                        for cat in self.categorical_cols:
                            unique_vals = self.df[cat].dropna().unique()
                            if len(unique_vals) == 2:
                                binary_cats.append(cat)
                        
                        if binary_cats:
                            cat_var = st.selectbox(
                                "Categorical variable (binary):", 
                                binary_cats,
                                key="ttest_cat"
                            )
                        else:
                            st.warning("No categorical variables with exactly 2 unique values found.")
                            cat_var = None
                    
                    if num_var and cat_var and st.button("Perform T-Test", key="run_ttest"):
                        unique_cats = self.df[cat_var].dropna().unique()
                        
                        if len(unique_cats) == 2:
                            group1_data = self.df[self.df[cat_var] == unique_cats[0]][num_var].dropna()
                            group2_data = self.df[self.df[cat_var] == unique_cats[1]][num_var].dropna()
                            
                            # Perform t-test
                            t_stat, p_value = stats.ttest_ind(group1_data, group2_data, equal_var=False)
                            
                            # Calculate means
                            mean1 = group1_data.mean()
                            mean2 = group2_data.mean()
                            
                            st.markdown(f"""
                            <div class="info-box">
                            <strong>T-Test Results:</strong><br>
                            - T-Statistic: {t_stat:.4f}<br>
                            - P-value: {p_value:.6f}<br>
                            - Group 1 ({unique_cats[0]}): Mean = {mean1:.2f}, n = {len(group1_data)}<br>
                            - Group 2 ({unique_cats[1]}): Mean = {mean2:.2f}, n = {len(group2_data)}<br>
                            - Mean Difference: {abs(mean1 - mean2):.2f}<br>
                            - Result: <strong>{'Significant difference' if p_value < 0.05 else 'No significant difference'}</strong>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Visualization
                            fig = go.Figure()
                            fig.add_trace(go.Box(
                                y=group1_data,
                                name=str(unique_cats[0]),
                                boxpoints='all',
                                jitter=0.3,
                                pointpos=-1.8
                            ))
                            fig.add_trace(go.Box(
                                y=group2_data,
                                name=str(unique_cats[1]),
                                boxpoints='all',
                                jitter=0.3,
                                pointpos=-1.8
                            ))
                            fig.update_layout(
                                title=f"Box Plot: {num_var} by {cat_var}",
                                yaxis_title=num_var,
                                template="plotly_white"
                            )
                            st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Need at least 1 numerical and 1 binary categorical variable for T-Test.")
            
            with tab3:
                # Correlation Test
                st.markdown("####  Correlation Test")
                st.write("Tests the correlation between two numerical variables.")
                
                if len(self.numerical_cols) >= 2:
                    col_corr1, col_corr2 = st.columns(2)
                    
                    with col_corr1:
                        num_var1 = st.selectbox(
                            "First numerical variable:", 
                            self.numerical_cols,
                            key="corr_var1"
                        )
                    
                    with col_corr2:
                        other_nums = [c for c in self.numerical_cols if c != num_var1]
                        num_var2 = st.selectbox(
                            "Second numerical variable:", 
                            other_nums,
                            key="corr_var2"
                        )
                    
                    if num_var1 and num_var2 and st.button("Test Correlation", key="run_corr"):
                        # Calculate correlation and p-value
                        from scipy.stats import pearsonr
                        
                        # Remove NaN values
                        clean_data = self.df[[num_var1, num_var2]].dropna()
                        
                        if len(clean_data) > 2:
                            correlation, p_value = pearsonr(clean_data[num_var1], clean_data[num_var2])
                            
                            st.markdown(f"""
                            <div class="info-box">
                            <strong>Correlation Test Results:</strong><br>
                            - Pearson Correlation: {correlation:.4f}<br>
                            - P-value: {p_value:.6f}<br>
                            - Sample Size: {len(clean_data)}<br>
                            - Result: <strong>{'Significant correlation' if p_value < 0.05 else 'No significant correlation'}</strong>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Interpretation
                            if abs(correlation) > 0.7:
                                strength = "strong"
                            elif abs(correlation) > 0.3:
                                strength = "moderate"
                            else:
                                strength = "weak"
                                
                            direction = "positive" if correlation > 0 else "negative"
                            
                            st.write(f"**Interpretation:** {strength} {direction} correlation")
                else:
                    st.info("Need at least 2 numerical variables for correlation test.")
        else:
            st.warning("Please load data first!")
    
    def exploratory_data_analysis(self):
        """Perform exploratory data analysis"""
        st.markdown('<h2 class="section-header"> Exploratory Data Analysis</h2>', unsafe_allow_html=True)
        
        if self.df is not None and (self.numerical_cols or self.categorical_cols):
            # Create tabs for different EDA sections
            tab1, tab2, tab3, tab4 = st.tabs([
                " Distribution Analysis",
                " Correlation Analysis", 
                " Relationship Analysis",
                " Statistical Tests"
            ])
            
            with tab1:
                self.plot_distributions()
            
            with tab2:
                self.correlation_analysis()
            
            with tab3:
                self.plot_relationships_smart()
            
            with tab4:
                self.statistical_tests()
        else:
            st.warning("Please identify variables first!")
    
    def export_results(self):
        """Export results and cleaned data"""
        st.markdown('<h2 class="section-header">Export Results</h2>', unsafe_allow_html=True)
        
        if self.df is not None:
            # Create multiple export options
            col1, col2, col3 = st.columns(3)
            
            with col1:
                # Export cleaned data
                csv = self.df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Cleaned Data (CSV)",
                    data=csv,
                    file_name="cleaned_data.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
            with col2:
                # Export summary statistics
                if self.numerical_cols:
                    summary_stats = self.df[self.numerical_cols].describe().T
                    summary_csv = summary_stats.to_csv()
                    st.download_button(
                        label="Download Summary Statistics",
                        data=summary_csv,
                        file_name="summary_statistics.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                else:
                    st.info("No numerical variables for summary")
            
            with col3:
                # Generate EDA report
                report_content = self.generate_eda_report()
                st.download_button(
                    label=" Download EDA Report",
                    data=report_content,
                    file_name="eda_report.txt",
                    mime="text/plain",
                    use_container_width=True
                )
            
            # Show dataset preview
            st.markdown("###  Final Data Preview")
            st.dataframe(self.df.head(10), use_container_width=True)
            
            # Show dataset info
            with st.expander(" Dataset Information"):
                buffer = pd.io.formats.format.StringIO()
                self.df.info(buf=buffer)
                info_str = buffer.getvalue()
                st.text(info_str)
        else:
            st.warning("Please load data first!")
    
    def generate_eda_report(self):
        """Generate EDA report text"""
        report = []
        report.append("=" * 60)
        report.append("EXPLORATORY DATA ANALYSIS REPORT")
        report.append("=" * 60)
        report.append(f"\nGenerated: {pd.Timestamp.now()}")
        report.append(f"\nDataset: {self.df.shape[0]} rows × {self.df.shape[1]} columns")
        
        if self.numerical_cols:
            report.append(f"\nNumerical Variables ({len(self.numerical_cols)}):")
            for var in self.numerical_cols:
                report.append(f"  - {var}")
        
        if self.categorical_cols:
            report.append(f"\nCategorical Variables ({len(self.categorical_cols)}):")
            for var in self.categorical_cols:
                report.append(f"  - {var}")
        
        # Missing values summary
        missing_total = self.df.isnull().sum().sum()
        report.append(f"\nMissing Values: {missing_total} total")
        
        # Basic statistics
        if self.numerical_cols:
            report.append("\n" + "=" * 60)
            report.append("BASIC STATISTICS")
            report.append("=" * 60)
            stats_df = self.df[self.numerical_cols].describe()
            report.append("\n" + stats_df.to_string())
        
        return "\n".join(report)
    
    def run(self):
        """Main application flow"""
        # Create sidebar for navigation
        with st.sidebar:
            st.markdown("##  Navigation")
            
            # Navigation buttons
            if st.button("1.Load Data", use_container_width=True, key="nav_load"):
                st.session_state.step = "load_data"
                st.rerun()
            
            if st.button("2.Identify Variables", use_container_width=True, key="nav_identify"):
                st.session_state.step = "identify_vars"
                st.rerun()
            
            if st.button("3.Handle Missing Values", use_container_width=True, key="nav_missing"):
                st.session_state.step = "handle_missing"
                st.rerun()
            
            if st.button("4.Exploratory Data Analysis", use_container_width=True, key="nav_eda"):
                st.session_state.step = "eda"
                st.rerun()
            
            if st.button("5.Export Results", use_container_width=True, key="nav_export"):
                st.session_state.step = "export"
                st.rerun()
            
            st.markdown("---")
            
            # Show current status
            st.markdown("### Current Status")
            if self.df is not None:
                st.success(f"Data Loaded")
                st.write(f"**Shape:** {self.df.shape[0]} × {self.df.shape[1]}")
                
                if self.numerical_cols or self.categorical_cols:
                    st.write(f"**Numerical:** {len(self.numerical_cols)}")
                    st.write(f"**Categorical:** {len(self.categorical_cols)}")
                
                # Missing values
                missing_total = self.df.isnull().sum().sum()
                if missing_total > 0:
                    st.warning(f"**Missing:** {missing_total}")
                else:
                    st.success("**Missing:** 0")
            else:
                st.info("No data loaded")
        
        # Execute current step based on session state
        current_step = st.session_state.step
        
        if current_step == "load_data":
            self.load_data()
        elif current_step == "identify_vars":
            self.identify_variables()
        elif current_step == "handle_missing":
            self.handle_missing_values()
        elif current_step == "eda":
            self.exploratory_data_analysis()
        elif current_step == "export":
            self.export_results()

def main():
    app = DataAnalysisApp()
    app.run()

if __name__ == "__main__":
    main()