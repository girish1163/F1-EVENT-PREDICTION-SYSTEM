import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, mean_absolute_error, r2_score
from sklearn.feature_extraction.text import TfidfVectorizer
import re
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class F1PredictiveAnalytics:
    def __init__(self):
        self.safety_cars_df = None
        self.red_flags_df = None
        self.fatal_drivers_df = None
        self.fatal_marshalls_df = None
        self.label_encoders = {}
        self.scalers = {}
        
    def load_data(self):
        """Load all F1 datasets"""
        self.safety_cars_df = pd.read_csv('safety_cars.csv')
        self.red_flags_df = pd.read_csv('red_flags.csv')
        self.fatal_drivers_df = pd.read_csv('fatal_accidents_drivers.csv')
        self.fatal_marshalls_df = pd.read_csv('fatal_accidents_marshalls.csv')
        
        print("Data loaded successfully!")
        print(f"Safety Cars: {len(self.safety_cars_df)} records")
        print(f"Red Flags: {len(self.red_flags_df)} records")
        print(f"Fatal Driver Accidents: {len(self.fatal_drivers_df)} records")
        print(f"Fatal Marshall Accidents: {len(self.fatal_marshalls_df)} records")
        
    def preprocess_safety_cars(self):
        """Preprocess safety car data for ML models"""
        df = self.safety_cars_df.copy()
        
        # Extract year from race name
        df['Year'] = df['Race'].str.extract(r'(\d{4})').astype(float)
        
        # Extract circuit name (remove year and "Grand Prix")
        df['Circuit'] = df['Race'].str.replace(r'\d{4}\s*', '', regex=True)
        df['Circuit'] = df['Circuit'].str.replace('Grand Prix', '', regex=False).str.strip()
        
        # Create era categories
        df['Era'] = pd.cut(df['Year'], 
                          bins=[0, 1980, 1990, 2000, 2010, 2020, 2030],
                          labels=['1970s', '1980s', '1990s', '2000s', '2010s', '2020s'])
        
        # Clean and standardize causes
        df['Cause_Clean'] = df['Cause'].str.lower()
        df['Cause_Clean'] = df['Cause_Clean'].str.replace(r'/(rain|accident|stranded car)', '', regex=True)
        df['Cause_Clean'] = df['Cause_Clean'].str.replace(r'(two|three|four|multiple)\s+', '', regex=True)
        df['Cause_Clean'] = df['Cause_Clean'].str.replace(r'\s+(from|car)', '', regex=True)
        df['Cause_Clean'] = df['Cause_Clean'].str.strip()
        
        # Map to main categories
        cause_mapping = {
            'accident': 'Accident',
            'rain': 'Rain',
            'debris': 'Debris',
            'stranded car': 'Stranded car',
            'man on track': 'Stranded car',
            'vehicle on track': 'Stranded car',
            'loose drain cover': 'Debris',
            'man on track': 'Stranded car'
        }
        
        df['Cause_Category'] = df['Cause_Clean'].map(cause_mapping)
        df['Cause_Category'] = df['Cause_Category'].fillna('Other')
        
        # Calculate duration properly
        df['Duration'] = df['Retreated'] - df['Deployed']
        df['Duration'] = df['Duration'].fillna(df['FullLaps'])
        
        # Handle missing values
        df = df.dropna(subset=['Deployed', 'Duration'])
        
        return df
    
    def preprocess_red_flags(self):
        """Preprocess red flag data for ML models"""
        df = self.red_flags_df.copy()
        
        # Extract year from race name
        df['Year'] = df['Race'].str.extract(r'(\d{4})').astype(float)
        
        # Extract circuit name
        df['Circuit'] = df['Race'].str.replace(r'\d{4}\s*', '', regex=True)
        df['Circuit'] = df['Circuit'].str.replace('Grand Prix', '', regex=False).str.strip()
        
        # Create era categories
        df['Era'] = pd.cut(df['Year'], 
                          bins=[0, 1980, 1990, 2000, 2010, 2020, 2030],
                          labels=['1970s', '1980s', '1990s', '2000s', '2010s', '2020s'])
        
        # Clean resume status
        df['Resumed_Clean'] = df['Resumed'].fillna('N')
        df['Resumed_Clean'] = df['Resumed_Clean'].replace({'R': 'Y', 'S': 'N'})
        
        return df
    
    def extract_incident_severity(self, text):
        """Extract severity score from incident descriptions"""
        if pd.isna(text):
            return 1
        
        text = str(text).lower()
        severity = 1
        
        # Fatal accidents
        if any(keyword in text for keyword in ['fatal', 'killed', 'died']):
            severity = 5
        # Major accidents with injuries
        elif any(keyword in text for keyword in ['injured', 'hospital', 'serious']):
            severity = 4
        # Multi-car incidents
        elif any(keyword in text for keyword in ['multiple', 'several', 'massive', 'huge']):
            severity = 3
        # Single car crashes
        elif any(keyword in text for keyword in ['crash', 'collision', 'accident']):
            severity = 2
        # Minor incidents
        else:
            severity = 1
            
        return severity
    
    def predict_safety_car_cause(self, lap_number, circuit, era):
        """Predict safety car cause given lap number, circuit, and era"""
        sc_df = self.preprocess_safety_cars()
        
        # Prepare features
        features = ['Deployed', 'Circuit', 'Era']
        X = sc_df[features].copy()
        y = sc_df['Cause_Category']
        
        # Encode categorical variables
        for col in ['Circuit', 'Era']:
            encoder = LabelEncoder()
            X[col] = encoder.fit_transform(X[col].astype(str))
            # Store encoder for later use in prediction
            self.label_encoders[f'sc_cause_{col}'] = encoder
        
        # Train model
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Make prediction
        input_data = pd.DataFrame({
            'Deployed': [lap_number],
            'Circuit': [circuit],
            'Era': [era]
        })
        
        # Encode input
        for col in ['Circuit', 'Era']:
            encoder_key = f'sc_cause_{col}'
            if circuit in self.label_encoders[encoder_key].classes_:
                input_data[col] = self.label_encoders[encoder_key].transform([circuit])[0]
            else:
                # Handle unseen categories - use most common value
                most_common_idx = 0  # Default to first class
                input_data[col] = most_common_idx
        
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        
        # Get probability for predicted cause
        cause_classes = model.classes_
        pred_prob = max(probabilities)
        
        return prediction, pred_prob
    
    def predict_sc_duration(self, lap_number, circuit, era, cause):
        """Predict safety car duration in laps"""
        sc_df = self.preprocess_safety_cars()
        
        # Filter by cause
        cause_df = sc_df[sc_df['Cause_Category'] == cause].copy()
        
        if len(cause_df) < 5:
            return np.mean(sc_df['Duration']), 0.5  # Fallback to overall average
        
        # Prepare features
        features = ['Deployed', 'Circuit', 'Era']
        X = cause_df[features].copy()
        y = cause_df['Duration']
        
        # Encode categorical variables
        for col in ['Circuit', 'Era']:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                X[col] = self.label_encoders[col].fit_transform(X[col].astype(str))
            else:
                # Fit new encoder if needed
                unique_values = X[col].astype(str).unique()
                if not all(val in self.label_encoders[col].classes_ for val in unique_values):
                    self.label_encoders[col] = LabelEncoder()
                    X[col] = self.label_encoders[col].fit_transform(X[col].astype(str))
                else:
                    X[col] = self.label_encoders[col].transform(X[col].astype(str))
        
        # Train model
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Make prediction
        input_data = pd.DataFrame({
            'Deployed': [lap_number],
            'Circuit': [circuit],
            'Era': [era]
        })
        
        # Encode input
        for col in ['Circuit', 'Era']:
            if circuit in self.label_encoders[col].classes_:
                input_data[col] = self.label_encoders[col].transform([circuit])[0]
            else:
                # Handle unseen categories - use most common value
                most_common_idx = 0  # Default to first class
                input_data[col] = most_common_idx
        
        prediction = model.predict(input_data)[0]
        
        # Calculate confidence based on model performance
        train_score = model.score(X_train, y_train)
        confidence = min(train_score, 0.9)  # Cap at 0.9
        
        return round(prediction, 1), confidence
    
    def predict_red_flag_resume_probability(self, circuit, era):
        """Predict probability that a red flag race will resume"""
        rf_df = self.preprocess_red_flags()
        
        # Prepare features
        features = ['Circuit', 'Era']
        X = rf_df[features].copy()
        y = rf_df['Resumed_Clean']
        
        # Encode categorical variables
        for col in ['Circuit', 'Era']:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                X[col] = self.label_encoders[col].fit_transform(X[col].astype(str))
            else:
                # Fit new encoder if needed
                unique_values = X[col].astype(str).unique()
                if not all(val in self.label_encoders[col].classes_ for val in unique_values):
                    self.label_encoders[col] = LabelEncoder()
                    X[col] = self.label_encoders[col].fit_transform(X[col].astype(str))
                else:
                    X[col] = self.label_encoders[col].transform(X[col].astype(str))
        
        # Train model
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Make prediction
        input_data = pd.DataFrame({
            'Circuit': [circuit],
            'Era': [era]
        })
        
        # Encode input
        for col in ['Circuit', 'Era']:
            if circuit in self.label_encoders[col].classes_:
                input_data[col] = self.label_encoders[col].transform([circuit])[0]
            else:
                # Handle unseen categories - use most common value
                most_common_idx = 0  # Default to first class
                input_data[col] = most_common_idx
        
        probabilities = model.predict_proba(input_data)[0]
        
        # Get probability for resume (class 'Y')
        classes = model.classes_
        resume_idx = np.where(classes == 'Y')[0]
        
        if len(resume_idx) > 0:
            resume_prob = probabilities[resume_idx[0]]
        else:
            resume_prob = 0.5  # Default if no resume cases in training
        
        return round(resume_prob, 3)
    
    def calculate_incident_severity(self, incident_text):
        """Calculate incident severity score (1-5) from free text"""
        return self.extract_incident_severity(incident_text)
    
    def get_expected_sc_lap_range(self, circuit):
        """Get expected lap range when SC will be deployed per circuit"""
        sc_df = self.preprocess_safety_cars()
        
        # Filter by circuit
        circuit_data = sc_df[sc_df['Circuit'] == circuit]
        
        if len(circuit_data) < 3:
            # Fallback to overall statistics
            overall_stats = {
                'min_lap': int(sc_df['Deployed'].min()),
                'max_lap': int(sc_df['Deployed'].max()),
                'mean_lap': round(sc_df['Deployed'].mean(), 1),
                'median_lap': int(sc_df['Deployed'].median()),
                'std_lap': round(sc_df['Deployed'].std(), 1),
                'sample_size': len(sc_df)
            }
        else:
            circuit_stats = {
                'min_lap': int(circuit_data['Deployed'].min()),
                'max_lap': int(circuit_data['Deployed'].max()),
                'mean_lap': round(circuit_data['Deployed'].mean(), 1),
                'median_lap': int(circuit_data['Deployed'].median()),
                'std_lap': round(circuit_data['Deployed'].std(), 1),
                'sample_size': len(circuit_data)
            }
            overall_stats = circuit_stats
        
        # Calculate confidence interval (95%)
        if overall_stats['sample_size'] >= 30:
            ci_lower = max(1, overall_stats['mean_lap'] - 1.96 * overall_stats['std_lap'] / np.sqrt(overall_stats['sample_size']))
            ci_upper = overall_stats['mean_lap'] + 1.96 * overall_stats['std_lap'] / np.sqrt(overall_stats['sample_size'])
        else:
            ci_lower = max(1, overall_stats['mean_lap'] - overall_stats['std_lap'])
            ci_upper = overall_stats['mean_lap'] + overall_stats['std_lap']
        
        return {
            'expected_range': (int(ci_lower), int(ci_upper)),
            'most_likely': overall_stats['median_lap'],
            'statistics': overall_stats
        }
    
    def create_visualizations(self):
        """Create comprehensive visualization dashboard"""
        sc_df = self.preprocess_safety_cars()
        rf_df = self.preprocess_red_flags()
        
        # Create figure with subplots
        fig = plt.figure(figsize=(20, 16))
        
        # 1. Safety Car Causes Distribution
        plt.subplot(3, 3, 1)
        cause_counts = sc_df['Cause_Category'].value_counts()
        plt.pie(cause_counts.values, labels=cause_counts.index, autopct='%1.1f%%', startangle=90)
        plt.title('Safety Car Causes Distribution', fontsize=14, fontweight='bold')
        
        # 2. SC Duration by Cause
        plt.subplot(3, 3, 2)
        duration_by_cause = sc_df.groupby('Cause_Category')['Duration'].mean().sort_values(ascending=False)
        bars = plt.bar(duration_by_cause.index, duration_by_cause.values, color='skyblue', edgecolor='navy')
        plt.title('Average SC Duration by Cause', fontsize=14, fontweight='bold')
        plt.xlabel('Cause', fontsize=12)
        plt.ylabel('Duration (laps)', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{height:.1f}', ha='center', va='bottom')
        
        # 3. SC Deployment Lap Distribution
        plt.subplot(3, 3, 3)
        plt.hist(sc_df['Deployed'], bins=20, color='lightcoral', alpha=0.7, edgecolor='darkred')
        plt.title('SC Deployment Lap Distribution', fontsize=14, fontweight='bold')
        plt.xlabel('Lap Number', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.axvline(sc_df['Deployed'].mean(), color='red', linestyle='--', 
                   label=f'Mean: {sc_df["Deployed"].mean():.1f}')
        plt.legend()
        
        # 4. Red Flag Resume Probability by Era
        plt.subplot(3, 3, 4)
        resume_by_era = rf_df.groupby('Era')['Resumed_Clean'].value_counts(normalize=True).unstack()
        if 'Y' in resume_by_era.columns:
            resume_by_era['Y'].plot(kind='bar', color='lightgreen', alpha=0.8)
            plt.title('Red Flag Resume Probability by Era', fontsize=14, fontweight='bold')
            plt.xlabel('Era', fontsize=12)
            plt.ylabel('Resume Probability', fontsize=12)
            plt.xticks(rotation=45, ha='right')
            plt.ylim(0, 1)
        
        # 5. SC Frequency by Circuit (Top 10)
        plt.subplot(3, 3, 5)
        circuit_counts = sc_df['Circuit'].value_counts().head(10)
        bars = plt.barh(circuit_counts.index, circuit_counts.values, color='gold', alpha=0.8)
        plt.title('Top 10 Circuits - SC Frequency', fontsize=14, fontweight='bold')
        plt.xlabel('Number of SC Deployments', fontsize=12)
        plt.ylabel('Circuit', fontsize=12)
        # Add value labels on bars
        for bar in bars:
            width = bar.get_width()
            plt.text(width + 0.1, bar.get_y() + bar.get_height()/2.,
                    f'{int(width)}', ha='left', va='center')
        
        # 6. SC Duration Over Time
        plt.subplot(3, 3, 6)
        yearly_duration = sc_df.groupby('Year')['Duration'].mean()
        plt.plot(yearly_duration.index, yearly_duration.values, marker='o', color='purple', linewidth=2)
        plt.title('Average SC Duration Over Time', fontsize=14, fontweight='bold')
        plt.xlabel('Year', fontsize=12)
        plt.ylabel('Duration (laps)', fontsize=12)
        plt.grid(True, alpha=0.3)
        
        # 7. Incident Severity Distribution (from red flags)
        plt.subplot(3, 3, 7)
        rf_df['Severity'] = rf_df['Incident'].apply(self.extract_incident_severity)
        severity_counts = rf_df['Severity'].value_counts().sort_index()
        bars = plt.bar(severity_counts.index, severity_counts.values, 
                      color=['lightblue', 'yellow', 'orange', 'red', 'darkred'], alpha=0.8)
        plt.title('Incident Severity Distribution', fontsize=14, fontweight='bold')
        plt.xlabel('Severity Score (1-5)', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.xticks([1, 2, 3, 4, 5])
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{int(height)}', ha='center', va='bottom')
        
        # 8. Heatmap: SC Causes by Era
        plt.subplot(3, 3, 8)
        cause_era_crosstab = pd.crosstab(sc_df['Era'], sc_df['Cause_Category'], normalize='index') * 100
        sns.heatmap(cause_era_crosstab, annot=True, fmt='.1f', cmap='YlOrRd', cbar_kws={'label': 'Percentage'})
        plt.title('SC Causes by Era (%)', fontsize=14, fontweight='bold')
        plt.xlabel('Cause', fontsize=12)
        plt.ylabel('Era', fontsize=12)
        
        # 9. Lap Distribution by Circuit (Top 5)
        plt.subplot(3, 3, 9)
        top_circuits = sc_df['Circuit'].value_counts().head(5).index
        for circuit in top_circuits:
            circuit_data = sc_df[sc_df['Circuit'] == circuit]
            plt.hist(circuit_data['Deployed'], alpha=0.6, label=circuit, bins=15)
        plt.title('SC Deployment Laps - Top 5 Circuits', fontsize=14, fontweight='bold')
        plt.xlabel('Lap Number', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        plt.savefig('f1_analytics_dashboard.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def generate_predictions_demo(self):
        """Generate sample predictions to demonstrate the models"""
        print("\n" + "="*60)
        print("F1 PREDICTIVE ANALYTICS - SAMPLE PREDICTIONS")
        print("="*60)
        
        # Sample predictions
        scenarios = [
            {'lap': 15, 'circuit': 'Monaco', 'era': '2010s'},
            {'lap': 30, 'circuit': 'British', 'era': '2020s'},
            {'lap': 5, 'circuit': 'Canadian', 'era': '2000s'},
            {'lap': 45, 'circuit': 'Belgian', 'era': '1990s'}
        ]
        
        for i, scenario in enumerate(scenarios, 1):
            print(f"\nScenario {i}: Lap {scenario['lap']} at {scenario['circuit']} ({scenario['era']})")
            print("-" * 50)
            
            # Predict SC cause
            cause, cause_prob = self.predict_safety_car_cause(
                scenario['lap'], scenario['circuit'], scenario['era']
            )
            print(f"Predicted SC Cause: {cause} (Confidence: {cause_prob:.2%})")
            
            # Predict SC duration
            duration, duration_conf = self.predict_sc_duration(
                scenario['lap'], scenario['circuit'], scenario['era'], cause
            )
            print(f"Predicted SC Duration: {duration} laps (Confidence: {duration_conf:.2%})")
            
            # Predict red flag resume probability
            resume_prob = self.predict_red_flag_resume_probability(
                scenario['circuit'], scenario['era']
            )
            print(f"Red Flag Resume Probability: {resume_prob:.1%}")
            
            # Get expected SC lap range
            lap_range_info = self.get_expected_sc_lap_range(scenario['circuit'])
            expected_range = lap_range_info['expected_range']
            most_likely = lap_range_info['most_likely']
            print(f"Expected SC Deployment Range: Laps {expected_range[0]}-{expected_range[1]}")
            print(f"Most Likely Deployment Lap: {most_likely}")
        
        # Sample incident severity
        print(f"\nIncident Severity Examples:")
        print("-" * 30)
        sample_incidents = [
            "Minor contact between two cars",
            "Multi-car pileup at turn 1",
            "Fatal crash involving barrier collision",
            "Car stranded on track",
            "Serious accident with injuries"
        ]
        
        for incident in sample_incidents:
            severity = self.calculate_incident_severity(incident)
            print(f"'{incident}' -> Severity: {severity}/5")

def main():
    """Main function to run the F1 predictive analytics"""
    print("Initializing F1 Predictive Analytics System...")
    
    # Create analytics instance
    analytics = F1PredictiveAnalytics()
    
    # Load data
    analytics.load_data()
    
    # Create visualizations
    print("\nGenerating visualization dashboard...")
    analytics.create_visualizations()
    
    # Generate sample predictions
    analytics.generate_predictions_demo()
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE!")
    print("Dashboard saved as 'f1_analytics_dashboard.png'")
    print("="*60)

if __name__ == "__main__":
    main()
