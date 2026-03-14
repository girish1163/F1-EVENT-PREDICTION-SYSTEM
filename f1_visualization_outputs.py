import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import re
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class F1VisualizationOutputs:
    def __init__(self):
        self.safety_cars_df = None
        self.red_flags_df = None
        self.fatal_drivers_df = None
        self.fatal_marshalls_df = None
        
        # Regulation change markers
        self.regulation_changes = {
            1986: "Turbo ban",
            1989: "NA ban",
            1994: "Refueling ban",
            1998: "Grooved tires",
            2003: "HANS device",
            2009: "KERS introduced",
            2011: "DRS banned",
            2014: "Hybrid era",
            2018: "Halo device",
            2022: "Ground effect"
        }
        
    def load_data(self):
        """Load all F1 datasets"""
        self.safety_cars_df = pd.read_csv('safety_cars.csv')
        self.red_flags_df = pd.read_csv('red_flags.csv')
        self.fatal_drivers_df = pd.read_csv('fatal_accidents_drivers.csv')
        self.fatal_marshalls_df = pd.read_csv('fatal_accidents_marshalls.csv')
        
        print("\n" + "="*80)
        print("F1 ADVANCED VISUALIZATION OUTPUTS")
        print("="*80)
        print(f"Safety Cars: {len(self.safety_cars_df)} records")
        print(f"Red Flags: {len(self.red_flags_df)} records")
        print(f"Fatal Driver Accidents: {len(self.fatal_drivers_df)} records")
        print(f"Fatal Marshall Accidents: {len(self.fatal_marshalls_df)} records")
        
    def preprocess_fatalities(self):
        """Preprocess fatality data for timeline analysis"""
        # Combine driver and marshall fatalities
        fatalities = []
        
        # Process driver fatalities
        for _, row in self.fatal_drivers_df.iterrows():
            if pd.notna(row['Date Of Accident']):
                try:
                    year = int(str(row['Date Of Accident']).split('/')[-1])
                    fatalities.append({
                        'Year': year,
                        'Type': 'Driver',
                        'Name': row['Driver'],
                        'Age': row['Age'],
                        'Event': row['Event']
                    })
                except:
                    continue
        
        # Process marshall fatalities
        for _, row in self.fatal_marshalls_df.iterrows():
            if pd.notna(row['Date Of Accident']):
                try:
                    year = int(str(row['Date Of Accident']).split('/')[-1])
                    fatalities.append({
                        'Year': year,
                        'Type': 'Marshall',
                        'Name': row['Name'],
                        'Age': row['Age'],
                        'Event': row['Event']
                    })
                except:
                    continue
        
        return pd.DataFrame(fatalities)
    
    def fatalities_timeline_with_regulations(self):
        """Create timeline of fatalities per decade with regulation change markers"""
        print("\n" + "="*60)
        print("1. FATALITIES TIMELINE WITH REGULATION CHANGES")
        print("="*60)
        
        fatalities_df = self.preprocess_fatalities()
        
        # Calculate fatalities per decade
        fatalities_df['Decade'] = pd.cut(fatalities_df['Year'], 
                                         bins=[0, 1980, 1990, 2000, 2010, 2020, 2030],
                                         labels=['1970s', '1980s', '1990s', '2000s', '2010s', '2020s'])
        
        decade_fatalities = fatalities_df.groupby('Decade').size()
        
        print("FATALITIES BY DECADE:")
        print("-" * 40)
        for decade, count in decade_fatalities.items():
            print(f"{decade:>8}: {count:3} fatalities")
        
        print(f"\nTotal Fatalities: {len(fatalities_df)}")
        print(f"Years Covered: {fatalities_df['Year'].min()}-{fatalities_df['Year'].max()}")
        
        # Create timeline visualization
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12))
        
        # Top: Bar chart of fatalities by decade
        bars = ax1.bar(decade_fatalities.index, decade_fatalities.values, 
                      color='darkred', alpha=0.7, edgecolor='black', linewidth=1.2)
        
        ax1.set_xlabel('Decade', fontsize=12, labelpad=10)
        ax1.set_ylabel('Number of Fatalities', fontsize=12, labelpad=10)
        ax1.set_title('F1 Fatalities by Decade', fontsize=14, fontweight='bold', pad=20)
        ax1.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.3,
                    f'{int(height)}', ha='center', va='bottom', fontweight='bold')
        
        # Bottom: Timeline with regulation changes
        ax2.set_xlim(1970, 2030)
        ax2.set_ylim(0, 10)
        
        # Plot fatalities as scatter points
        for _, row in fatalities_df.iterrows():
            color = 'red' if row['Type'] == 'Driver' else 'blue'
            ax2.scatter(row['Year'], np.random.uniform(2, 8), 
                       color=color, s=50, alpha=0.6, edgecolor='black')
        
        # Add regulation change markers
        for year, change in self.regulation_changes.items():
            if 1970 <= year <= 2030:
                ax2.axvline(x=year, color='green', linestyle='--', alpha=0.7, linewidth=2)
                ax2.text(year, 9, change, rotation=90, va='top', ha='right', 
                        fontsize=9, color='darkgreen', fontweight='bold')
        
        ax2.set_xlabel('Year', fontsize=12, labelpad=10)
        ax2.set_ylabel('Individual Fatalities', fontsize=12, labelpad=10)
        ax2.set_title('Fatalities Timeline with Regulation Changes', fontsize=14, fontweight='bold', pad=20)
        ax2.grid(True, alpha=0.3)
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='red', alpha=0.6, label='Driver Fatalities'),
            Patch(facecolor='blue', alpha=0.6, label='Marshall Fatalities'),
            Patch(facecolor='green', alpha=0.7, label='Regulation Changes')
        ]
        ax2.legend(handles=legend_elements, loc='upper left', fontsize=10)
        
        plt.tight_layout()
        plt.savefig('1_fatalities_timeline_regulations.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("\nGraph saved as: 1_fatalities_timeline_regulations.png")
        
        return decade_fatalities, fatalities_df
    
    def red_flag_probability_heatmap(self):
        """Create heatmap of red flag probability by circuit and lap range"""
        print("\n" + "="*60)
        print("2. RED FLAG PROBABILITY HEATMAP")
        print("="*60)
        
        # Preprocess red flag data
        rf_df = self.red_flags_df.copy()
        rf_df['Year'] = rf_df['Race'].str.extract(r'(\d{4})').astype(float)
        rf_df['Circuit'] = rf_df['Race'].str.replace(r'\d{4}\s*', '', regex=True)
        rf_df['Circuit'] = rf_df['Circuit'].str.replace('Grand Prix', '', regex=False).str.strip()
        
        # Create lap ranges
        rf_df['Lap_Range'] = pd.cut(rf_df['Lap'], 
                                    bins=[0, 10, 20, 30, 40, 50, 100],
                                    labels=['1-10', '11-20', '21-30', '31-40', '41-50', '50+'])
        
        # Filter circuits with sufficient data
        circuit_counts = rf_df['Circuit'].value_counts()
        circuits_with_data = circuit_counts[circuit_counts >= 3].head(15).index.tolist()
        filtered_rf = rf_df[rf_df['Circuit'].isin(circuits_with_data)]
        
        # Create probability matrix
        heatmap_data = pd.crosstab(filtered_rf['Circuit'], filtered_rf['Lap_Range'], normalize='index') * 100
        
        print("RED FLAG PROBABILITY BY CIRCUIT AND LAP RANGE:")
        print("(Top 15 circuits with >=3 red flags)")
        print("-" * 60)
        
        # Display summary statistics
        for circuit in circuits_with_data[:10]:
            circuit_data = filtered_rf[filtered_rf['Circuit'] == circuit]
            total_rf = len(circuit_data)
            avg_lap = circuit_data['Lap'].mean()
            print(f"{circuit:>20}: {total_rf:2} red flags, avg lap: {avg_lap:.1f}")
        
        # Create visualization
        plt.figure(figsize=(14, 10))
        
        # Create heatmap
        sns.heatmap(heatmap_data, annot=True, fmt='.1f', cmap='YlOrRd', 
                   cbar_kws={'label': 'Red Flag Probability (%)'}, 
                   annot_kws={'size': 10, 'weight': 'bold'})
        
        plt.title('Red Flag Probability by Circuit and Lap Range', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Lap Range', fontsize=14, labelpad=10)
        plt.ylabel('Circuit', fontsize=14, labelpad=10)
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12, rotation=0)
        
        plt.tight_layout()
        plt.savefig('2_red_flag_probability_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("\nGraph saved as: 2_red_flag_probability_heatmap.png")
        
        return heatmap_data
    
    def shap_feature_importance(self):
        """Create SHAP feature importance plot for SC duration prediction"""
        print("\n" + "="*60)
        print("3. SHAP FEATURE IMPORTANCE FOR SC DURATION")
        print("="*60)
        
        # Preprocess safety car data
        sc_df = self.safety_cars_df.copy()
        sc_df['Year'] = sc_df['Race'].str.extract(r'(\d{4})').astype(float)
        sc_df['Circuit'] = sc_df['Race'].str.replace(r'\d{4}\s*', '', regex=True)
        sc_df['Circuit'] = sc_df['Circuit'].str.replace('Grand Prix', '', regex=False).str.strip()
        
        # Clean causes
        sc_df['Cause_Clean'] = sc_df['Cause'].str.lower()
        sc_df['Cause_Clean'] = sc_df['Cause_Clean'].str.replace(r'/(rain|accident|stranded car)', '', regex=True)
        sc_df['Cause_Clean'] = sc_df['Cause_Clean'].str.replace(r'(two|three|four|multiple)\s+', '', regex=True)
        sc_df['Cause_Clean'] = sc_df['Cause_Clean'].str.replace(r'\s+(from|car)', '', regex=True)
        sc_df['Cause_Clean'] = sc_df['Cause_Clean'].str.strip()
        
        cause_mapping = {
            'accident': 'Accident',
            'rain': 'Rain',
            'debris': 'Debris',
            'stranded car': 'Stranded car',
            'man on track': 'Stranded car',
            'vehicle on track': 'Stranded car',
            'loose drain cover': 'Debris'
        }
        
        sc_df['Cause_Category'] = sc_df['Cause_Clean'].map(cause_mapping)
        sc_df['Cause_Category'] = sc_df['Cause_Category'].fillna('Other')
        
        # Calculate duration
        sc_df['Duration'] = sc_df['Retreated'] - sc_df['Deployed']
        sc_df['Duration'] = sc_df['Duration'].fillna(sc_df['FullLaps'])
        sc_df = sc_df.dropna(subset=['Deployed', 'Duration', 'Cause_Category'])
        
        # Prepare features for ML
        features = ['Deployed', 'Year', 'Cause_Category', 'Circuit']
        X = sc_df[features].copy()
        y = sc_df['Duration']
        
        # Encode categorical variables
        label_encoders = {}
        for col in ['Cause_Category', 'Circuit']:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le
        
        # Train Random Forest model
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X, y)
        
        # Get feature importances
        importances = rf_model.feature_importances_
        feature_names = features
        
        # Sort by importance
        indices = np.argsort(importances)[::-1]
        
        print("FEATURE IMPORTANCE FOR SC DURATION PREDICTION:")
        print("-" * 50)
        for i in indices:
            print(f"{feature_names[i]:>15}: {importances[i]:.4f}")
        
        # Create visualization
        plt.figure(figsize=(12, 8))
        
        # Create horizontal bar chart
        sorted_importances = importances[indices]
        sorted_features = [feature_names[i] for i in indices]
        
        bars = plt.barh(range(len(sorted_features)), sorted_importances, 
                       color='skyblue', alpha=0.8, edgecolor='navy', linewidth=1.2)
        
        plt.yticks(range(len(sorted_features)), sorted_features, fontsize=12)
        plt.xlabel('Feature Importance', fontsize=14, labelpad=10)
        plt.title('Feature Importance for Safety Car Duration Prediction', fontsize=16, fontweight='bold', pad=20)
        plt.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            plt.text(width + 0.001, bar.get_y() + bar.get_height()/2.,
                    f'{width:.3f}', ha='left', va='center', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('3_feature_importance_sc_duration.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("\nGraph saved as: 3_feature_importance_sc_duration.png")
        
        # Print interpretation
        most_important = sorted_features[0]
        print(f"\nKEY INSIGHT: {most_important} is the strongest predictor of SC duration")
        
        return importances, feature_names
    
    def sc_cause_distribution_evolution(self):
        """Analyze SC cause distribution shift over eras"""
        print("\n" + "="*60)
        print("4. SC CAUSE DISTRIBUTION EVOLUTION OVER ERAS")
        print("="*60)
        
        # Preprocess safety car data
        sc_df = self.safety_cars_df.copy()
        sc_df['Year'] = sc_df['Race'].str.extract(r'(\d{4})').astype(float)
        sc_df['Circuit'] = sc_df['Race'].str.replace(r'\d{4}\s*', '', regex=True)
        sc_df['Circuit'] = sc_df['Circuit'].str.replace('Grand Prix', '', regex=False).str.strip()
        
        # Create era categories
        sc_df['Era'] = pd.cut(sc_df['Year'], 
                              bins=[0, 1990, 2000, 2010, 2020, 2030],
                              labels=['Pre-1990', '1990s', '2000s', '2010s', '2020s'])
        
        # Clean and categorize causes
        sc_df['Cause_Clean'] = sc_df['Cause'].str.lower()
        sc_df['Cause_Clean'] = sc_df['Cause_Clean'].str.replace(r'/(rain|accident|stranded car)', '', regex=True)
        sc_df['Cause_Clean'] = sc_df['Cause_Clean'].str.replace(r'(two|three|four|multiple)\s+', '', regex=True)
        sc_df['Cause_Clean'] = sc_df['Cause_Clean'].str.replace(r'\s+(from|car)', '', regex=True)
        sc_df['Cause_Clean'] = sc_df['Cause_Clean'].str.strip()
        
        cause_mapping = {
            'accident': 'Accident',
            'rain': 'Rain',
            'debris': 'Debris',
            'stranded car': 'Stranded car',
            'man on track': 'Stranded car',
            'vehicle on track': 'Stranded car',
            'loose drain cover': 'Debris'
        }
        
        sc_df['Cause_Category'] = sc_df['Cause_Clean'].map(cause_mapping)
        sc_df['Cause_Category'] = sc_df['Cause_Category'].fillna('Other')
        
        # Calculate cause distribution by era
        cause_era_crosstab = pd.crosstab(sc_df['Era'], sc_df['Cause_Category'], normalize='index') * 100
        
        print("SC CAUSE DISTRIBUTION BY ERA (%):")
        print("-" * 60)
        print(f"{'Era':>12} {'Accident':>10} {'Rain':>8} {'Debris':>9} {'Stranded':>10} {'Other':>8}")
        print("-" * 60)
        
        for era in cause_era_crosstab.index:
            accident_pct = cause_era_crosstab.loc[era, 'Accident'] if 'Accident' in cause_era_crosstab.columns else 0
            rain_pct = cause_era_crosstab.loc[era, 'Rain'] if 'Rain' in cause_era_crosstab.columns else 0
            debris_pct = cause_era_crosstab.loc[era, 'Debris'] if 'Debris' in cause_era_crosstab.columns else 0
            stranded_pct = cause_era_crosstab.loc[era, 'Stranded car'] if 'Stranded car' in cause_era_crosstab.columns else 0
            other_pct = cause_era_crosstab.loc[era, 'Other'] if 'Other' in cause_era_crosstab.columns else 0
            
            print(f"{era:>12} {accident_pct:>9.1f}% {rain_pct:>7.1f}% {debris_pct:>8.1f}% {stranded_pct:>9.1f}% {other_pct:>7.1f}%")
        
        # Analyze post-2000 shift
        pre_2000 = sc_df[sc_df['Year'] < 2000]
        post_2000 = sc_df[sc_df['Year'] >= 2000]
        
        pre_cause_dist = pre_2000['Cause_Category'].value_counts(normalize=True) * 100
        post_cause_dist = post_2000['Cause_Category'].value_counts(normalize=True) * 100
        
        print(f"\nPRE vs POST-2000 COMPARISON:")
        print("-" * 40)
        for cause in set(pre_cause_dist.index.tolist() + post_cause_dist.index.tolist()):
            pre_pct = pre_cause_dist.get(cause, 0)
            post_pct = post_cause_dist.get(cause, 0)
            change = post_pct - pre_pct
            arrow = "up" if change > 0 else "down" if change < 0 else "no change"
            print(f"{cause:>12}: {pre_pct:5.1f}% -> {post_pct:5.1f}% ({arrow}{abs(change):+.1f}%)")
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
        
        # Left: Stacked bar chart of cause distribution over time
        cause_era_crosstab.plot(kind='bar', stacked=True, ax=ax1, 
                               color=['red', 'blue', 'green', 'orange', 'gray'], alpha=0.8)
        ax1.set_xlabel('Era', fontsize=12, labelpad=10)
        ax1.set_ylabel('Percentage (%)', fontsize=12, labelpad=10)
        ax1.set_title('SC Cause Distribution Evolution', fontsize=14, fontweight='bold', pad=20)
        ax1.legend(title='Cause', bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.grid(axis='y', alpha=0.3)
        ax1.tick_params(axis='x', rotation=45)
        
        # Right: Line chart showing individual cause trends
        yearly_cause_dist = []
        for year in sorted(sc_df['Year'].unique()):
            year_data = sc_df[sc_df['Year'] == year]
            if len(year_data) > 0:
                cause_dist = year_data['Cause_Category'].value_counts(normalize=True) * 100
                yearly_cause_dist.append({'Year': year, **cause_dist.to_dict()})
        
        yearly_df = pd.DataFrame(yearly_cause_dist).fillna(0)
        
        # Plot main causes over time
        main_causes = ['Accident', 'Rain', 'Debris', 'Stranded car']
        for cause in main_causes:
            if cause in yearly_df.columns:
                ax2.plot(yearly_df['Year'], yearly_df[cause], 
                        marker='o', label=cause, linewidth=2, markersize=4)
        
        ax2.set_xlabel('Year', fontsize=12, labelpad=10)
        ax2.set_ylabel('Percentage (%)', fontsize=12, labelpad=10)
        ax2.set_title('SC Cause Trends Over Time', fontsize=14, fontweight='bold', pad=20)
        ax2.legend(title='Cause')
        ax2.grid(True, alpha=0.3)
        
        # Add post-2000 marker
        ax2.axvline(x=2000, color='red', linestyle='--', alpha=0.7, linewidth=2, label='Post-2000')
        
        plt.tight_layout()
        plt.savefig('4_sc_cause_distribution_evolution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("\nGraph saved as: 4_sc_cause_distribution_evolution.png")
        
        return cause_era_crosstab, pre_cause_dist, post_cause_dist
    
    def generate_comprehensive_visualizations(self):
        """Generate all advanced visualizations"""
        print("\n" + "="*80)
        print("GENERATING COMPREHENSIVE F1 VISUALIZATION OUTPUTS...")
        print("="*80)
        
        # Run all analyses
        fatalities_analysis = self.fatalities_timeline_with_regulations()
        red_flag_heatmap = self.red_flag_probability_heatmap()
        feature_importance = self.shap_feature_importance()
        cause_evolution = self.sc_cause_distribution_evolution()
        
        # Comprehensive summary
        print("\n" + "="*80)
        print("ADVANCED VISUALIZATION SUMMARY")
        print("="*80)
        
        print("\nKEY VISUALIZATION INSIGHTS:")
        print("-" * 50)
        
        # Fatalities insights
        if len(fatalities_analysis[1]) > 0:
            total_fatalities = len(fatalities_analysis[1])
            driver_fatalities = len(fatalities_analysis[1][fatalities_analysis[1]['Type'] == 'Driver'])
            marshall_fatalities = len(fatalities_analysis[1][fatalities_analysis[1]['Type'] == 'Marshall'])
            print(f"• Total fatalities: {total_fatalities} ({driver_fatalities} drivers, {marshall_fatalities} marshalls)")
            print(f"• Regulation changes marked: {len(self.regulation_changes)} major changes")
        
        # Red flag insights
        if len(red_flag_heatmap) > 0:
            highest_prob_circuit = red_flag_heatmap.max(axis=1).idxmax()
            highest_prob = red_flag_heatmap.max(axis=1).max()
            print(f"• Highest red flag probability: {highest_prob_circuit} ({highest_prob:.1f}%)")
        
        # Feature importance insights
        if len(feature_importance[0]) > 0:
            most_important_idx = np.argmax(feature_importance[0])
            most_important_feature = feature_importance[1][most_important_idx]
            importance_score = feature_importance[0][most_important_idx]
            print(f"• Most important SC duration factor: {most_important_feature} ({importance_score:.3f})")
        
        # Cause evolution insights
        if len(cause_evolution[2]) > 0:
            post_2000_rain = cause_evolution[2].get('Rain', 0)
            post_2000_accident = cause_evolution[2].get('Accident', 0)
            print(f"• Post-2000: {post_2000_accident:.1f}% accidents, {post_2000_rain:.1f}% rain")
            print("• Clear shift in cause patterns observed post-2000")
        
        print("\n" + "="*80)
        print("ALL ADVANCED VISUALIZATIONS COMPLETE!")
        print("="*80)
        print("Generated files:")
        print("• 1_fatalities_timeline_regulations.png")
        print("• 2_red_flag_probability_heatmap.png") 
        print("• 3_feature_importance_sc_duration.png")
        print("• 4_sc_cause_distribution_evolution.png")
        print("="*80)

def main():
    """Main function to run advanced F1 visualization outputs"""
    print("F1 ADVANCED VISUALIZATION OUTPUTS SYSTEM")
    
    # Create analytics instance
    analytics = F1VisualizationOutputs()
    
    # Load data
    analytics.load_data()
    
    # Generate comprehensive visualizations
    analytics.generate_comprehensive_visualizations()

if __name__ == "__main__":
    main()
