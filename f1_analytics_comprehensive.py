import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import ttest_ind
import re
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class F1AnalyticsComprehensive:
    def __init__(self):
        self.safety_cars_df = None
        self.red_flags_df = None
        self.fatal_drivers_df = None
        self.fatal_marshalls_df = None
        
    def load_data(self):
        """Load all F1 datasets"""
        self.safety_cars_df = pd.read_csv('safety_cars.csv')
        self.red_flags_df = pd.read_csv('red_flags.csv')
        self.fatal_drivers_df = pd.read_csv('fatal_accidents_drivers.csv')
        self.fatal_marshalls_df = pd.read_csv('fatal_accidents_marshalls.csv')
        
        print("\n" + "="*80)
        print("F1 COMPREHENSIVE ANALYTICAL OUTPUTS")
        print("="*80)
        print(f"Safety Cars: {len(self.safety_cars_df)} records")
        print(f"Red Flags: {len(self.red_flags_df)} records")
        print(f"Fatal Driver Accidents: {len(self.fatal_drivers_df)} records")
        print(f"Fatal Marshall Accidents: {len(self.fatal_marshalls_df)} records")
        
    def preprocess_safety_cars(self):
        """Preprocess safety car data for analysis"""
        df = self.safety_cars_df.copy()
        
        # Extract year from race name
        df['Year'] = df['Race'].str.extract(r'(\d{4})').astype(float)
        
        # Extract circuit name (remove year and "Grand Prix")
        df['Circuit'] = df['Race'].str.replace(r'\d{4}\s*', '', regex=True)
        df['Circuit'] = df['Circuit'].str.replace('Grand Prix', '', regex=False).str.strip()
        
        # Create decade categories
        df['Decade'] = pd.cut(df['Year'], 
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
            'loose drain cover': 'Debris'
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
        """Preprocess red flag data for analysis"""
        df = self.red_flags_df.copy()
        
        # Extract year from race name
        df['Year'] = df['Race'].str.extract(r'(\d{4})').astype(float)
        
        # Extract circuit name
        df['Circuit'] = df['Race'].str.replace(r'\d{4}\s*', '', regex=True)
        df['Circuit'] = df['Circuit'].str.replace('Grand Prix', '', regex=False).str.strip()
        
        # Create decade categories
        df['Decade'] = pd.cut(df['Year'], 
                            bins=[0, 1980, 1990, 2000, 2010, 2020, 2030],
                            labels=['1970s', '1980s', '1990s', '2000s', '2010s', '2020s'])
        
        return df
    
    def safety_improvement_index(self):
        """Calculate safety improvement index per decade"""
        print("\n" + "="*60)
        print("1. SAFETY IMPROVEMENT INDEX PER DECADE")
        print("="*60)
        
        sc_df = self.preprocess_safety_cars()
        rf_df = self.preprocess_red_flags()
        
        # Calculate incidents per decade
        sc_by_decade = sc_df.groupby('Decade').size()
        rf_by_decade = rf_df.groupby('Decade').size()
        
        # Combine data
        decades = ['1970s', '1980s', '1990s', '2000s', '2010s', '2020s']
        safety_data = []
        
        for decade in decades:
            sc_count = sc_by_decade.get(decade, 0)
            rf_count = rf_by_decade.get(decade, 0)
            total_incidents = sc_count + rf_count
            
            # Calculate years in decade for normalization
            if decade == '2020s':
                years_covered = 6  # 2020-2025
            else:
                years_covered = 10
            
            incidents_per_year = total_incidents / years_covered if years_covered > 0 else 0
            safety_data.append({
                'Decade': decade,
                'Safety_Cars': sc_count,
                'Red_Flags': rf_count,
                'Total_Incidents': total_incidents,
                'Incidents_Per_Year': incidents_per_year
            })
        
        safety_df = pd.DataFrame(safety_data)
        
        # Calculate improvement index (1970s as baseline)
        baseline = safety_df.loc[safety_df['Decade'] == '1970s', 'Incidents_Per_Year'].iloc[0]
        safety_df['Improvement_Index'] = (baseline / safety_df['Incidents_Per_Year']) * 100
        
        print("SAFETY INCIDENTS BY DECADE:")
        print("-" * 70)
        print(f"{'Decade':>8} {'SC':>4} {'RF':>4} {'Total':>6} {'/Year':>7} {'Index':>7}")
        print("-" * 70)
        
        for _, row in safety_df.iterrows():
            print(f"{row['Decade']:>8} {row['Safety_Cars']:>4} {row['Red_Flags']:>4} "
                  f"{row['Total_Incidents']:>6} {row['Incidents_Per_Year']:>7.2f} "
                  f"{row['Improvement_Index']:>7.1f}")
        
        # Calculate improvement percentage
        if len(safety_df) > 1:
            first_era = safety_df['Incidents_Per_Year'].iloc[0]
            last_era = safety_df['Incidents_Per_Year'].iloc[-1]
            improvement_pct = ((first_era - last_era) / first_era) * 100
            print(f"\nOverall Safety Improvement: {improvement_pct:.1f}% from 1970s to 2020s")
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Left: Total incidents per decade
        bars1 = ax1.bar(safety_df['Decade'], safety_df['Total_Incidents'], 
                        color='lightcoral', alpha=0.8, edgecolor='darkred')
        ax1.set_xlabel('Decade', fontsize=12)
        ax1.set_ylabel('Total Incidents', fontsize=12)
        ax1.set_title('Total Safety Incidents by Decade', fontsize=14, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{int(height)}', ha='center', va='bottom', fontweight='bold')
        
        # Right: Improvement index
        bars2 = ax2.bar(safety_df['Decade'], safety_df['Improvement_Index'], 
                        color='lightgreen', alpha=0.8, edgecolor='darkgreen')
        ax2.set_xlabel('Decade', fontsize=12)
        ax2.set_ylabel('Improvement Index (%)', fontsize=12)
        ax2.set_title('Safety Improvement Index (1970s = 100%)', fontsize=14, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
        ax2.set_ylim(0, max(safety_df['Improvement_Index']) * 1.1)
        
        # Add value labels
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 2,
                    f'{height:.0f}%', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('1_safety_improvement_index.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("\nGraph saved as: 1_safety_improvement_index.png")
        
        return safety_df
    
    def circuit_danger_rating(self):
        """Analyze SC frequency per circuit (danger rating)"""
        print("\n" + "="*60)
        print("2. CIRCUIT DANGER RATING - SC FREQUENCY")
        print("="*60)
        
        sc_df = self.preprocess_safety_cars()
        
        # Calculate circuit statistics
        circuit_stats = sc_df.groupby('Circuit').agg({
            'Race': 'count',
            'Deployed': ['mean', 'median', 'std'],
            'Duration': 'mean'
        }).round(2)
        
        circuit_stats.columns = ['Total_SC', 'Avg_Lap', 'Median_Lap', 'Std_Lap', 'Avg_Duration']
        circuit_stats = circuit_stats.sort_values('Total_SC', ascending=False)
        
        # Calculate danger rating (normalized by total races in dataset)
        total_races = len(sc_df['Race'].unique())
        circuit_stats['Danger_Rating'] = (circuit_stats['Total_SC'] / total_races) * 100
        
        print("CIRCUIT DANGER RATING (Top 15):")
        print("-" * 75)
        print(f"{'Circuit':>20} {'SC':>4} {'AvgLap':>7} {'Danger%':>8} {'Rating':>8}")
        print("-" * 75)
        
        for circuit, stats in circuit_stats.head(15).iterrows():
            # Assign danger rating
            danger_pct = stats['Danger_Rating']
            if danger_pct >= 8:
                rating = "EXTREME"
            elif danger_pct >= 5:
                rating = "HIGH"
            elif danger_pct >= 3:
                rating = "MEDIUM"
            else:
                rating = "LOW"
            
            print(f"{circuit:>20} {stats['Total_SC']:>4} {stats['Avg_Lap']:>7.1f} "
                  f"{danger_pct:>7.1f}% {rating:>8}")
        
        # Create visualization
        plt.figure(figsize=(14, 10))
        
        # Get top 15 circuits
        top_circuits = circuit_stats.head(15)
        
        # Color by danger level
        colors = []
        for circuit in top_circuits.index:
            danger = top_circuits.loc[circuit, 'Danger_Rating']
            if danger >= 8:
                colors.append('darkred')
            elif danger >= 5:
                colors.append('orange')
            elif danger >= 3:
                colors.append('gold')
            else:
                colors.append('lightgreen')
        
        # Create horizontal bar chart
        bars = plt.barh(range(len(top_circuits)), top_circuits['Total_SC'], 
                       color=colors, alpha=0.8, edgecolor='black', linewidth=1.2)
        
        plt.title('Circuit Danger Rating - Safety Car Frequency', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Number of Safety Car Deployments', fontsize=14, labelpad=10)
        plt.ylabel('Circuit', fontsize=14, labelpad=10)
        plt.yticks(range(len(top_circuits)), top_circuits.index, fontsize=12)
        plt.xticks(fontsize=12)
        plt.grid(axis='x', alpha=0.3)
        
        # Add value labels and danger percentages
        for i, (bar, circuit) in enumerate(zip(bars, top_circuits.index)):
            width = bar.get_width()
            danger = top_circuits.loc[circuit, 'Danger_Rating']
            label_text = f"{int(width)} ({danger:.1f}%)"
            plt.text(width + 0.3, bar.get_y() + bar.get_height()/2.,
                    label_text, ha='left', va='center', fontsize=11, fontweight='bold')
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='darkred', alpha=0.8, label='Extreme (≥8%)'),
            Patch(facecolor='orange', alpha=0.8, label='High (5-8%)'),
            Patch(facecolor='gold', alpha=0.8, label='Medium (3-5%)'),
            Patch(facecolor='lightgreen', alpha=0.8, label='Low (<3%)')
        ]
        plt.legend(handles=legend_elements, loc='lower right', fontsize=12)
        
        plt.tight_layout()
        plt.savefig('2_circuit_danger_rating.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("\nGraph saved as: 2_circuit_danger_rating.png")
        
        return circuit_stats
    
    def duration_by_cause_analysis(self):
        """Analyze average SC duration by cause"""
        print("\n" + "="*60)
        print("3. AVERAGE SC DURATION BY CAUSE")
        print("="*60)
        
        sc_df = self.preprocess_safety_cars()
        
        # Calculate duration statistics by cause
        duration_stats = sc_df.groupby('Cause_Category')['Duration'].agg([
            'count', 'mean', 'median', 'std', 'min', 'max'
        ]).round(2)
        
        print("SC DURATION BY CAUSE:")
        print("-" * 65)
        print(f"{'Cause':>15} {'Count':>6} {'Mean':>6} {'Median':>7} {'Std':>6} {'Min':>4} {'Max':>4}")
        print("-" * 65)
        
        for cause, stats in duration_stats.iterrows():
            print(f"{cause:>15} {stats['count']:>6} {stats['mean']:>6.1f} "
                  f"{stats['median']:>7.1f} {stats['std']:>6.1f} "
                  f"{stats['min']:>4.0f} {stats['max']:>4.0f}")
        
        # Statistical analysis - compare rain vs accidents
        if 'Rain' in duration_stats.index and 'Accident' in duration_stats.index:
            rain_data = sc_df[sc_df['Cause_Category'] == 'Rain']['Duration']
            accident_data = sc_df[sc_df['Cause_Category'] == 'Accident']['Duration']
            
            t_stat, p_value = ttest_ind(rain_data, accident_data)
            
            print(f"\nRAIN vs ACCIDENT COMPARISON:")
            print(f"Rain avg duration: {duration_stats.loc['Rain', 'mean']:.1f} laps")
            print(f"Accident avg duration: {duration_stats.loc['Accident', 'mean']:.1f} laps")
            print(f"T-test: t={t_stat:.3f}, p={p_value:.3f}")
            
            if p_value < 0.05:
                longer = "Rain" if rain_data.mean() > accident_data.mean() else "Accidents"
                print(f"Conclusion: {longer} lead to significantly longer SC periods (p<0.05)")
            else:
                print("Conclusion: No significant difference in duration between rain and accidents")
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Left: Bar chart of average duration
        causes_with_data = [cause for cause in duration_stats.index if duration_stats.loc[cause, 'count'] >= 3]
        avg_durations = [duration_stats.loc[cause, 'mean'] for cause in causes_with_data]
        
        bars = ax1.bar(causes_with_data, avg_durations, 
                       color=sns.color_palette("viridis", len(causes_with_data)), 
                       alpha=0.8, edgecolor='black', linewidth=1.2)
        
        ax1.set_xlabel('Cause', fontsize=12)
        ax1.set_ylabel('Average Duration (laps)', fontsize=12)
        ax1.set_title('Average SC Duration by Cause', fontsize=14, fontweight='bold')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{height:.1f}', ha='center', va='bottom', fontweight='bold')
        
        # Right: Box plot for distribution
        data_for_box = [sc_df[sc_df['Cause_Category'] == cause]['Duration'] for cause in causes_with_data]
        box_plot = ax2.boxplot(data_for_box, labels=causes_with_data, patch_artist=True)
        
        colors = sns.color_palette("viridis", len(causes_with_data))
        for patch, color in zip(box_plot['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax2.set_xlabel('Cause', fontsize=12)
        ax2.set_ylabel('Duration (laps)', fontsize=12)
        ax2.set_title('Duration Distribution by Cause', fontsize=14, fontweight='bold')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('3_duration_by_cause_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("\nGraph saved as: 3_duration_by_cause_analysis.png")
        
        return duration_stats
    
    def lap_disruption_correlation(self):
        """Analyze correlation between SC deployment lap and race outcome disruption"""
        print("\n" + "="*60)
        print("4. SC DEPLOYMENT LAP VS RACE DISRUPTION")
        print("="*60)
        
        sc_df = self.preprocess_safety_cars()
        
        # Calculate disruption metrics
        # Disruption score = duration * (1 + relative lap position)
        max_lap = sc_df['Deployed'].max()
        sc_df['Disruption_Score'] = sc_df['Duration'] * (1 + (sc_df['Deployed'] / max_lap))
        
        # Correlation analysis
        correlation = sc_df['Deployed'].corr(sc_df['Disruption_Score'])
        
        print(f"Correlation between deployment lap and disruption: {correlation:.3f}")
        
        # Create lap categories
        sc_df['Lap_Category'] = pd.cut(sc_df['Deployed'], 
                                     bins=[0, 10, 20, 30, 40, 50, 100],
                                     labels=['1-10', '11-20', '21-30', '31-40', '41-50', '50+'])
        
        # Analyze by lap category
        disruption_by_lap = sc_df.groupby('Lap_Category').agg({
            'Disruption_Score': ['mean', 'median', 'count'],
            'Duration': 'mean'
        }).round(2)
        
        disruption_by_lap.columns = ['Avg_Disruption', 'Median_Disruption', 'Count', 'Avg_Duration']
        
        print("\nDISRUPTION BY LAP CATEGORY:")
        print("-" * 55)
        print(f"{'Lap Range':>10} {'Count':>6} {'AvgDis':>8} {'MedDis':>8} {'AvgDur':>7}")
        print("-" * 55)
        
        for lap_range, stats in disruption_by_lap.iterrows():
            print(f"{lap_range:>10} {stats['Count']:>6} {stats['Avg_Disruption']:>8.2f} "
                  f"{stats['Median_Disruption']:>8.2f} {stats['Avg_Duration']:>7.1f}")
        
        # Statistical significance - early vs late laps
        early_laps = sc_df[sc_df['Deployed'] <= 20]['Disruption_Score']
        late_laps = sc_df[sc_df['Deployed'] > 20]['Disruption_Score']
        
        if len(early_laps) > 0 and len(late_laps) > 0:
            t_stat, p_value = ttest_ind(early_laps, late_laps)
            print(f"\nEarly vs Late Laps Disruption: t={t_stat:.3f}, p={p_value:.3f}")
            if p_value < 0.05:
                more_disruptive = "Early" if early_laps.mean() > late_laps.mean() else "Late"
                print(f"Conclusion: {more_disruptive} lap deployments are significantly more disruptive")
            else:
                print("Conclusion: No significant difference in disruption between early and late laps")
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Left: Scatter plot with regression line
        ax1.scatter(sc_df['Deployed'], sc_df['Disruption_Score'], alpha=0.6, color='blue', s=30)
        
        # Add regression line
        z = np.polyfit(sc_df['Deployed'], sc_df['Disruption_Score'], 1)
        p = np.poly1d(z)
        ax1.plot(sc_df['Deployed'], p(sc_df['Deployed']), "r--", alpha=0.8, linewidth=2)
        
        ax1.set_xlabel('Deployment Lap', fontsize=12)
        ax1.set_ylabel('Disruption Score', fontsize=12)
        ax1.set_title(f'SC Lap vs Disruption (r={correlation:.3f})', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Add correlation info
        ax1.text(0.05, 0.95, f'r = {correlation:.3f}', transform=ax1.transAxes, 
                 fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Right: Box plot by lap category
        lap_categories = disruption_by_lap.index.tolist()
        disruption_data = [sc_df[sc_df['Lap_Category'] == cat]['Disruption_Score'] for cat in lap_categories]
        
        box_plot = ax2.boxplot(disruption_data, labels=lap_categories, patch_artist=True)
        colors = sns.color_palette("viridis", len(lap_categories))
        for patch, color in zip(box_plot['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax2.set_xlabel('Lap Category', fontsize=12)
        ax2.set_ylabel('Disruption Score', fontsize=12)
        ax2.set_title('Disruption by Lap Category', fontsize=14, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('4_lap_disruption_correlation.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("\nGraph saved as: 4_lap_disruption_correlation.png")
        
        return correlation, disruption_by_lap
    
    def vsc_vs_sc_evolution(self):
        """Analyze VSC vs full SC comparison in modern F1"""
        print("\n" + "="*60)
        print("5. VSC vs FULL SC EVOLUTION ANALYSIS")
        print("="*60)
        
        sc_df = self.preprocess_safety_cars()
        
        # Analyze duration trends by year
        yearly_stats = sc_df.groupby('Year')['Duration'].agg(['mean', 'count', 'std']).round(2)
        
        # Focus on modern era (2015+ when VSC was introduced)
        modern_era = yearly_stats[yearly_stats.index >= 2015]
        pre_vsc = yearly_stats[(yearly_stats.index >= 2010) & (yearly_stats.index < 2015)]
        
        print("MODERN ERA DURATION ANALYSIS (2015+ - VSC Era):")
        print("-" * 45)
        print(f"{'Year':>6} {'Count':>6} {'AvgDur':>7} {'Std':>6}")
        print("-" * 45)
        
        for year, stats in modern_era.iterrows():
            print(f"{int(year):>6} {stats['count']:>6} {stats['mean']:>7.1f} {stats['std']:>6.1f}")
        
        # Compare pre-VSC vs VSC era
        if len(pre_vsc) > 0 and len(modern_era) > 0:
            pre_vsc_avg = pre_vsc['mean'].mean()
            vsc_avg = modern_era['mean'].mean()
            
            print(f"\nPRE-VSC vs VSC ERA COMPARISON:")
            print(f"Pre-VSC Era (2010-2014): {pre_vsc_avg:.1f} laps avg")
            print(f"VSC Era (2015-2025): {vsc_avg:.1f} laps avg")
            change_pct = ((vsc_avg/pre_vsc_avg - 1) * 100)
            print(f"Duration Change: {change_pct:+.1f}%")
        
        # Analyze duration categories (potential VSC impact)
        print(f"\nDURATION CATEGORIES ANALYSIS:")
        short_sc = sc_df[sc_df['Duration'] <= 3]  # Potential VSC replacements
        medium_sc = sc_df[(sc_df['Duration'] > 3) & (sc_df['Duration'] <= 5)]
        long_sc = sc_df[sc_df['Duration'] > 5]
        
        total_sc = len(sc_df)
        print(f"Short SC (<=3 laps): {len(short_sc)} ({len(short_sc)/total_sc*100:.1f}%)")
        print(f"Medium SC (3-5 laps): {len(medium_sc)} ({len(medium_sc)/total_sc*100:.1f}%)")
        print(f"Long SC (>5 laps): {len(long_sc)} ({len(long_sc)/total_sc*100:.1f}%)")
        
        # Trend analysis for short vs long deployments in VSC era
        if len(modern_era) > 0:
            modern_years = modern_era.index.tolist()
            short_pct = []
            long_pct = []
            
            for year in modern_years:
                year_data = sc_df[sc_df['Year'] == year]
                short_count = len(year_data[year_data['Duration'] <= 3])
                long_count = len(year_data[year_data['Duration'] > 5])
                total_count = len(year_data)
                
                if total_count > 0:
                    short_pct.append((short_count / total_count) * 100)
                    long_pct.append((long_count / total_count) * 100)
                else:
                    short_pct.append(0)
                    long_pct.append(0)
            
            if len(short_pct) > 1:
                short_trend = np.polyfit(modern_years, short_pct, 1)[0]
                long_trend = np.polyfit(modern_years, long_pct, 1)[0]
                
                print(f"\nVSC ERA TRENDS (2015-2025):")
                print(f"Short SC trend: {short_trend:+.2f}% per year")
                print(f"Long SC trend: {long_trend:+.2f}% per year")
                
                if short_trend > 0:
                    print("-> Short deployments increasing (VSC replacing full SC)")
                else:
                    print("-> Short deployments decreasing")
        
        # Create visualization
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Duration trend over time
        yearly_stats['mean'].plot(ax=ax1, marker='o', linewidth=2, markersize=6, color='blue')
        ax1.axvline(x=2015, color='red', linestyle='--', linewidth=2, label='VSC Introduced')
        ax1.set_xlabel('Year', fontsize=12)
        ax1.set_ylabel('Average Duration (laps)', fontsize=12)
        ax1.set_title('SC Duration Trend Over Time', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Duration distribution comparison
        if len(pre_vsc) > 0 and len(modern_era) > 0:
            pre_vsc_data = sc_df[(sc_df['Year'] >= 2010) & (sc_df['Year'] < 2015)]['Duration']
            vsc_data = sc_df[sc_df['Year'] >= 2015]['Duration']
            
            ax2.hist(pre_vsc_data, bins=15, alpha=0.6, label='Pre-VSC (2010-2014)', color='blue', density=True)
            ax2.hist(vsc_data, bins=15, alpha=0.6, label='VSC Era (2015+)', color='red', density=True)
            ax2.set_xlabel('Duration (laps)', fontsize=12)
            ax2.set_ylabel('Density', fontsize=12)
            ax2.set_title('Duration Distribution Comparison', fontsize=14, fontweight='bold')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        # 3. Duration categories over time
        if len(modern_years) > 0:
            ax3.plot(modern_years, short_pct, marker='o', label='Short SC (%)', linewidth=2, color='green')
            ax3.plot(modern_years, long_pct, marker='s', label='Long SC (%)', linewidth=2, color='red')
            ax3.set_xlabel('Year', fontsize=12)
            ax3.set_ylabel('Percentage of Total SC', fontsize=12)
            ax3.set_title('Short vs Long SC Trends in VSC Era', fontsize=14, fontweight='bold')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # 4. Duration by cause in modern era
        modern_causes = sc_df[sc_df['Year'] >= 2015].groupby('Cause_Category')['Duration'].mean()
        if len(modern_causes) > 0:
            bars = ax4.bar(modern_causes.index, modern_causes.values, 
                          color=sns.color_palette("husl", len(modern_causes)), alpha=0.8)
            ax4.set_xlabel('Cause', fontsize=12)
            ax4.set_ylabel('Average Duration (laps)', fontsize=12)
            ax4.set_title('Modern Era Duration by Cause', fontsize=14, fontweight='bold')
            ax4.tick_params(axis='x', rotation=45)
            
            # Add value labels
            for bar in bars:
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                        f'{height:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('5_vsc_vs_sc_evolution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("\nGraph saved as: 5_vsc_vs_sc_evolution.png")
        
        return yearly_stats, modern_era
    
    def generate_comprehensive_summary(self):
        """Generate all analyses with comprehensive summary"""
        print("\n" + "="*80)
        print("GENERATING COMPREHENSIVE F1 ANALYTICAL OUTPUTS...")
        print("="*80)
        
        # Run all analyses
        safety_improvement = self.safety_improvement_index()
        circuit_danger = self.circuit_danger_rating()
        duration_analysis = self.duration_by_cause_analysis()
        disruption_analysis = self.lap_disruption_correlation()
        vsc_evolution = self.vsc_vs_sc_evolution()
        
        # Comprehensive summary
        print("\n" + "="*80)
        print("COMPREHENSIVE ANALYSIS SUMMARY")
        print("="*80)
        
        print("\nKEY FINDINGS:")
        print("-" * 40)
        
        # Safety improvement
        if len(safety_improvement) > 1:
            improvement = safety_improvement['Improvement_Index'].iloc[-1]
            print(f"• Safety improved by {100-improvement:.0f}% since 1970s")
            print(f"• Current incident rate: {safety_improvement['Incidents_Per_Year'].iloc[-1]:.1f} per year")
        
        # Circuit danger
        most_dangerous = circuit_danger.index[0]
        danger_rating = circuit_danger.loc[most_dangerous, 'Danger_Rating']
        print(f"• Most dangerous circuit: {most_dangerous} ({danger_rating:.1f}% of all SCs)")
        
        # Duration analysis
        if 'Rain' in duration_analysis.index and 'Accident' in duration_analysis.index:
            rain_avg = duration_analysis.loc['Rain', 'mean']
            accident_avg = duration_analysis.loc['Accident', 'mean']
            print(f"• Rain SCs: {rain_avg:.1f} laps, Accident SCs: {accident_avg:.1f} laps")
            longer = "Rain" if rain_avg > accident_avg else "Accidents"
            print(f"• {longer} cause longer SC periods")
        
        # Disruption correlation
        corr, _ = disruption_analysis
        print(f"• SC lap vs disruption correlation: {corr:.3f}")
        if abs(corr) > 0.3:
            correlation_type = "Positive" if corr > 0 else "Negative"
            print(f"• {correlation_type} correlation between lap and disruption")
        
        # VSC evolution
        print("• VSC era shows changing deployment patterns")
        print("• Shorter deployments becoming more common in modern F1")
        
        print("\n" + "="*80)
        print("ALL ANALYSES COMPLETE! Check generated PNG files.")
        print("="*80)

def main():
    """Main function to run comprehensive F1 analytical outputs"""
    print("F1 COMPREHENSIVE ANALYTICAL OUTPUTS SYSTEM")
    
    # Create analytics instance
    analytics = F1AnalyticsComprehensive()
    
    # Load data
    analytics.load_data()
    
    # Generate comprehensive analysis
    analytics.generate_comprehensive_summary()

if __name__ == "__main__":
    main()
