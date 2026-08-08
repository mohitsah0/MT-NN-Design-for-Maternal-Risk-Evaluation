#!/usr/bin/env python3
"""
Multi-Task Learning Analysis for Maternal Health Prediction
Integrates predictions from multiple tasks and manages multimodal data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import joblib
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams.update({
    'figure.figsize': (14, 10),
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'figure.dpi': 300
})

class MultiTaskAnalyzer:
    """Unified framework for multi-task maternal health predictions"""
    
    def __init__(self, output_dir='../Output_Analysis/'):
        self.output_dir = output_dir
        self.models = {}
        self.scaler = StandardScaler()
        self.predictions = {}
        
    def load_trained_models(self):
        """Load all trained models from disk"""
        print("=" * 70)
        print("LOADING TRAINED MODELS")
        print("=" * 70)
        
        tasks = ['Risk_Regression', 'Abortion_Classification', 'Mortality_Classification']
        
        for task in tasks:
            try:
                model_path = f'{self.output_dir}{task}_best_model.pkl'
                self.models[task] = joblib.load(model_path)
                print(f"✓ Loaded: {task}")
            except FileNotFoundError:
                print(f"⚠ Model not found: {task}")
        
        return len(self.models) > 0
    
    def load_test_data(self, filepath):
        """Load processed feature data for prediction"""
        processed_path = f'{self.output_dir}processed_features.csv'
        print(f"\n✓ Loading processed feature data: {processed_path}")
        
        X = pd.read_csv(processed_path)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
        
        print(f"  • Test set shape: {X_scaled_df.shape}")
        
        return X_scaled_df
    
    def make_predictions(self, X_test):
        """Make predictions for all tasks"""
        print("\n" + "=" * 70)
        print("MULTI-TASK PREDICTIONS")
        print("=" * 70)
        
        predictions = {}
        
        # Task 1: Risk Assessment Regression
        if 'Risk_Regression' in self.models:
            print("\n[TASK 1] Risk Assessment Predictions")
            risk_model = self.models['Risk_Regression']
            risk_predictions = risk_model.predict(X_test)
            predictions['Risk_Percentage'] = risk_predictions
            print(f"  ✓ Min Risk: {risk_predictions.min():.2f}%")
            print(f"  ✓ Mean Risk: {risk_predictions.mean():.2f}%")
            print(f"  ✓ Max Risk: {risk_predictions.max():.2f}%")
        
        # Task 2: Abortion Prediction
        if 'Abortion_Classification' in self.models:
            print("\n[TASK 2] Abortion Risk Predictions")
            abortion_model = self.models['Abortion_Classification']
            abortion_pred = abortion_model.predict(X_test)
            abortion_proba = abortion_model.predict_proba(X_test)[:, 1]
            predictions['Abortion_Prediction'] = abortion_pred
            predictions['Abortion_Probability'] = abortion_proba
            print(f"  ✓ High-Risk Cases: {(abortion_pred == 1).sum()} ({(abortion_pred == 1).mean()*100:.1f}%)")
            print(f"  ✓ Mean Probability: {abortion_proba.mean():.4f}")
        
        # Task 3: Maternal Mortality Prediction
        if 'Mortality_Classification' in self.models:
            print("\n[TASK 3] Maternal Mortality Predictions")
            mortality_model = self.models['Mortality_Classification']
            mortality_pred = mortality_model.predict(X_test)
            mortality_proba = mortality_model.predict_proba(X_test)[:, 1]
            predictions['Mortality_Prediction'] = mortality_pred
            predictions['Mortality_Probability'] = mortality_proba
            print(f"  ✓ High-Risk Cases: {(mortality_pred == 1).sum()} ({(mortality_pred == 1).mean()*100:.1f}%)")
            print(f"  ✓ Mean Probability: {mortality_proba.mean():.4f}")
        
        self.predictions = predictions
        return predictions
    
    def generate_prediction_summary(self):
        """Generate comprehensive prediction summary"""
        print("\n" + "=" * 70)
        print("PREDICTION SUMMARY REPORT")
        print("=" * 70)
        
        summary_df = pd.DataFrame()
        
        for key, values in self.predictions.items():
            if isinstance(values, np.ndarray):
                summary_df[key] = values
        
        summary_df.to_csv(f'{self.output_dir}prediction_summary.csv', index=False)
        
        # Create detailed statistics
        stats_report = f"""
MULTI-TASK PREDICTION STATISTICS
{'=' * 70}

RISK ASSESSMENT (REGRESSION):
  • Mean Risk: {self.predictions.get('Risk_Percentage', [0]).mean():.2f}%
  • Std Dev: {np.std(self.predictions.get('Risk_Percentage', [0])):.2f}%
  • Min: {np.min(self.predictions.get('Risk_Percentage', [0])):.2f}%
  • Max: {np.max(self.predictions.get('Risk_Percentage', [0])):.2f}%

ABORTION RISK (CLASSIFICATION):
  • High-Risk Count: {np.sum(self.predictions.get('Abortion_Prediction', [0]) == 1)}
  • Low-Risk Count: {np.sum(self.predictions.get('Abortion_Prediction', [0]) == 0)}
  • Mean Probability: {np.mean(self.predictions.get('Abortion_Probability', [0])):.4f}

MATERNAL MORTALITY RISK (CLASSIFICATION):
  • High-Risk Count: {np.sum(self.predictions.get('Mortality_Prediction', [0]) == 1)}
  • Low-Risk Count: {np.sum(self.predictions.get('Mortality_Prediction', [0]) == 0)}
  • Mean Probability: {np.mean(self.predictions.get('Mortality_Probability', [0])):.4f}

RISK STRATIFICATION:
  • Very High Risk (>80%): {np.sum(self.predictions.get('Risk_Percentage', [0]) >= 80)}
  • High Risk (60-80%): {np.sum((self.predictions.get('Risk_Percentage', [0]) >= 60) & (self.predictions.get('Risk_Percentage', [0]) < 80))}
  • Moderate Risk (40-60%): {np.sum((self.predictions.get('Risk_Percentage', [0]) >= 40) & (self.predictions.get('Risk_Percentage', [0]) < 60))}
  • Low Risk (<40%): {np.sum(self.predictions.get('Risk_Percentage', [0]) < 40)}
{'=' * 70}
"""
        
        with open(f'{self.output_dir}prediction_statistics.txt', 'w') as f:
            f.write(stats_report)
        
        print("✓ Summary report saved!")
        return summary_df
    
    def visualize_predictions(self):
        """Create comprehensive prediction visualizations"""
        print("\n" + "=" * 70)
        print("CREATING PREDICTION VISUALIZATIONS")
        print("=" * 70)
        
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)
        
        # 1. Risk Distribution
        ax1 = fig.add_subplot(gs[0, 0])
        risk_preds = self.predictions.get('Risk_Percentage', [])
        if len(risk_preds) > 0:
            ax1.hist(risk_preds, bins=40, color='skyblue', edgecolor='black', alpha=0.7)
            ax1.axvline(np.mean(risk_preds), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(risk_preds):.1f}%')
            ax1.set_xlabel('Predicted Risk %')
            ax1.set_ylabel('Frequency')
            ax1.set_title('Risk Score Distribution', fontweight='bold')
            ax1.legend()
        
        # 2. Abortion Risk Distribution
        ax2 = fig.add_subplot(gs[0, 1])
        abortion_proba = self.predictions.get('Abortion_Probability', [])
        if len(abortion_proba) > 0:
            ax2.hist(abortion_proba, bins=30, color='coral', edgecolor='black', alpha=0.7)
            ax2.axvline(np.mean(abortion_proba), color='darkred', linestyle='--', linewidth=2, label=f'Mean: {np.mean(abortion_proba):.3f}')
            ax2.set_xlabel('Abortion Risk Probability')
            ax2.set_ylabel('Frequency')
            ax2.set_title('Abortion Risk Distribution', fontweight='bold')
            ax2.legend()
        
        # 3. Mortality Risk Distribution
        ax3 = fig.add_subplot(gs[0, 2])
        mortality_proba = self.predictions.get('Mortality_Probability', [])
        if len(mortality_proba) > 0:
            ax3.hist(mortality_proba, bins=30, color='lightgreen', edgecolor='black', alpha=0.7)
            ax3.axvline(np.mean(mortality_proba), color='darkgreen', linestyle='--', linewidth=2, label=f'Mean: {np.mean(mortality_proba):.3f}')
            ax3.set_xlabel('Mortality Risk Probability')
            ax3.set_ylabel('Frequency')
            ax3.set_title('Mortality Risk Distribution', fontweight='bold')
            ax3.legend()
        
        # 4. Risk Stratification Pie Chart
        ax4 = fig.add_subplot(gs[1, 0])
        risk_preds = self.predictions.get('Risk_Percentage', [])
        if len(risk_preds) > 0:
            very_high = np.sum(risk_preds >= 80)
            high = np.sum((risk_preds >= 60) & (risk_preds < 80))
            moderate = np.sum((risk_preds >= 40) & (risk_preds < 60))
            low = np.sum(risk_preds < 40)
            
            sizes = [very_high, high, moderate, low]
            labels = [f'Very High\n(≥80%)\n{very_high}', f'High\n(60-80%)\n{high}',
                     f'Moderate\n(40-60%)\n{moderate}', f'Low\n(<40%)\n{low}']
            colors = ['#ff6b6b', '#ffa500', '#ffed4e', '#87ceeb']
            
            ax4.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
            ax4.set_title('Risk Stratification', fontweight='bold')
        
        # 5. Multi-Task Prediction Comparison
        ax5 = fig.add_subplot(gs[1, 1])
        abortion_pred = self.predictions.get('Abortion_Prediction', [])
        mortality_pred = self.predictions.get('Mortality_Prediction', [])
        
        if len(abortion_pred) > 0 and len(mortality_pred) > 0:
            categories = ['Both\nLow Risk', 'Abortion\nOnly', 'Mortality\nOnly', 'Both\nHigh Risk']
            
            both_low = np.sum((abortion_pred == 0) & (mortality_pred == 0))
            abortion_only = np.sum((abortion_pred == 1) & (mortality_pred == 0))
            mortality_only = np.sum((abortion_pred == 0) & (mortality_pred == 1))
            both_high = np.sum((abortion_pred == 1) & (mortality_pred == 1))
            
            counts = [both_low, abortion_only, mortality_only, both_high]
            colors = ['#87ceeb', '#ffb3b3', '#b3ffb3', '#ff6b6b']
            
            bars = ax5.bar(categories, counts, color=colors, edgecolor='black')
            ax5.set_ylabel('Number of Cases')
            ax5.set_title('Multi-Task Risk Combinations', fontweight='bold')
            
            for bar, count in zip(bars, counts):
                height = bar.get_height()
                ax5.text(bar.get_x() + bar.get_width()/2., height,
                        f'{count}', ha='center', va='bottom', fontweight='bold')
        
        # 6. Risk-Probability Correlation
        ax6 = fig.add_subplot(gs[1, 2])
        risk_preds = self.predictions.get('Risk_Percentage', [])
        mortality_proba = self.predictions.get('Mortality_Probability', [])
        
        if len(risk_preds) > 0 and len(mortality_proba) > 0:
            ax6.scatter(risk_preds, mortality_proba, alpha=0.6, s=50, color='purple')
            
            # Add correlation coefficient
            corr = np.corrcoef(risk_preds, mortality_proba)[0, 1]
            ax6.text(0.05, 0.95, f'Correlation: {corr:.3f}', 
                    transform=ax6.transAxes, fontsize=11, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            ax6.set_xlabel('Risk Percentage')
            ax6.set_ylabel('Mortality Probability')
            ax6.set_title('Risk vs Mortality Correlation', fontweight='bold')
        
        plt.suptitle('MULTI-TASK PREDICTION ANALYSIS', fontsize=16, fontweight='bold', y=0.995)
        plt.savefig(f'{self.output_dir}03_prediction_analysis.png', dpi=300, bbox_inches='tight')
        print("✓ Prediction visualization saved: 03_prediction_analysis.png")
        plt.close()

def main():
    """Main execution for multi-task analysis"""
    try:
        analyzer = MultiTaskAnalyzer()
        
        # Load models
        models_loaded = analyzer.load_trained_models()
        
        if not models_loaded:
            print("⚠ No trained models found. Please run Part 2 first.")
            return
        
        # Load test data
        test_data = analyzer.load_test_data('../Data/DataMother1257.csv')
        
        # Make predictions
        analyzer.make_predictions(test_data)
        
        # Generate summary
        analyzer.generate_prediction_summary()
        
        # Visualize predictions
        analyzer.visualize_predictions()
        
        print("\n" + "=" * 70)
        print("✓ MULTI-TASK ANALYSIS COMPLETED!")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        raise

if __name__ == "__main__":
    main()
