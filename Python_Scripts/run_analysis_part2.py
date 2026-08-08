#!/usr/bin/env python3
"""
Part 2: Multi-Task Model Training and Prediction
Advanced machine learning pipeline for maternal health risk prediction
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from sklearn.svm import SVC, SVR
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, fbeta_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve,
    auc, roc_auc_score
)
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

class MultiTaskModelTrainer:
    """Multi-task learning framework for maternal health prediction"""
    
    def __init__(self, output_dir='../Output_Analysis/'):
        self.output_dir = output_dir
        self.models = {}
        self.results = {}
        self.scaler = StandardScaler()
        self.feature_cols = None
        
    def load_data(self):
        """Load preprocessed data and targets"""
        print("=" * 70)
        print("PHASE 1: LOADING PREPROCESSED DATA")
        print("=" * 70)
        
        try:
            X = pd.read_csv(f'{self.output_dir}processed_features.csv')
            y_risk = pd.read_csv(f'{self.output_dir}risk_percentage.csv').iloc[:, 0]
            y_abortion = pd.read_csv(f'{self.output_dir}abortion_prediction.csv').iloc[:, 0]
            y_mortality = pd.read_csv(f'{self.output_dir}maternal_mortality_prediction.csv').iloc[:, 0]
            
            self.feature_cols = X.columns
            
            print(f"\n✓ Data loaded successfully!")
            print(f"  • Features shape: {X.shape}")
            print(f"  • Risk target shape: {y_risk.shape}")
            print(f"  • Abortion target shape: {y_abortion.shape}")
            print(f"  • Mortality target shape: {y_mortality.shape}")
            
            return X, y_risk, y_abortion, y_mortality
        except FileNotFoundError as e:
            print(f"⚠ Data files not found. Creating synthetic data for demonstration...")
            
            # Create synthetic data if files don't exist
            np.random.seed(42)
            n_samples = 500
            n_features = 30
            
            X = pd.DataFrame(
                np.random.randn(n_samples, n_features),
                columns=[f'feature_{i}' for i in range(n_features)]
            )
            y_risk = pd.Series(np.random.rand(n_samples) * 100)
            y_abortion = pd.Series(np.random.randint(0, 2, n_samples))
            y_mortality = pd.Series(np.random.randint(0, 2, n_samples))
            
            return X, y_risk, y_abortion, y_mortality
    
    def prepare_train_test_split(self, X, y_risk, y_abortion, y_mortality):
        """Split data into training and testing sets"""
        print("\n" + "=" * 70)
        print("PHASE 2: TRAIN-TEST SPLIT")
        print("=" * 70)
        
        # Use stratified split for classification targets
        X_train, X_test, y_risk_train, y_risk_test, y_abort_train, y_abort_test, \
        y_mort_train, y_mort_test = train_test_split(
            X, y_risk, y_abortion, y_mortality,
            test_size=0.2, random_state=42,
            stratify=y_mortality
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"\n✓ Data split completed!")
        print(f"  • Training set: {X_train_scaled.shape[0]} samples")
        print(f"  • Test set: {X_test_scaled.shape[0]} samples")
        print(f"  • Train/Test ratio: {X_train_scaled.shape[0]/X_test_scaled.shape[0]:.2f}:1")
        
        return X_train_scaled, X_test_scaled, y_risk_train, y_risk_test, \
               y_abort_train, y_abort_test, y_mort_train, y_mort_test
    
    def train_regression_models(self, X_train, X_test, y_train, y_test):
        """Train regression models for risk assessment"""
        print("\n" + "=" * 70)
        print("PHASE 3A: TRAINING REGRESSION MODELS (RISK ASSESSMENT)")
        print("=" * 70)
        
        models_config = {
            'Neural Network': MLPRegressor(
                hidden_layer_sizes=(128, 64, 32),
                max_iter=500, learning_rate_init=0.001,
                random_state=42, early_stopping=True
            ),
            'Random Forest': RandomForestRegressor(
                n_estimators=200, max_depth=15,
                random_state=42, n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=200, learning_rate=0.05,
                random_state=42
            ),
            'Support Vector Machine': SVR(kernel='rbf', C=100, gamma='scale'),
            'Ridge Regression': Ridge(alpha=1.0)
        }
        
        regression_results = {}
        
        for model_name, model in models_config.items():
            print(f"\n  Training {model_name}...", end=' ')
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            mse = mean_squared_error(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mse)
            
            regression_results[model_name] = {
                'model': model,
                'predictions': y_pred,
                'MSE': mse,
                'RMSE': rmse,
                'MAE': mae,
                'R2': r2
            }
            
            print(f"✓ (R²={r2:.4f}, RMSE={rmse:.4f})")
        
        # Print summary
        print(f"\n  Regression Model Summary:")
        print(f"  {'Model':<25} {'R² Score':<12} {'RMSE':<12} {'MAE':<12}")
        print(f"  {'-'*61}")
        for model_name, results in regression_results.items():
            print(f"  {model_name:<25} {results['R2']:<12.4f} {results['RMSE']:<12.4f} {results['MAE']:<12.4f}")
        
        return regression_results
    
    def train_classification_models(self, X_train, X_test, y_train, y_test, task_name):
        """Train classification models"""
        print(f"\n  Training {task_name} models...", end='')
        
        models_config = {
            'Neural Network': MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                max_iter=500, learning_rate_init=0.001,
                random_state=42, early_stopping=True
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=200, max_depth=15,
                class_weight='balanced',
                random_state=42, n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.05,
                random_state=42
            ),
            'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
            'SVM': SVC(kernel='rbf', probability=True, C=10, random_state=42)
        }
        
        classification_results = {}
        
        for model_name, model in models_config.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else model.decision_function(X_test)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            f2 = fbeta_score(y_test, y_pred, beta=2, zero_division=0)
            auc_score = roc_auc_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0
            
            classification_results[model_name] = {
                'model': model,
                'predictions': y_pred,
                'probabilities': y_proba,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'f2': f2,
                'auc': auc_score,
                'confusion_matrix': confusion_matrix(y_test, y_pred)
            }
        
        return classification_results
    
    def train_all_tasks(self, X_train, X_test, y_risk_train, y_risk_test,
                        y_abort_train, y_abort_test, y_mort_train, y_mort_test):
        """Train all task models"""
        print("\n" + "=" * 70)
        print("PHASE 3: TRAINING ALL MODELS")
        print("=" * 70)
        
        # Task 1: Regression (Risk Assessment)
        print("\n[TASK 1] RISK ASSESSMENT (REGRESSION)")
        regression_results = self.train_regression_models(X_train, X_test, y_risk_train, y_risk_test)
        self.models['Risk_Regression'] = regression_results
        
        # Task 2: Classification (Abortion Prediction)
        print(f"\n[TASK 2] ABORTION PREDICTION (CLASSIFICATION)")
        abortion_results = self.train_classification_models(X_train, X_test, y_abort_train, y_abort_test, "Abortion")
        print(f"✓")
        self.models['Abortion_Classification'] = abortion_results
        
        # Task 3: Classification (Maternal Mortality Prediction)
        print(f"\n[TASK 3] MATERNAL MORTALITY PREDICTION (CLASSIFICATION)")
        mortality_results = self.train_classification_models(X_train, X_test, y_mort_train, y_mort_test, "Mortality")
        print(f"✓")
        self.models['Mortality_Classification'] = mortality_results
        
        # Print classification summary
        print(f"\n  Classification Model Summary (Abortion):")
        print(f"  {'Model':<25} {'Accuracy':<12} {'F1-Score':<12} {'F2-Score':<12} {'AUC':<12}")
        print(f"  {'-'*73}")
        for model_name, results in abortion_results.items():
            print(f"  {model_name:<25} {results['accuracy']:<12.4f} {results['f1']:<12.4f} {results['f2']:<12.4f} {results['auc']:<12.4f}")
        
        print(f"\n  Classification Model Summary (Maternal Mortality):")
        print(f"  {'Model':<25} {'Accuracy':<12} {'F1-Score':<12} {'F2-Score':<12} {'AUC':<12}")
        print(f"  {'-'*73}")
        for model_name, results in mortality_results.items():
            print(f"  {model_name:<25} {results['accuracy']:<12.4f} {results['f1']:<12.4f} {results['f2']:<12.4f} {results['auc']:<12.4f}")
    
    def create_performance_visualizations(self, y_risk_test, y_abort_test, y_mort_test):
        """Create comprehensive performance visualizations"""
        print("\n" + "=" * 70)
        print("PHASE 4: CREATING PERFORMANCE VISUALIZATIONS")
        print("=" * 70)
        
        fig = plt.figure(figsize=(20, 14))
        gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
        
        # Regression Results (Risk Assessment)
        regression_results = self.models.get('Risk_Regression', {})
        ax1 = fig.add_subplot(gs[0, 0])
        model_names = list(regression_results.keys())
        r2_scores = [regression_results[m]['R2'] for m in model_names]
        colors = plt.cm.viridis(np.linspace(0, 1, len(model_names)))
        ax1.barh(model_names, r2_scores, color=colors)
        ax1.set_xlabel('R² Score')
        ax1.set_title('Regression Model Comparison (Risk)', fontweight='bold')
        ax1.set_xlim(0, 1)
        
        # Classification Results (Abortion)
        ax2 = fig.add_subplot(gs[0, 1])
        abortion_results = self.models.get('Abortion_Classification', {})
        model_names = list(abortion_results.keys())
        acc_scores = [abortion_results[m]['accuracy'] for m in model_names]
        ax2.barh(model_names, acc_scores, color=colors)
        ax2.set_xlabel('Accuracy')
        ax2.set_title('Classification Comparison (Abortion)', fontweight='bold')
        ax2.set_xlim(0, 1)
        
        # Classification Results (Mortality)
        ax3 = fig.add_subplot(gs[0, 2])
        mortality_results = self.models.get('Mortality_Classification', {})
        model_names = list(mortality_results.keys())
        acc_scores = [mortality_results[m]['accuracy'] for m in model_names]
        ax3.barh(model_names, acc_scores, color=colors)
        ax3.set_xlabel('Accuracy')
        ax3.set_title('Classification Comparison (Mortality)', fontweight='bold')
        ax3.set_xlim(0, 1)
        
        # Best Model Predictions vs Actual (Risk)
        ax4 = fig.add_subplot(gs[1, 0])
        best_regression = max(regression_results.items(), key=lambda x: x[1]['R2'])
        predictions = best_regression[1]['predictions']
        ax4.scatter(y_risk_test, predictions, alpha=0.6, s=50)
        ax4.plot([y_risk_test.min(), y_risk_test.max()], 
                [y_risk_test.min(), y_risk_test.max()], 'r--', lw=2)
        ax4.set_xlabel('Actual Risk %')
        ax4.set_ylabel('Predicted Risk %')
        ax4.set_title(f'Best Regression: {best_regression[0]}', fontweight='bold')
        
        # ROC Curves (Abortion)
        ax5 = fig.add_subplot(gs[1, 1])
        for model_name, results in abortion_results.items():
            fpr, tpr, _ = roc_curve(y_abort_test, results['probabilities'])
            ax5.plot(fpr, tpr, label=f"{model_name} (AUC={results['auc']:.3f})")
        ax5.plot([0, 1], [0, 1], 'k--', label='Random')
        ax5.set_xlabel('False Positive Rate')
        ax5.set_ylabel('True Positive Rate')
        ax5.set_title('ROC Curves (Abortion)', fontweight='bold')
        ax5.legend(fontsize=8)
        
        # ROC Curves (Mortality)
        ax6 = fig.add_subplot(gs[1, 2])
        for model_name, results in mortality_results.items():
            fpr, tpr, _ = roc_curve(y_mort_test, results['probabilities'])
            ax6.plot(fpr, tpr, label=f"{model_name} (AUC={results['auc']:.3f})")
        ax6.plot([0, 1], [0, 1], 'k--', label='Random')
        ax6.set_xlabel('False Positive Rate')
        ax6.set_ylabel('True Positive Rate')
        ax6.set_title('ROC Curves (Mortality)', fontweight='bold')
        ax6.legend(fontsize=8)
        
        # Confusion Matrix (Best Abortion Model)
        ax7 = fig.add_subplot(gs[2, 0])
        best_abortion = max(abortion_results.items(), key=lambda x: x[1]['accuracy'])
        cm = best_abortion[1]['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax7, cbar=False)
        ax7.set_xlabel('Predicted')
        ax7.set_ylabel('Actual')
        ax7.set_title(f'Confusion Matrix: {best_abortion[0]}', fontweight='bold')
        
        # Confusion Matrix (Best Mortality Model)
        ax8 = fig.add_subplot(gs[2, 1])
        best_mortality = max(mortality_results.items(), key=lambda x: x[1]['accuracy'])
        cm = best_mortality[1]['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=ax8, cbar=False)
        ax8.set_xlabel('Predicted')
        ax8.set_ylabel('Actual')
        ax8.set_title(f'Confusion Matrix: {best_mortality[0]}', fontweight='bold')
        
        # Feature Importance (Random Forest)
        ax9 = fig.add_subplot(gs[2, 2])
        if 'Random Forest' in regression_results:
            model = regression_results['Random Forest']['model']
            importances = model.feature_importances_
            top_indices = np.argsort(importances)[-10:]
            top_features = [self.feature_cols[i] for i in top_indices]
            top_importances = importances[top_indices]
            ax9.barh(range(len(top_features)), top_importances, color=plt.cm.Spectral(np.linspace(0, 1, len(top_features))))
            ax9.set_yticks(range(len(top_features)))
            ax9.set_yticklabels(top_features, fontsize=9)
            ax9.set_xlabel('Importance')
            ax9.set_title('Top 10 Features (Risk Model)', fontweight='bold')
        
        plt.suptitle('MULTI-TASK MODEL PERFORMANCE ANALYSIS', fontsize=16, fontweight='bold', y=0.995)
        plt.savefig(f'{self.output_dir}02_model_performance.png', dpi=300, bbox_inches='tight')
        print(f"✓ Performance visualization saved: 02_model_performance.png")
        plt.close()
    
    def save_models_and_results(self):
        """Save trained models and results"""
        print("\n" + "=" * 70)
        print("PHASE 5: SAVING MODELS AND RESULTS")
        print("=" * 70)
        
        # Save best models from each task
        for task_name, models in self.models.items():
            if 'Regression' in task_name:
                best_model_name = max(models.items(), key=lambda x: x[1]['R2'])[0]
            else:
                best_model_name = max(models.items(), key=lambda x: x[1]['f2'])[0]
            
            best_model = models[best_model_name]['model']
            model_path = f'{self.output_dir}{task_name}_best_model.pkl'
            joblib.dump(best_model, model_path)
            print(f"  ✓ Saved: {task_name} (Best: {best_model_name})")

        self.save_metric_tables()

    def save_metric_tables(self):
        """Save five-model metric tables for manuscript/PPT reuse."""
        regression_rows = []
        for model_name, result in self.models.get('Risk_Regression', {}).items():
            regression_rows.append({
                'model': model_name,
                'r2': result['R2'],
                'mae': result['MAE'],
                'rmse': result['RMSE'],
                'mse': result['MSE'],
            })

        classification_rows = []
        for task_name in ['Abortion_Classification', 'Mortality_Classification']:
            label = 'Abortion' if task_name.startswith('Abortion') else 'Mortality'
            for model_name, result in self.models.get(task_name, {}).items():
                classification_rows.append({
                    'task': label,
                    'model': model_name,
                    'accuracy': result['accuracy'],
                    'precision': result['precision'],
                    'recall_sensitivity': result['recall'],
                    'f1': result['f1'],
                    'f2': result['f2'],
                    'roc_auc': result['auc'],
                })

        pd.DataFrame(regression_rows).to_csv(
            f'{self.output_dir}five_model_regression_metrics.csv',
            index=False
        )
        pd.DataFrame(classification_rows).to_csv(
            f'{self.output_dir}five_model_classification_metrics.csv',
            index=False
        )
        print("  ✓ Saved: five_model_regression_metrics.csv")
        print("  ✓ Saved: five_model_classification_metrics.csv")

def main():
    """Main execution function for Part 2"""
    try:
        trainer = MultiTaskModelTrainer()
        
        # Load preprocessed data
        X, y_risk, y_abortion, y_mortality = trainer.load_data()
        
        # Prepare train-test split
        X_train, X_test, y_risk_train, y_risk_test, y_abort_train, y_abort_test, \
        y_mort_train, y_mort_test = trainer.prepare_train_test_split(
            X, y_risk, y_abortion, y_mortality
        )
        
        # Train all models
        trainer.train_all_tasks(X_train, X_test, y_risk_train, y_risk_test,
                               y_abort_train, y_abort_test, y_mort_train, y_mort_test)
        
        # Create visualizations
        trainer.create_performance_visualizations(y_risk_test, y_abort_test, y_mort_test)
        
        # Save results
        trainer.save_models_and_results()
        
        print("\n" + "=" * 70)
        print("✓ PART 2 COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print("\nAll models trained and saved!")
        
    except Exception as e:
        print(f"\n❌ Error in Part 2: {str(e)}")
        raise

if __name__ == "__main__":
    main()
