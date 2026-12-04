import os

import sys

from catboost import CatBoostRegressor
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBRegressor
from src.logger import logging
from src.exception import CustomException
from dataclasses import dataclass

from src.utils import evaluate_models, save_object

@dataclass
class ModelTrainerConfig:  
    trained_model_file_path = os.path.join('artifacts', 'model.pkl')


class ModelTrainer:

    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()


    def initiate_model_trainer(self, train_arr, test_arr):
        try:
            logging.info('Splitting training and test input data')
            X_train, y_train, X_test, y_test = (
                train_arr[:, :-1], train_arr[:, -1], test_arr[:, :-1], test_arr[:, -1]
            )

            models = {
                'Random Forest': RandomForestClassifier(),
                'Decision Tree': DecisionTreeClassifier(),
                'Gradient Boosting': GradientBoostingClassifier(),
                'Linear regression': LinearRegression(),
                'XGBregressor': XGBRegressor(),
                'CatBoosting Regressor':CatBoostRegressor(verbose=False),
                'AdaBoost Regressor': AdaBoostRegressor()
            }

            param = {
                
                'Random Forest': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [None, 5, 10],
                    'min_samples_split': [2, 5, 10]
                },
                'Decision Tree': {
                                    'max_depth': [3, 5, 7],
                                    'min_samples_split': [2, 5, 10]
                                },
                'Gradient Boosting': {
                    'learning_rate': [0.01, 0.1, 0.2],
                    'n_estimators': [100, 200, 300],
                    'max_depth': [3, 5, 7]
                },
                'Linear regression': {},
                'XGBregressor': {
                    'learning_rate': [0.01, 0.1, 0.2],
                    'n_estimators': [100, 200, 300],
                    'max_depth': [3, 5, 7]
                },
                'CatBoosting Regressor': {
                    'iterations': [100, 200, 300],
                    'depth': [3, 5, 7]
                },
                'AdaBoost Regressor': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.2]
                }

            }

            model_report: dict = evaluate_models(X_train, y_train, X_test, y_test, models, param)

            best_model_score = max(sorted(model_report.values()))
            best_model_name = list(model_report.keys())[
                list(model_report.values()).index(best_model_score)
            ]
            best_model = models[best_model_name]

          
            if best_model_score < 0.6:
                raise CustomException('No best model found')
            
            logging.info(f'Best model found, Model Name: {best_model_name}, R2 Score: {best_model_score}')

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            predicted = best_model.predict(X_test)
            r2 = r2_score(y_test, predicted)

            return r2

        except Exception as e:
            raise CustomException(e, sys)