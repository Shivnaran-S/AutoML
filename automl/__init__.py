"""
AutoML Framework
End-to-End Automated Machine Learning for Tabular Data
Authors: 22PD28 S Arun Prakash | 22PD32 Shivnaran S
"""

from .module1_eda import AutoEDA
from .module2_cleaning import AutoCleaner
from .module3_features import AutoFeatureEngineer
from .module4_hpo import AutoModelSelector
from .module5_report import AutoReporter
from .pipeline import AutoMLPipeline

__all__ = [
    "AutoEDA",
    "AutoCleaner",
    "AutoFeatureEngineer",
    "AutoModelSelector",
    "AutoReporter",
    "AutoMLPipeline",
]

__version__ = "1.0.0"
